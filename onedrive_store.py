"""
OneDrive / SharePoint storage for AFM cell records, over Microsoft Graph.

Same job as ``box_store``, same public interface, different service: one
folder per cell holding ``record.json``, ``curve.csv``, the morphology frame
and optionally the video, plus an ``index.csv`` at the root so the gallery
can be listed without walking every folder.

Why this exists alongside Box
-----------------------------
Box on an enterprise tenant needs an administrator to authorise the app
before it will do anything, and that queue can be long. A personal or
university OneDrive is storage the user already has, and the device-code
flow below lets them authorise it themselves in a browser without anyone's
permission.

Authentication
--------------
Two ways in, in order of how much help you need from anyone else:

1. **Device code** (``client_id`` + ``tenant``, then a one-time sign-in).
   You run :func:`begin_device_login`, open the URL it prints, type the code,
   and get a refresh token back to paste into secrets. No admin involved for
   a personal OneDrive; for a university tenant an admin may still have to
   allow the app, but many allow user consent by default.
2. **Client credentials** (``client_id`` + ``client_secret`` + ``tenant``).
   App-only, unattended, and needs admin consent plus a ``drive_id``, since
   an app with no user has no "my" drive to write to.

Put whichever you have in ``.streamlit/secrets.toml``::

    [onedrive]
    account = "personal"              # or "work", or "either"
    client_id = "..."
    refresh_token = "..."             # from the device-code flow
    root_folder = "AFM cells"         # created if missing
    # tenant = "..."                  # work accounts only, never personal

    # or, app-only:
    # client_secret = "..."
    # drive_id = "b!..."

Refresh tokens
--------------
Microsoft returns a new refresh token on every exchange and the old one
keeps working for a while, so unlike Box this does not have to be written
back after each call. It does expire if unused for about 90 days, which for
a tool used weekly is not a problem, and the error says plainly what to do.
"""

from __future__ import annotations

import io
import json
import mimetypes
import re
import time
import threading
import urllib.error
import urllib.parse
import urllib.request
from afm_request_manager import MANAGER, CoolingDown, browsing, browsing_enabled, retry_after

_ITEMS_WRITE_LOCK = threading.RLock()

GRAPH = "https://graph.microsoft.com/v1.0"
LOGIN = "https://login.microsoftonline.com"

# Personal and work accounts do not take the same scopes or the same tenant,
# and getting either wrong fails in a way whose error message names neither.
#
# tenant: a personal account does not exist in any directory, so signing it in
# against a directory (tenant) id is refused. "consumers" is the personal
# endpoint, "organizations" the work one, "common" accepts both.
#
# scopes: Files.ReadWrite.All is a work-account scope. A personal account has
# no shared drives or SharePoint libraries for the .All to reach, and asking
# for it is rejected or silently unconsented. Files.ReadWrite is the personal
# equivalent and covers the whole of that OneDrive.
ACCOUNTS = {
    "personal": {
        "tenant": "consumers",
        "scopes": "offline_access Files.ReadWrite User.Read",
        "label": "Personal Microsoft account (outlook.com, hotmail, live)",
    },
    "work": {
        "tenant": "organizations",
        "scopes": "offline_access Files.ReadWrite.All User.Read",
        "label": "Work or school account (university, company)",
    },
    "either": {
        "tenant": "common",
        "scopes": "offline_access Files.ReadWrite User.Read",
        "label": "Either, let Microsoft decide",
    },
}
DEFAULT_ACCOUNT = "personal"

# Kept for callers that still import it.
SCOPES = ACCOUNTS["work"]["scopes"]


def settings_for(account="personal", tenant=None):
    """The tenant and scopes to use, with an explicit tenant winning."""
    profile = ACCOUNTS.get(account or DEFAULT_ACCOUNT, ACCOUNTS[DEFAULT_ACCOUNT])
    return {
        "tenant": tenant or profile["tenant"],
        "scopes": profile["scopes"],
    }


def _looks_like_a_directory_id(tenant):
    """True for a GUID, which is a work tenant and never a personal one."""
    text = str(tenant or "")
    return len(text) == 36 and text.count("-") == 4


_CLIENT_ID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
                        r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")


def looks_like_client_id(text):
    """True for an Application (client) ID as Azure shows it, 36 characters
    such as 1a2b3c4d-1111-2222-3333-444455556666; False for an example
    left in place ('the ID from step 2') or a half-pasted one."""
    return bool(_CLIENT_ID.fullmatch(str(text or "").strip()))


def explain(error_text, account="personal", tenant=None):
    """
    Turn a Microsoft sign-in error into the thing to actually change.

    The AADSTS codes are precise but they describe Microsoft's model, not
    yours. These are the four that a personal account runs into, and what
    each one really means.
    """
    text = str(error_text)
    # the sign-in kept in Secrets has run out or been ended: the commonest
    # reason a set-up that worked stops connecting
    if any(code in text for code in (
            "AADSTS700082", "AADSTS70008", "AADSTS700084", "AADSTS50173",
            "AADSTS50133", "AADSTS70043", "AADSTS50089")) or (
            "invalid_grant" in text and "expire" in text.lower()):
        return (
            "The sign-in kept in Secrets has run out. Microsoft ends a "
            "sign-in after about 90 days without use, and at once when the "
            "account's password changes or its sessions are signed out. "
            "Nothing else needs changing: in **🗂 Cells** press **🔑 Sign in "
            "again**, sign in, then in Streamlit (**⋮ → Settings → "
            "Secrets**) put the new block in place of the old [onedrive] "
            "part, save, and reboot the app."
        )
    if "AADSTS9002313" in text or "AADSTS900144" in text \
            or "malformed" in text.lower():
        return (
            "The refresh_token in Secrets is not being read whole: it was "
            "pasted with a line break or a space inside it, or a quote is "
            "missing at one end. Sign in again (**🔑 Sign in again** in 🗂 "
            "Cells) and paste the new block as it is, in one piece."
        )
    if "Could not reach OneDrive" in text or "timed out" in text.lower():
        return (
            "The app could not reach Microsoft (the network, or Microsoft "
            "busy for a moment). Nothing needs changing: press 🔌 Connect "
            "again in a minute."
        )
    if "invalid_grant" in text:
        return (
            "Microsoft no longer accepts the sign-in kept in Secrets. Sign "
            "in again (**🔑 Sign in again** in 🗂 Cells) and put the new "
            "block in Secrets in place of the old [onedrive] part."
        )
    if "AADSTS50020" in text or "does not exist in tenant" in text:
        return (
            "That is a personal Microsoft account, but the app is set to sign "
            "in against a work directory. Set the account type to Personal, "
            "which uses the `consumers` endpoint, and remove any tenant id "
            "from your secrets: a personal account does not live in a "
            "directory and cannot be found in one."
        )
    if "AADSTS9002332" in text or "Azure Active Directory users only" in text:
        return (
            "Microsoft found the app, but its registration accepts work or "
            "school accounts only, and the secrets say account = "
            "\"personal\". For a personal OneDrive (outlook, hotmail, live, "
            "or a Microsoft account made with another email): in Azure, "
            "open the app → **Manifest**, set `requestedAccessTokenVersion` "
            "(older manifests: `accessTokenAcceptedVersion`) to **2** and "
            "save; then set `signInAudience` to "
            "**\"AzureADandPersonalMicrosoftAccount\"** and save. Wait a "
            "minute and sign in again. For a university or company OneDrive "
            "instead: change the secrets to account = \"work\" and reboot."
        )
    sent = re.search(r"Application with identifier '([^']*)'", text)
    if sent and not looks_like_client_id(sent.group(1)):
        return (
            f"The client_id in Secrets is **\"{sent.group(1)}\"**, which is "
            "not an ID: it is the example text. In Azure, open your app "
            "registration's **Overview**, copy the **Application (client) "
            "ID** (36 characters, like 1a2b3c4d-1111-2222-3333-"
            "444455556666), put it in Secrets as client_id in place of the "
            "example, save and reboot."
        )
    if "AADSTS700016" in text or "AADSTS50194" in text or "was not found in the directory" in text:
        return (
            "Microsoft does not know this client_id. First check it is the "
            "**Application (client) ID** from the app's Overview page in "
            "Azure, copied whole. If it is, the app registration does not "
            "accept this kind of account. In "
            "Azure, open the app, go to Authentication, and under Supported "
            "account types choose the option that includes **personal "
            "Microsoft accounts**. Registering as single-tenant shuts "
            "personal accounts out entirely."
        )
    if "AADSTS7000218" in text or "client_assertion" in text:
        return (
            "The app is not marked as a public client. In Azure, open the "
            "app, go to Authentication, scroll to Advanced settings, and set "
            "**Allow public client flows** to Yes."
        )
    if "AADSTS65001" in text or "consent" in text.lower():
        return (
            "The permissions have not been consented to. Sign in again and "
            "accept the prompt, or ask an administrator to grant consent for "
            "a work account."
        )
    if "invalid_scope" in text or "AADSTS70011" in text:
        return (
            "Those permissions are not valid for this account type. A "
            "personal account uses Files.ReadWrite, not Files.ReadWrite.All. "
            "Set the account type to Personal and try again."
        )
    if _looks_like_a_directory_id(tenant) and account == "personal":
        return (
            "A tenant id is set, but personal accounts do not belong to a "
            "tenant. Clear `tenant` from the [onedrive] secrets."
        )
    return ""

# Files above this go up in chunks; Graph rejects a simple PUT beyond ~4 MB
# and a compression video is comfortably larger.
# what app.py checks to know this file is the one it was written for
STORE_VERSION = 14

SIMPLE_UPLOAD_LIMIT = 4 * 1024 * 1024
# what one plain PUT can carry (Graph's limit), tried when a chunked
# upload is refused
SIMPLE_UPLOAD_MAX = 250 * 1000 * 1000
CHUNK = 5 * 1024 * 1024          # must be a multiple of 320 KiB


class OneDriveError(RuntimeError):
    """Raised with a message meant to be shown to the user as-is."""


class PendingMergeConflict(OneDriveError):
    """The requested pair differs from the durable recovery journal."""
    def __init__(self, cell, saved_into, requested_into):
        self.cell = str(cell)
        self.saved_into = str(saved_into)
        self.requested_into = str(requested_into)
        super().__init__(f"{self.cell} has an unfinished merge into {self.saved_into}, not {self.requested_into}. "
                         "Choose the saved pair or explicitly verify and switch the destination.")


class _NoTokenElsewhere(urllib.request.HTTPRedirectHandler):
    """
    A redirect followed without the sign-in token when it leaves for
    another host. Graph sends a file's content from a download address of
    its own (a redirect); that address carries its own permission and can
    refuse a request that also brings a token, so the file read as missing
    and a list of what was saved came back empty.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).netloc \
                != urllib.parse.urlsplit(req.full_url).netloc:
            for name in list(new.headers):
                if name.lower() == "authorization":
                    del new.headers[name]
            new.unredirected_hdrs.pop("Authorization", None)
        return new


_OPENER = urllib.request.build_opener(_NoTokenElsewhere)


def _missing(exc):
    """
    Whether an error means the file is not there (not that it could not
    be read).

    410 Gone counts. Graph answers 404 for something that never
    existed and 410 for something that existed and has been deleted —
    a folder just recycled, an item moved out from under a path. Every
    place here that says "if it is not there, that is fine" was reading
    only the 404, so the 410 came back out as a failure: merging a pair
    whose folder had already gone stopped with "OneDrive said 410:
    Access to the target resource is no longer available" instead of
    carrying on, and the same for deleting and for reading a card.
    """
    text = str(exc).lower()
    return ("404" in text or "410" in text or "not found" in text
            or "itemnotfound" in text or "no longer available" in text)


# Graph answers 429 while it is throttling, and 500, 502, 503 or 504
# when something at its own end went wrong or timed out. None of them
# says the call was wrong, and they come and go on their own, so a call
# that meets one waits and goes again instead of being handed to the
# person as a failure. Folder creation asks for "replace" and every
# upload writes to a known path, so going again cannot leave two of
# anything behind.
RETRY_ON = (429, 500, 502, 503, 504)
RETRY_TIMES = 4
RETRY_GAP = 1.5
RETRY_GAP_MOST = 30.0
# a network that cannot be reached at all is tried fewer times: each go
# has a whole timeout to sit through first
RETRY_UNREACHABLE = 2


def _retry_gap(attempt, exc=None):
    """How long to wait before going again: what Graph asks for if it
    asked, and otherwise a gap that doubles each time."""
    return max(retry_after(getattr(exc, "headers", None)), min(RETRY_GAP_MOST, RETRY_GAP * (2 ** attempt)))


AFM_ACCESS_CONTROL = False

def _request(method, url, token=None, data=None, headers=None, timeout=60,
             raw=False, tries=None):
    """
    One Graph call, with errors turned into something readable, and a
    passing fault at Microsoft's end waited out rather than raised.

    ``raw`` returns the bytes untouched. Downloads must use it: a stored
    record.json is valid JSON, so parsing by content would hand back a dict
    where the caller asked for the file, and the file would look empty.
    """
    graph = url.startswith(GRAPH + "/")
    read_batch = False
    if graph and method.upper() == "POST" and url == GRAPH + "/$batch":
        try:
            requests = json.loads(data or b"{}")["requests"]
            read_batch = bool(requests) and all(r.get("method") == "GET" for r in requests)
        except (ValueError, KeyError, TypeError):
            pass
    readonly = method.upper() in ("GET", "HEAD") or read_batch
    if AFM_ACCESS_CONTROL and not readonly:
        from afm_permissions import write_allowed
        if not (url.startswith(LOGIN + "/") and "/oauth2/" in url):
            if not write_allowed():
                raise OneDriveError("Administrator access required for database modifications.")
    cacheable = graph and token and readonly and browsing_enabled()
    def fetch():
        return _request_network(method, url, token, data, headers, timeout, True, tries, graph, read_batch)
    if cacheable:
        body = MANAGER.read(MANAGER.key(method.upper() + " " + url, token, data), fetch, ttl=120 if read_batch else 180)
    else:
        mutation = not readonly and not url.startswith(LOGIN + "/")
        try:
            body = fetch()
        finally:
            if mutation:
                MANAGER.invalidate()
    if raw:
        return body
    if not body:
        return {}
    try:
        return json.loads(body.decode("utf-8"))
    except ValueError:
        return {"_raw": body}


def _request_network(method, url, token, data, headers, timeout, raw, tries, graph, read_batch):
    headers = dict(headers or {})
    if token:
        headers["Authorization"] = f"Bearer {token}"
    most = RETRY_TIMES if tries is None else max(0, int(tries))
    for attempt in range(most + 1):
        request = urllib.request.Request(url, data=data, headers=headers,
                                         method=method)
        try:
            def open_request():
                with _OPENER.open(request, timeout=timeout) as response:
                    return response.read()
            body = MANAGER.network(open_request) if graph else open_request()
            if read_batch:
                replies = json.loads(body).get("responses", [])
                throttled = [r for r in replies if r.get("status") in (429, 503)]
                if throttled:
                    delay = max(retry_after(r.get("headers"), 15) for r in throttled)
                    MANAGER.cooldown(delay)
                    raise OneDriveError(f"OneDrive batch throttled; retry in {delay:.0f} s.")
                errors = [r for r in replies if r.get("status") not in (200, 404)]
                if errors:
                    raise OneDriveError(f"OneDrive batch failed: {errors[0].get('status')}")
            return body
        except CoolingDown as exc:
            raise OneDriveError(str(exc)) from exc
        except urllib.error.HTTPError as exc:
            if graph and exc.code in (429, 503):
                raise OneDriveError(f"OneDrive said {exc.code}; retry in {MANAGER.remaining():.0f} s.") from exc
            if exc.code in RETRY_ON and attempt < most:
                time.sleep(_retry_gap(attempt, exc))
                continue
            detail = exc.read().decode("utf-8", "replace")
            try:
                parsed = json.loads(detail)
                message = parsed.get("error", {})
                if isinstance(message, dict):
                    detail = message.get("message", detail)
                else:
                    detail = parsed.get("error_description", detail)
            except ValueError:
                pass
            if exc.code in RETRY_ON:
                detail = (f"{detail} — OneDrive was busy or out of sorts, "
                          f"and {most + 1} goes over "
                          f"{int(sum(_retry_gap(n) for n in range(most)))}s "
                          "all met the same answer. Nothing is wrong with "
                          "what you saved: try it again in a minute.")
            raise OneDriveError(f"OneDrive said {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            if attempt < min(most, RETRY_UNREACHABLE):
                time.sleep(_retry_gap(attempt))
                continue
            raise OneDriveError(
                f"Could not reach OneDrive: {exc.reason}") from exc


# --------------------------------------------------------- device sign-in ---


def begin_device_login(client_id, tenant=None, account=DEFAULT_ACCOUNT):
    """
    Start the device-code flow.

    Returns the dict Microsoft sends back, which carries ``user_code``,
    ``verification_uri`` and ``device_code``, plus the scopes used, so the
    refresh later asks for exactly the same ones. Asking for different scopes
    on refresh than on sign-in is its own quiet failure.
    """
    config = settings_for(account, tenant)
    data = urllib.parse.urlencode(
        {"client_id": client_id, "scope": config["scopes"]}
    ).encode()
    try:
        payload = _request(
            "POST", f"{LOGIN}/{config['tenant']}/oauth2/v2.0/devicecode",
            data=data,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
    except OneDriveError as exc:
        hint = explain(exc, account, tenant)
        raise OneDriveError(f"{exc}\n\n{hint}" if hint else str(exc)) from exc
    payload["_scopes"] = config["scopes"]
    payload["_tenant"] = config["tenant"]
    return payload


def poll_device_login(client_id, device_code, tenant=None,
                      account=DEFAULT_ACCOUNT):
    """
    Ask once whether the person has finished signing in.

    Returns the token payload when they have, None while they have not, and
    raises when the attempt has failed for good.
    """
    data = urllib.parse.urlencode(
        {
            "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            "client_id": client_id,
            "device_code": device_code,
        }
    ).encode()
    config = settings_for(account, tenant)
    try:
        return _request(
            "POST", f"{LOGIN}/{config['tenant']}/oauth2/v2.0/token", data=data,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
    except OneDriveError as exc:
        text = str(exc)
        # Still waiting is the normal state, not a failure. Microsoft's
        # reply says so in its error field (authorization_pending), but
        # only its description reaches here: AADSTS70016, "not yet
        # authorized by the user".
        if ("authorization_pending" in text or "slow_down" in text
                or "AADSTS70016" in text):
            return None
        if "expired_token" in text or "AADSTS70019" in text:
            raise OneDriveError(
                "The code expired before sign-in finished. Start again."
            ) from exc
        hint = explain(text, account, tenant)
        raise OneDriveError(f"{text}\n\n{hint}" if hint else text) from exc


class OneDriveStore:
    """One folder per cell in a OneDrive or SharePoint document library."""

    def __init__(self, client_id=None, client_secret=None, tenant=None,
                 refresh_token=None, drive_id=None, root_folder="AFM cells",
                 account=DEFAULT_ACCOUNT):
        self.client_id = client_id
        self.client_secret = client_secret
        self.account = account or DEFAULT_ACCOUNT
        config = settings_for(self.account, tenant)
        self.tenant = config["tenant"]
        self.scopes = config["scopes"]
        self.refresh_token = refresh_token
        self.drive_id = drive_id
        # one folder, never the drive's top
        self.root_folder = (str(root_folder or "").strip().strip("/")
                            or "AFM cells")
        self._token = None
        self._expires_at = 0.0
        self._root_id = None

    # ------------------------------------------------------------ auth

    def auth_method(self):
        who = ACCOUNTS.get(self.account, {}).get("label", self.account)
        if self.refresh_token:
            return f"signed in as you · {who}"
        if self.client_secret:
            return f"app only · {who}"
        return "none configured"

    def token(self):
        """A valid access token, refreshed when it is close to expiring."""
        if self._token and time.time() < self._expires_at - 60:
            return self._token

        if self.refresh_token:
            fields = {
                "client_id": self.client_id,
                "grant_type": "refresh_token",
                "refresh_token": self.refresh_token,
                # The same scopes the sign-in asked for. A refresh that asks
                # for more than was granted is refused.
                "scope": self.scopes,
            }
            if self.client_secret:
                fields["client_secret"] = self.client_secret
        elif self.client_secret:
            fields = {
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "grant_type": "client_credentials",
                "scope": "https://graph.microsoft.com/.default",
            }
        else:
            raise OneDriveError(
                "No OneDrive credentials. Add a [onedrive] section to "
                "`.streamlit/secrets.toml` with client_id and either a "
                "refresh_token from the sign-in below or a client_secret."
            )

        try:
            payload = _request(
                "POST", f"{LOGIN}/{self.tenant}/oauth2/v2.0/token",
                data=urllib.parse.urlencode(fields).encode(),
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
        except OneDriveError as exc:
            hint = explain(exc, self.account, self.tenant)
            raise OneDriveError(f"{exc}\n\n{hint}" if hint else str(exc)) from exc
        self._token = payload.get("access_token")
        self._expires_at = time.time() + float(payload.get("expires_in", 3600))
        # Microsoft hands back a fresh refresh token each time. Keeping the
        # newest one in memory means a long session does not run into the
        # 90-day idle expiry on the one that came from secrets.
        if payload.get("refresh_token"):
            self.refresh_token = payload["refresh_token"]
        if not self._token:
            raise OneDriveError("OneDrive returned no access token.")
        return self._token

    def _drive(self):
        """The drive to write into, as a Graph path prefix."""
        if self.drive_id:
            return f"/drives/{self.drive_id}"
        if self.client_secret and not self.refresh_token:
            raise OneDriveError(
                "App-only access has no personal drive. Add drive_id to the "
                "[onedrive] secrets, or sign in with the device code instead."
            )
        return "/me/drive"

    def check(self):
        """Confirm the credentials work and say whose drive this is."""
        try:
            info = _request("GET", f"{GRAPH}{self._drive()}", token=self.token())
        except OneDriveError as exc:
            return {"ok": False, "detail": str(exc)}
        owner = (info.get("owner") or {}).get("user", {}).get("displayName", "")
        quota = info.get("quota") or {}
        free = quota.get("remaining")
        detail = f"{info.get('driveType', 'drive')}"
        if owner:
            detail += f" belonging to {owner}"
        if free:
            detail += f", {free / 1e9:.1f} GB free"
        return {"ok": True, "detail": detail, "drive_id": info.get("id", "")}

    # ---------------------------------------------------------- folders

    def _by_path(self, path):
        """Graph addressing for a path relative to the drive root."""
        if not path:
            return f"{GRAPH}{self._drive()}/root"
        quoted = urllib.parse.quote(path.strip("/"))
        return f"{GRAPH}{self._drive()}/root:/{quoted}"

    def ensure_folder(self, name, parent_path=""):
        """Create a folder if it is not already there; return its path."""
        path = f"{parent_path.strip('/')}/{name}".strip("/")
        # a folder seen once is not asked about again (each lookup was a
        # request: reading one saved file took three)
        known = self.__dict__.setdefault("_folders_seen", set())
        if path in known:
            return path
        try:
            info = _request("GET", self._by_path(path), token=self.token())
            if "file" in info:
                raise OneDriveError(f"A file blocks folder {path}.")
            known.add(path)
            return path
        except OneDriveError as exc:
            if not _missing(exc):
                raise OneDriveError(f"{exc} (looking for the folder {path})"
                                    ) from exc
        parent = self._by_path(parent_path)
        try:
            # a folder's children by its path: root:/a/b:/children (without
            # the second colon Graph reads "children" as part of the path
            # and answers 400, Invalid request)
            self._make_folder(f"{parent}:/children" if parent_path
                              else f"{parent}/children", name)
        except OneDriveError as exc:
            if "409" not in str(exc) and "namealreadyexists" not in str(exc).lower():
                raise OneDriveError(f"{exc} (making the folder {path})") from exc
            existing = _request("GET", self._by_path(path), token=self.token())
            if "file" in existing:
                raise OneDriveError(f"A file blocks folder {path}.") from exc
        known.add(path)
        return path

    def _make_folder(self, children, name):
        _request(
            "POST", children,
            token=self.token(),
            data=json.dumps(
                {
                    "name": name,
                    "folder": {},
                    "@microsoft.graph.conflictBehavior": "fail",
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )

    def cells_folder(self):
        return self.ensure_folder("cells", self.ensure_folder(self.root_folder))

    # ---------------------------------------------------------- uploads

    def ensure_path(self, path):
        """Every folder along a path, made if it is not there -> the path.
        ensure_folder makes one folder under a parent it takes to exist;
        this is for a path whose middle may have gone as well."""
        here = ""
        for part in [p for p in str(path).strip("/").split("/") if p]:
            here = self.ensure_folder(part, here)
        return here

    def forget_folder(self, path):
        """Drop a folder and everything under it from the set of folders
        taken as known. A delete forgot only the folder itself, so the
        subfolders of a recycled cell were still believed to be there
        and the next write went to a path in the recycle bin: 410,
        Access to the target resource is no longer available."""
        path = str(path).strip("/")
        seen = self.__dict__.setdefault("_folders_seen", set())
        for known in [f for f in seen
                      if f == path or f.startswith(f"{path}/")]:
            seen.discard(known)

    def drop_cell_row(self, cell):
        """One cell out of the list of cells, everything else left as it
        is. -> whether a row went.

        Compared as OneDrive files them, so a row written under a
        slightly different spelling of the same ID goes too; that is how
        one cell came to have two entries."""
        import pandas as pd

        frame = self.load_cells_index()
        if frame is None or frame.empty or "cell" not in frame:
            return False
        keep = frame[frame["cell"].astype(str).map(lambda x: safe_name(x).casefold())
                     != safe_name(cell).casefold()]
        if len(keep) == len(frame):
            return False
        self.upload(self.ensure_folder(self.root_folder), self.CELLS_INDEX,
                    keep.to_csv(index=False))
        return True

    def move_item_rows(self, cell, into):
        """Every analysis listed under one cell listed under another
        instead. -> how many moved."""
        frame = self.load_items_index()
        if frame is None or frame.empty or "cell" not in frame:
            return 0
        hit = frame["cell"].astype(str) == str(cell)
        if not hit.any():
            return 0
        frame = frame.copy()
        frame.loc[hit, "cell"] = into
        self._put_items_index(frame)
        return int(hit.sum())

    def upload(self, folder_path, name, content):
        """Write one file, choosing a simple or chunked upload by size."""
        if isinstance(content, str):
            content = content.encode("utf-8")
        content_type = mimetypes.guess_type(name)[0] or "application/octet-stream"
        path = f"{folder_path.strip('/')}/{name}".strip("/")

        size = f"{len(content) / 1e6:.1f} MB"

        def plain():
            return _request(
                "PUT", f"{self._by_path(path)}:/content", token=self.token(),
                data=content, headers={"Content-Type": content_type},
                timeout=300,
            )
        def again():
            # believed to be there and is not: deleted or moved, here or
            # in another window, and this store remembered it. Forget
            # it, make it again, write once more.
            self.forget_folder(folder_path)
            self.ensure_path(folder_path)
            return plain()
        try:
            if len(content) <= SIMPLE_UPLOAD_LIMIT:
                try:
                    return plain()
                except OneDriveError as exc:
                    if _missing(exc):
                        return again()
                    raise
            try:
                return self._upload_large(path, content)
            except OneDriveError as exc:
                # a chunked upload refused: in one piece, as Graph takes
                # files up to 250 MB that way too
                if "said 4" not in str(exc) or len(content) > SIMPLE_UPLOAD_MAX:
                    raise
                return plain()
        except OneDriveError as exc:
            # which file, so a refusal can be traced
            raise OneDriveError(f"{exc} (writing {path}, {size})") from exc

    def _upload_large(self, path, content):
        """
        Chunked upload, which anything over about 4 MB has to use.

        Graph gives back a session URL that takes the chunks without an
        Authorization header, and each chunk names the byte range it covers.
        """
        session = _request(
            "POST", f"{self._by_path(path)}:/createUploadSession",
            token=self.token(),
            data=json.dumps(
                {"item": {"@microsoft.graph.conflictBehavior": "replace"}}
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        url = session.get("uploadUrl")
        if not url:
            raise OneDriveError("OneDrive would not start an upload session.")

        total = len(content)
        sent = 0
        result = {}
        while sent < total:
            chunk = content[sent:sent + CHUNK]
            end = sent + len(chunk) - 1
            result = _request(
                "PUT", url, data=chunk,
                headers={
                    "Content-Length": str(len(chunk)),
                    "Content-Range": f"bytes {sent}-{end}/{total}",
                    # not urllib's own form type for data
                    "Content-Type": "application/octet-stream",
                },
                timeout=300,
            )
            sent += len(chunk)
        return result

    def _download(self, path):
        return _request(
            "GET", f"{self._by_path(path)}:/content", token=self.token(), raw=True
        )

    def shared_link(self, path, scope="organization"):
        """A link to a stored file. Falls back to a private webUrl."""
        try:
            payload = _request(
                "POST", f"{self._by_path(path)}:/createLink", token=self.token(),
                data=json.dumps({"type": "view", "scope": scope}).encode(),
                headers={"Content-Type": "application/json"},
            )
            return (payload.get("link") or {}).get("webUrl", ""), scope
        except OneDriveError:
            item = _request("GET", self._by_path(path), token=self.token())
            return item.get("webUrl", ""), "private"

    # ------------------------------------------------------------ cells

    def save_cell(self, record, curve_csv=None, thumbnail_png=None,
                  video_bytes=None, video_name="video.mp4"):
        with _ITEMS_WRITE_LOCK:
            return self._save_cell_locked(record, curve_csv, thumbnail_png, video_bytes, video_name)

    def _save_cell_locked(self, record, curve_csv=None, thumbnail_png=None,
                          video_bytes=None, video_name="video.mp4"):
        """
        Write one cell's folder, then add it to the index.

        The record goes up first: if anything later fails, the cell still
        exists and is complete enough to be recovered by rebuilding the index.
        """
        cell_id = str(record["cell_id"]).strip()
        if not cell_id:
            raise OneDriveError("The cell needs a name before it can be saved.")
        # Characters OneDrive refuses in a name, replaced rather than rejected.
        safe = "".join("_" if ch in '\\/:*?"<>|' else ch for ch in cell_id)

        folder = self.ensure_folder(safe, self.cells_folder())
        record = dict(record)
        record["onedrive_path"] = folder

        if curve_csv is not None:
            self.upload(folder, "curve.csv", curve_csv)
        if thumbnail_png is not None:
            self.upload(folder, "thumbnail.png", thumbnail_png)
            record["thumbnail_path"] = f"{folder}/thumbnail.png"
        if video_bytes is not None:
            self.upload(folder, video_name, video_bytes)
            record["video_path"] = f"{folder}/{video_name}"
            try:
                url, _ = self.shared_link(f"{folder}/{video_name}")
                record["video_url"] = url
            except OneDriveError:
                record["video_url"] = ""

        self.upload(
            folder, "record.json", json.dumps(record, indent=2, default=str)
        )
        self.append_to_index(record)
        return record

    def load_cell(self, cell_id):
        """Return a cell's record and its curve, or None if it is not there."""
        safe = "".join("_" if ch in '\\/:*?"<>|' else ch for ch in str(cell_id))
        folder = f"{self.cells_folder()}/{safe}"
        try:
            record = json.loads(
                self._download(f"{folder}/record.json").decode("utf-8")
            )
        except OneDriveError:
            return None
        try:
            record["curve_csv"] = self._download(f"{folder}/curve.csv").decode("utf-8")
        except OneDriveError:
            record["curve_csv"] = None
        return record

    def thumbnail_bytes(self, path):
        try:
            return self._download(path)
        except Exception:
            return None

    # ------------------------------------------------------------- index

    INDEX_NAME = "index.csv"

    def index_columns(self):
        return [
            "cell_id", "date", "cell_type", "Em_MPa", "Ec_kPa", "En_kPa",
            "r_squared", "chi_squared_reduced", "onedrive_path", "video_url", "cell_height_um",
            "saved_at",
        ]

    def _index_path(self):
        return f"{self.root_folder.strip(chr(47))}/{self.INDEX_NAME}"

    def load_index(self):
        """The index as a DataFrame, empty if there is not one yet."""
        import pandas as pd

        try:
            text = self._download(self._index_path()).decode("utf-8")
            return pd.read_csv(io.StringIO(text), dtype={"cell_id": str})
        except OneDriveError as exc:
            if not _missing(exc):
                raise
            return pd.DataFrame(columns=self.index_columns())
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=self.index_columns())

    def append_to_index(self, record):
        with _ITEMS_WRITE_LOCK:
            return self._append_to_index_locked(record)

    def _append_to_index_locked(self, record):
        """Add or replace one row, keeping the newest save of each cell."""
        import pandas as pd

        frame = self.load_index()
        row = {key: record.get(key, "") for key in self.index_columns()}
        if not frame.empty and "cell_id" in frame.columns:
            frame = frame[frame["cell_id"].astype(str) != str(row["cell_id"])]
        frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
        self.upload(
            self.ensure_folder(self.root_folder), self.INDEX_NAME,
            frame.to_csv(index=False),
        )
        return frame

    def rebuild_index(self):
        """Walk the cells folder and rebuild the index from the records."""
        import pandas as pd

        rows = []
        listing = _request(
            "GET", f"{self._by_path(self.cells_folder())}:/children",
            token=self.token(),
        )
        for item in listing.get("value", []):
            if "folder" not in item:
                continue
            try:
                record = json.loads(
                    self._download(
                        f"{self.cells_folder()}/{item['name']}/record.json"
                    ).decode("utf-8")
                )
            except Exception:
                continue
            rows.append({key: record.get(key, "") for key in self.index_columns()})
        frame = pd.DataFrame(rows, columns=self.index_columns())
        self.upload(
            self.ensure_folder(self.root_folder), self.INDEX_NAME,
            frame.to_csv(index=False),
        )
        return frame

    # --------------------------------------------------- stacked plots

    def stacks_folder(self):
        return self.ensure_folder("stacks", self.ensure_folder(self.root_folder))

    def stack_index_columns(self):
        return ["stack_id", "name", "saved_at", "n_files", "files", "notes",
                "onedrive_path", "folder_url", "what"]

    def web_url(self, path):
        """The address of a stored item, as its owner opens it (no sharing
        link is made)."""
        try:
            return _request("GET", self._by_path(path),
                            token=self.token()).get("webUrl", "")
        except OneDriveError:
            return ""

    def save_stack(self, record, files):
        """
        Write one stacked analysis: ``files`` maps a path inside its folder
        (e.g. ``files/1_cell.csv``) to its content. The files go up first,
        analysis.json after them, the index last.
        """
        if not str(record.get("stack_id", "")).strip():
            raise OneDriveError("The analysis needs a name before it is saved.")
        stack_id = safe_name(record["stack_id"])
        folder = self.ensure_folder(stack_id, self.stacks_folder())
        self._write_files(folder, files)
        record = dict(record, stack_id=stack_id, onedrive_path=folder)
        record["folder_url"] = self.web_url(folder)
        self.upload(folder, "analysis.json",
                    json.dumps(record, indent=2, default=str))
        self.append_to_stack_index(record)
        return record

    def _write_files(self, folder, files):
        """``files`` (a path inside ``folder`` → its content) into it, its
        sub-folders made as needed."""
        from concurrent.futures import ThreadPoolExecutor

        made = {"": folder}
        jobs = []
        for rel in sorted(files):
            parts = [safe_name(p) for p in str(rel).strip("/").split("/") if p]
            where = ""
            for part in parts[:-1]:
                sub = f"{where}/{part}".strip("/")
                if sub not in made:
                    made[sub] = self.ensure_folder(part, made[where])
                where = sub
            jobs.append((made[where], parts[-1], files[rel]))
        # Only independent small files overlap. Large uploads remain serial
        # and the metadata/index is written only after all uploads succeed.
        targets = [(folder.casefold(), name.casefold()) for folder, name, _ in jobs]
        if (AFM_ACCESS_CONTROL or len(jobs) < 2 or len(set(targets)) != len(targets)
                or any(not isinstance(data, (str, bytes)) or
                       len(data.encode("utf-8") if isinstance(data, str) else data)
                       > SIMPLE_UPLOAD_LIMIT for _, _, data in jobs)):
            for job in jobs:
                self.upload(*job)
            return
        from concurrent.futures import ThreadPoolExecutor
        self.token()
        with ThreadPoolExecutor(max_workers=2) as pool:
            # Submit in pairs so a failed upload does not queue the rest.
            for start in range(0, len(jobs), 2):
                pending = [pool.submit(self.upload, *job)
                           for job in jobs[start:start + 2]]
                for future in pending:
                    future.result()

    def load_stack(self, stack_id):
        """An analysis's record (analysis.json), or None if it is not there."""
        folder = f"{self.stacks_folder()}/{safe_name(stack_id)}"
        try:
            return json.loads(
                self._download(f"{folder}/analysis.json").decode("utf-8"))
        except OneDriveError:
            return None

    def stack_file(self, stack_id, rel):
        """One file of a saved analysis, by its path inside the folder."""
        parts = [safe_name(p) for p in str(rel).strip("/").split("/") if p]
        return self._download(
            f"{self.stacks_folder()}/{safe_name(stack_id)}/" + "/".join(parts))

    def stack_index_path(self):
        return f"{self.ensure_folder(self.root_folder)}/stacks_index.csv"

    def stack_row(self, record):
        names = [str(f.get("name", "")) for f in record.get("files") or []]
        row = {key: record.get(key, "") for key in self.stack_index_columns()}
        row["n_files"] = len(names)
        row["files"] = "; ".join(names)
        return row

    def load_stack_index(self):
        """The list of saved analyses, newest first; empty if there is none."""
        import pandas as pd

        try:
            text = self._download(self.stack_index_path()).decode("utf-8")
            frame = pd.read_csv(io.StringIO(text), dtype=str).fillna("")
        except Exception:
            return pd.DataFrame(columns=self.stack_index_columns())
        if "saved_at" in frame.columns:
            frame = frame.sort_values("saved_at", ascending=False)
        return frame.reset_index(drop=True)

    def append_to_stack_index(self, record):
        """Add or replace one analysis's row."""
        import pandas as pd

        frame = self.load_stack_index()
        row = self.stack_row(record)
        if not frame.empty and "stack_id" in frame.columns:
            frame = frame[frame["stack_id"].astype(str) != str(row["stack_id"])]
        frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
        self.upload(self.ensure_folder(self.root_folder), "stacks_index.csv",
                    frame.to_csv(index=False))
        return frame

    def rebuild_stack_index(self):
        """Walk the stacks folder and write the list again from each
        analysis.json."""
        import pandas as pd

        listing = _request("GET", f"{self._by_path(self.stacks_folder())}:/children",
                           token=self.token())
        rows = []
        for item in listing.get("value", []):
            if "folder" not in item:
                continue
            record = self.load_stack(item["name"])
            if record:
                rows.append(self.stack_row(record))
        frame = pd.DataFrame(rows, columns=self.stack_index_columns())
        self.upload(self.ensure_folder(self.root_folder), "stacks_index.csv",
                    frame.to_csv(index=False))
        return frame


    # ------------------------------------------- a cell's own analyses
    #
    # Everything done with one cell, in that cell's folder: each analysis
    # (an AFM image, a stacked plot, a beat analysis…) in a sub-folder for
    # its tab, with item.json (every setting) beside its files, and one
    # line in cell_items_index.csv, so a cell's whole story is one folder
    # and one filter of one table:
    #
    #   <root>/cells/<cell>/Beat analysis/2026-11-18 164000 Plot 1/…
    #   <root>/cells/<cell>/Files/…            (raw files added by hand)
    #   <root>/cell_items_index.csv

    ITEM_FOLDERS = {"afm": "AFM output", "stack": "Stack",
                    "series": "Series", "beats": "Beat analysis",
                    "fourier": "Fourier", "force": "Force curve",
                    "across": "Across cells", "figure": "Figures"}
    ITEMS_FIRST = ["item_id", "cell", "kind", "name", "of_item", "of_name", "tag",
                   "analysed_by", "saved_at", "notes", "window", "source",
                   "file"]
    ITEMS_LAST = ["onedrive_path", "folder_url"]

    def cell_folder(self, cell):
        if not str(cell or "").strip():
            raise OneDriveError("Name the cell first.")
        return self.ensure_folder(safe_name(cell), self.cells_folder())

    def items_index_path(self, make=True):
        # Reading does not need the folder made: a download from a path
        # that is not there answers 404, which every reader already
        # treats as "nothing saved yet". Skipping the check saves a
        # round trip on every cold start, which is one of four.
        root = (self.ensure_folder(self.root_folder) if make
                else str(self.root_folder or "").strip("/"))
        return f"{root}/cell_items_index.csv"

    def item_row(self, record):
        """Its line in the index: which cell, what and when, then its
        results (a column each), then where it is."""
        row = {key: record.get(key, "") for key in self.ITEMS_FIRST}
        for key, value in (record.get("results") or {}).items():
            row[str(key)] = value
        row.update({key: record.get(key, "") for key in self.ITEMS_LAST})
        return row

    def _item_folder(self, cell, kind, item_id, make=False):
        where = self.ITEM_FOLDERS.get(kind, safe_name(kind))
        if make:
            return self.ensure_folder(safe_name(item_id), self.ensure_folder(
                where, self.cell_folder(cell)))
        return (f"{self.cells_folder()}/{safe_name(cell)}/{where}/"
                f"{safe_name(item_id)}")

    def save_item(self, record, files):
        with _ITEMS_WRITE_LOCK:
            return self._save_item_locked(record, files)

    def _save_item_locked(self, record, files):
        if not AFM_ACCESS_CONTROL:
            return self._save_item_impl(record, files)
        from afm_permissions import is_admin, analysis_write
        if is_admin():
            return self._save_item_impl(record, files)
        import uuid
        cell = str(record.get("cell", "")).strip()
        kind = str(record.get("kind", ""))
        if not cell or kind not in self.ITEM_FOLDERS:
            raise OneDriveError("Choose an existing cell and supported analysis type.")
        if safe_name(cell) not in self.cell_folders():
            raise OneDriveError("Only an administrator can create cells.")
        # Every researcher save is a new immutable analysis, even if the UI
        # supplied an old item ID. Never reuse a previous result folder.
        record = dict(record, item_id=f"{plain_name(record.get('item_id') or 'analysis')[:100]} {uuid.uuid4().hex}")
        for rel in files:
            if any(part in (".", "..") for part in str(rel).replace("\\", "/").split("/")):
                raise OneDriveError("Invalid analysis file path.")
        with analysis_write():
            return self._save_item_impl(record, files)

    def _save_item_impl(self, record, files):
        """
        Write one analysis into its cell's folder: ``record`` names the
        ``cell``, the ``kind`` (a key of ITEM_FOLDERS) and the ``item_id``;
        ``files`` maps a path inside its folder to its content. The files
        go up first, item.json after them, the index line last.
        """
        for need in ("cell", "kind", "item_id"):
            if not str(record.get(need, "")).strip():
                raise OneDriveError(f"The analysis needs a {need}.")
        # its folder's name in letters, digits, spaces, - and _ only:
        # OneDrive can refuse a path with brackets and the like (400,
        # Invalid request); its name is kept as typed
        record = dict(record, item_id=plain_name(record["item_id"]))
        folder = self._item_folder(record["cell"], record["kind"],
                                   record["item_id"], make=True)
        self._write_files(folder, files)
        record = dict(record, cell=str(record["cell"]).strip(),
                      item_id=safe_name(record["item_id"]),
                      onedrive_path=folder)
        record["folder_url"] = self.web_url(folder)
        self.upload(folder, "item.json",
                    json.dumps(record, indent=2, default=str))
        self.append_to_items_index(record)
        return record

    def delete_item(self, cell, kind, item_id):
        """An analysis taken out of its cell: its folder to OneDrive's
        recycle bin (from where it can be restored), its line out of the
        list of analyses."""
        folder = self._item_folder(cell, kind, item_id)
        self.__dict__.setdefault("_folders_seen", set()).discard(folder)
        try:
            _request("DELETE", self._by_path(folder), token=self.token())
        except OneDriveError as exc:
            if not _missing(exc):
                raise
        frame = self.load_items_index()
        if not frame.empty and {"item_id", "cell", "kind"} <= set(frame):
            gone = ((frame["item_id"].astype(str) == str(item_id))
                    & (frame["cell"].astype(str) == str(cell))
                    & (frame["kind"].astype(str) == str(kind)))
            self._put_items_index(frame[~gone])

    def item_files(self, cell, kind, item_id):
        """The files of a saved analysis (one folder down too: each
        signal's of a group), as paths inside its folder."""
        folder = self._item_folder(cell, kind, item_id)
        out = []
        for entry in self._children(folder):
            if "folder" in entry:
                out += [f"{entry['name']}/{e['name']}"
                        for e in self._children(f"{folder}/{entry['name']}")
                        if "file" in e]
            elif "file" in entry:
                out.append(entry["name"])
        return sorted(out)

    def delete_cell_file(self, cell, name, folder="Files"):
        """One of a cell's files to OneDrive's recycle bin."""
        root = "/".join(p for p in (self.root_folder.strip("/"), "cells") if p)
        path = "/".join(p for p in (root, safe_name(cell), folder, name) if p)
        _request("DELETE", self._by_path(path), token=self.token())
        self.forget_folder(path)

    # ------------------------------------------------ two cells in one

    def move_item(self, path, into, name=None):
        """
        One file or folder moved into the folder ``into`` (both paths from
        the drive's root), under ``name`` when it needs another one:
        OneDrive moves it where it stands, so nothing is read and written
        again, however large it is.
        """
        target = _request("GET", self._by_path(into), token=self.token())
        body = {"parentReference": {"id": target.get("id")}}
        if name:
            body["name"] = name
        answer = _request("PATCH", self._by_path(path), token=self.token(),
                          data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
        seen = self.__dict__.setdefault("_folders_seen", set())
        for known in [f for f in seen
                      if f == path or f.startswith(f"{path}/")]:
            seen.discard(known)
        return answer

    # A small, durable plan stays in the source until all records/indexes
    # are written. Re-running the same pair resumes the same paths.
    MERGE_PLAN = "_afm_merge_pending.json"

    FILE_MOVE_PLAN = "_afm_file_move_pending.json"

    def _file_move_admin(self):
        if AFM_ACCESS_CONTROL:
            from afm_permissions import require_admin
            require_admin()

    def _file_move_folder(self, path):
        info = self._merge_exists(path)
        if not info or "folder" not in info or not info.get("id"):
            raise OneDriveError(f"Cannot verify existing OneDrive folder {path}.")
        return str(info["id"])

    def _file_move_write(self, path, value):
        # Unlike upload(), never recreate a missing cell on a stale path.
        _request("PUT", self._by_path(path) + ":/content", token=self.token(),
                 data=json.dumps(value, indent=2, default=str).encode("utf-8"),
                 headers={"Content-Type": "application/json"}, tries=0)

    def pending_file_move(self, cell):
        """Look up the durable recovery plan only on explicit admin request."""
        self._file_move_admin()
        path = f"{self.cells_folder()}/{safe_name(cell)}"
        folder_id = self._file_move_folder(path)
        plan = self._merge_read_json(f"{path}/{self.FILE_MOVE_PLAN}", folder_id)
        if plan is None:
            return None
        if plan.get("source") != path or plan.get("source_id") != folder_id:
            raise OneDriveError("The file move recovery journal does not match this cell.")
        return {"source": plan["cell"], "target": plan["into"],
                "files": plan["requested"]}

    def move_cell_files(self, cell, into, files=None, progress=None):
        """Move individual raw/media files, never cells or saved analyses.

        A journal records the immutable IDs and collision-free names before
        the first PATCH. Retry the same selection or pass files=None to
        resume that journal. Never delete/replace a destination file.
        """
        self._file_move_admin()
        cell, into = str(cell or "").strip(), str(into or "").strip()
        if not cell or not into or self._merge_key(cell) == self._merge_key(into):
            raise OneDriveError("Choose two different existing cells.")
        def say(message):
            if progress is not None:
                progress(message)
        def requested(entries):
            result, seen = [], set()
            for item in entries:
                name, folder = str(item.get("name") or ""), item.get("folder", "Files")
                if (not name or name in (".", "..") or "/" in name or "\\" in name
                        or folder not in ("", "Files", "Pictures")
                        or (folder == "" and not picture_kind(name))):
                    raise OneDriveError("Only individual files in Files/Pictures or root photos/videos can be moved.")
                key = (folder, name.casefold())
                if key not in seen:
                    seen.add(key)
                    result.append({"name": name, "folder": folder, "id": str(item.get("id") or "")})
            return result
        def signature(entries):
            return sorted((x["folder"], x["name"].casefold()) for x in entries)
        with _ITEMS_WRITE_LOCK:
            root = self.cells_folder()
            source, target = f"{root}/{safe_name(cell)}", f"{root}/{safe_name(into)}"
            try:
                say("Checking both cells")
                sid, tid = self._file_move_folder(source), self._file_move_folder(target)
                journal = f"{source}/{self.FILE_MOVE_PLAN}"
                plan = self._merge_read_json(journal, sid)
                if plan is not None:
                    if (plan.get("source") != source or plan.get("source_id") != sid
                            or plan.get("target") != target or plan.get("target_id") != tid
                            or (files is not None and signature(requested(files)) != signature(plan["requested"]))):
                        raise OneDriveError("This cell already has a different unfinished file move. Use Check unfinished file moves on the source cell to resume the saved operation.")
                elif files is None:
                    raise OneDriveError("There is no unfinished file move for this cell.")
                for path, ident in ((source, sid), (target, tid)):
                    if self._merge_read_json(f"{path}/{self.MERGE_PLAN}", ident) is not None:
                        raise OneDriveError("Finish the pending cell merge/rename before moving individual files.")
                if self._merge_read_json(f"{target}/{self.FILE_MOVE_PLAN}", tid) is not None:
                    raise OneDriveError("The destination has an unfinished file move. Finish that move first.")
                if plan is None:
                    chosen = requested(files)
                    if not chosen:
                        raise OneDriveError("Select at least one file.")
                    say("Planning safe file names")
                    src_lists, dst_lists, src_ids, dst_ids = {}, {}, {}, {}
                    # Read once per affected folder; include all media locations
                    # in collision checks because cover/video fields use names.
                    for folder in ("", "Files", "Pictures"):
                        sp = f"{source}/{folder}".rstrip("/")
                        dp = f"{target}/{folder}".rstrip("/")
                        for path, lists, ids in ((sp, src_lists, src_ids), (dp, dst_lists, dst_ids)):
                            info = self._merge_exists(path)
                            if info is None:
                                continue
                            if "folder" not in info or not info.get("id"):
                                raise OneDriveError(f"Cannot verify {path} as a folder.")
                            ids[folder] = str(info["id"])
                            lists[folder] = self._merge_children_id(info["id"])
                    source_tags = self._merge_read_json(f"{source}/file_tags.json", sid) or {} if any(x["folder"] == "Files" for x in chosen) else {}
                    target_tags = self._merge_read_json(f"{target}/file_tags.json", tid) or {} if any(x["folder"] == "Files" for x in chosen) else {}
                    legacy = (self._merge_read_json(f"{source}/record.json", sid)
                              if any(x.get("name", "").casefold() == "record.json" for x in src_lists.get("", [])) else None)
                    references = {str((legacy or {}).get(k) or "").replace("\\", "/").casefold()
                                  for k in ("video_path", "thumbnail_path")}
                    taken = {folder: {x["name"].casefold() for x in dst_lists.get(folder, [])}
                             for folder in ("", "Files", "Pictures")}
                    taken["Files"].update(str(k).casefold() for k in target_tags)
                    media_names = set().union(*taken.values())
                    moves = []
                    for item in chosen:
                        folder, name = item["folder"], item["name"]
                        entry = next((x for x in src_lists.get(folder, [])
                                      if x["name"].casefold() == name.casefold()), None)
                        if not entry or "file" not in entry or not entry.get("id"):
                            raise OneDriveError(f"File {name} is missing or cannot be verified. Refresh the source cell.")
                        if item["id"] and item["id"] != str(entry["id"]):
                            raise OneDriveError(f"{name} changed since the list was opened. Refresh the source cell.")
                        name = entry["name"]
                        sp = f"{source}/{folder}".rstrip("/")
                        dp = f"{target}/{folder}".rstrip("/")
                        src = f"{sp}/{name}"
                        if legacy and (src.casefold() in references or
                                       (folder == "" and (name.casefold() == "thumbnail.png" or
                                           name.casefold() in {r.rsplit("/", 1)[-1] for r in references}))):
                            raise OneDriveError(f"{name} belongs to a saved fitting record. Move its analysis separately; the original is unchanged.")
                        if folder not in dst_ids:
                            self.forget_folder(dp)
                            self.ensure_folder(folder, target)
                            dst_ids[folder] = self._file_move_folder(dp)
                        occupied = taken[folder] | media_names if picture_kind(name) else taken[folder]
                        new = self._merge_new_name(name, cell, occupied)
                        taken[folder].add(new.casefold())
                        media_names.add(new.casefold())
                        tag_key = next((k for k in source_tags if str(k).casefold() == name.casefold()), None) if folder == "Files" else None
                        moves.append({"source": src, "target": f"{dp}/{new}",
                                      "id": str(entry["id"]), "folder": False,
                                      "source_parent_id": src_ids[folder], "target_parent_id": dst_ids[folder],
                                      "source_folder": folder, "name": name, "new_name": new,
                                      "tag_key": tag_key, "tag": source_tags.get(tag_key)})
                    plan = {"cell": cell, "into": into, "source": source, "target": target,
                            "source_id": sid, "target_id": tid, "requested": chosen, "moves": moves}
                    self._file_move_write(journal, plan)
                # A corrupt/edited journal cannot authorize a move outside
                # the two exact cell folders; never move a folder or record.
                moves = plan["moves"]
                if not moves or len(moves) != len(plan["requested"]):
                    raise OneDriveError("Invalid file move journal. Leave it in place.")
                for move in moves:
                    folder = move["source_folder"]
                    if (folder not in ("", "Files", "Pictures") or move.get("folder") is not False
                            or not move.get("id") or not move.get("source_parent_id") or not move.get("target_parent_id")
                            or any(not n or n in (".", "..") or "/" in n or "\\" in n for n in (move["name"], move["new_name"]))
                            or (folder == "" and not (picture_kind(move["name"]) and picture_kind(move["new_name"])))
                            or move["source"] != f"{source}/{folder}/{move['name']}".replace("//", "/")
                            or move["target"] != f"{target}/{folder}/{move['new_name']}".replace("//", "/")):
                        raise OneDriveError("Invalid or unsafe file move journal. Leave it in place.")
                for i, move in enumerate(moves, 1):
                    say(f"Moving {i}/{len(moves)}: {move['name']}")
                    self._merge_apply_move(move)
                say("Updating tags and cell previews")
                if self._file_move_folder(source) != sid or self._file_move_folder(target) != tid:
                    raise OneDriveError("A cell folder changed during the operation.")
                tagged = [m for m in moves if m.get("tag_key") is not None]
                if tagged:
                    old_tags = self._merge_read_json(f"{source}/file_tags.json", sid) or {}
                    new_tags = self._merge_read_json(f"{target}/file_tags.json", tid) or {}
                    old_before, new_before = dict(old_tags), dict(new_tags)
                    raw_id = self._file_move_folder(f"{source}/Files")
                    remaining = {e["name"].casefold() for e in self._merge_children_id(raw_id)}
                    for move in tagged:
                        key, value, new = move["tag_key"], move["tag"], move["new_name"]
                        existing = next((k for k in new_tags if str(k).casefold() == new.casefold()), None)
                        if existing is not None and new_tags[existing] != value:
                            raise OneDriveError(f"The destination tag for {new} changed. The move journal was kept.")
                        if existing is None:
                            new_tags[new] = value
                        if key in old_tags and move["name"].casefold() not in remaining:
                            if old_tags[key] != value:
                                raise OneDriveError(f"The source tag for {key} changed. The move journal was kept.")
                            old_tags.pop(key)
                    # Target first, then source; both writes are idempotent.
                    if new_tags != new_before:
                        self._file_move_write(f"{target}/file_tags.json", new_tags)
                    if old_tags != old_before:
                        self._file_move_write(f"{source}/file_tags.json", old_tags)
                moved_media = {m["name"].casefold() for m in moves if picture_kind(m["name"])}
                if moved_media:
                    remaining = set()
                    for folder in ("", "Files", "Pictures"):
                        path = f"{source}/{folder}".rstrip("/")
                        info = self._merge_exists(path)
                        if info:
                            remaining.update(e["name"].casefold() for e in self._merge_children_id(info["id"])
                                             if "file" in e and picture_kind(e["name"]))
                    missing = moved_media - remaining
                    if missing:
                        frame = self.load_cells_index()
                        card = self._merge_card(cell, frame, source)
                        rows = frame[frame["cell"].astype(str).map(self._merge_key) == self._merge_key(cell)] if "cell" in frame else frame.iloc[:0]
                        indexed = rows.iloc[-1].to_dict() if not rows.empty else {}
                        edits = {}
                        for key in ("cover", "video"):
                            actual = str(card.get(key) or "")
                            # If the prior attempt wrote cell.json but not the
                            # index, repair the index on resume too.
                            if actual.casefold() in missing or (not actual and str(indexed.get(key) or "").casefold() in missing):
                                edits[key] = ""
                        if edits:
                            self.save_cell_info(dict(card, **edits, cell=cell), associate_calibration=False)
                say("Finishing file move")
                if self._merge_read_json(journal, sid) != plan:
                    raise OneDriveError("The recovery journal changed. It was not removed.")
                entry = next((e for e in self._merge_children_id(sid)
                              if e["name"].casefold() == self.FILE_MOVE_PLAN.casefold()), None)
                if not entry or not entry.get("id") or "folder" in entry:
                    raise OneDriveError("Cannot verify the recovery journal.")
                try:
                    _request("DELETE", self._merge_id_url(entry["id"]), token=self.token(),
                             headers={"If-Match": entry["eTag"]} if entry.get("eTag") else None, tries=0)
                except OneDriveError as exc:
                    if not _missing(exc):
                        raise
                if self._merge_read_json(journal, sid) is not None:
                    raise OneDriveError("The recovery journal is still present. Resume to finish.")
                return {"source": cell, "target": into, "files": [{"name": m["name"], "new_name": m["new_name"], "folder": m["source_folder"]} for m in moves]}
            finally:
                MANAGER.invalidate()
                self.forget_folder(source)
                self.forget_folder(target)

    def _merge_id_url(self, item_id):
        return f"{GRAPH}{self._drive()}/items/{urllib.parse.quote(str(item_id), safe='')}"

    def _merge_list_url(self, url):
        """A strict paginated listing: a failed request is never an empty folder."""
        out = []
        while url:
            listing = _request("GET", url, token=self.token())
            if not isinstance(listing, dict) or not isinstance(listing.get("value"), list):
                raise OneDriveError("OneDrive returned an invalid folder listing.")
            out.extend(listing["value"])
            url = listing.get("@odata.nextLink")
        return out

    def _merge_children_id(self, folder_id):
        if not folder_id:
            raise OneDriveError("The folder has no OneDrive item ID.")
        return self._merge_list_url(self._merge_id_url(folder_id) + "/children")

    def _merge_children(self, path, folder_id=None):
        """Strict merge-only listing, falling back to the stable folder ID."""
        if folder_id:
            return self._merge_children_id(folder_id)
        try:
            suffix = ":/children" if path else "/children"
            return self._merge_list_url(self._by_path(path) + suffix)
        except OneDriveError as exc:
            if not _missing(exc):
                raise
            info = self._merge_exists(path)
            if not info or not info.get("id") or "file" in info:
                raise OneDriveError(f"Cannot verify folder {path!r}; OneDrive reported it unavailable. Do not recycle it.") from exc
            return self._merge_children_id(info["id"])

    def _merge_exists(self, path):
        """A path-based 410 can be stale: verify through its parent listing."""
        try:
            return _request("GET", self._by_path(path), token=self.token())
        except OneDriveError as exc:
            if not _missing(exc):
                raise
            # Work from the parent if a path lookup (e.g. a name containing
            # '#' or a recently moved folder) is temporarily unavailable.
            if not path or "/" not in path:
                return None
            parent, name = path.rsplit("/", 1)
            info = self._merge_exists(parent)
            if not info or "file" in info:
                return None
            # First try the normal listing. If that path is stale, use the
            # parent's actual item ID rather than interpreting a 410 as empty.
            rows = self._merge_children(parent)
            return next((e for e in rows
                         if str(e.get("name", "")).casefold() == name.casefold()), None)

    def _merge_read_json(self, path, parent_id=None):
        """Read merge metadata safely, including an existing v10 journal."""
        try:
            raw = self._download(path)
        except OneDriveError as exc:
            if not _missing(exc):
                raise
            parent, name = path.rsplit("/", 1)
            rows = self._merge_children(parent, parent_id)
            entry = next((e for e in rows if e["name"].casefold() == name.casefold()), None)
            if entry is None:
                return None
            if "folder" in entry or not entry.get("id"):
                raise OneDriveError(f"Cannot verify metadata file {path}. The merge plan was not replaced.") from exc
            raw = _request("GET", self._merge_id_url(entry["id"]) + "/content",
                           token=self.token(), raw=True)
        try:
            value = json.loads(raw.decode("utf-8"))
        except (UnicodeError, ValueError) as exc:
            raise OneDriveError(f"Invalid JSON record: {path}") from exc
        if not isinstance(value, dict):
            raise OneDriveError(f"Invalid JSON record: {path}")
        return value

    @staticmethod
    def _merge_location(item, parent_id, name, expected):
        return (str(item.get("id") or "") == str(expected)
                and "deleted" not in item
                and str((item.get("parentReference") or {}).get("id") or "") == str(parent_id)
                and str(item.get("name") or "").casefold() == name.casefold())

    def _merge_apply_move(self, move):
        """Move by immutable ID; retry an ambiguous 410 only after verification.

        A v10 journal already contains the IDs, so no planning or naming
        decisions need to be repeated. A 410 is not proof of success.
        """
        src, dst = move["source"], move["target"]
        parent, name = dst.rsplit("/", 1)
        old_parent, old_name = src.rsplit("/", 1)
        expected = move.get("id")
        if not expected:
            # A legacy response without an ID cannot prove a previously
            # completed move from the filename alone.
            rows = self._merge_children(old_parent)
            source = next((e for e in rows if e["name"].casefold() == old_name.casefold()), None)
            if source is None:
                raise OneDriveError(f"Cannot verify moved file/folder {src} → {dst}: saved item ID is missing.")
            expected = source.get("id")
            if not expected:
                # Compatibility with drivers that omit child IDs, but
                # never guess that a missing source was successfully moved.
                if any(e["name"].casefold() == name.casefold() for e in self._merge_children(parent)):
                    raise OneDriveError(f"Destination {dst} is occupied. No file was overwritten.")
                self.move_item(src, parent, name=name)
                return True
        # The destination parent must be a real folder with a stable ID.
        dest = self._merge_exists(parent)
        if not dest or "file" in dest or not dest.get("id"):
            raise OneDriveError(f"Cannot verify destination folder {parent}.")
        dest_id = str(dest["id"])
        if move.get("target_parent_id") and str(move["target_parent_id"]) != dest_id:
            raise OneDriveError(f"Destination folder {parent} changed after the merge started.")
        url = self._merge_id_url(expected)
        last = None
        attempted = False
        for attempt in range(3):
            try:
                info = _request("GET", url, token=self.token())
            except OneDriveError as exc:
                if not _missing(exc):
                    raise
                last = exc
                if attempt < 2:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise OneDriveError(
                    f"OneDrive cannot locate the saved item ID for {src} → {dst}. "
                    "The item may have been moved elsewhere or recycled. "
                    "Neither cell was recycled; inspect both folders in OneDrive and retry."
                ) from exc
            if self._merge_location(info, dest_id, name, expected):
                # A successful move whose previous response/path was lost.
                self.forget_folder(src)
                return attempted
            source_parent = self._merge_exists(old_parent)
            if not source_parent or "file" in source_parent or not source_parent.get("id"):
                raise OneDriveError(f"Cannot verify former parent folder {old_parent} for {src}.")
            old_id = str(source_parent["id"])
            if move.get("source_parent_id") and str(move["source_parent_id"]) != old_id:
                raise OneDriveError(f"Source folder {old_parent} changed after the merge started.")
            if not self._merge_location(info, old_id, old_name, expected):
                raise OneDriveError(f"The saved item for {src} is no longer in its original or planned location. No item was overwritten.")
            if ("folder" in info) != bool(move.get("folder")):
                raise OneDriveError(f"Item type changed for {src}; no move was attempted.")
            target = next((e for e in self._merge_children_id(dest_id)
                           if e["name"].casefold() == name.casefold()), None)
            if target is not None:
                if str(target.get("id")) == str(expected):
                    # Source metadata and target listing disagree. Wait for
                    # Graph to converge; never PATCH on conflicting evidence.
                    last = OneDriveError(f"OneDrive listings disagree about {dst}.")
                    if attempt < 2:
                        time.sleep(0.5 * (attempt + 1))
                        continue
                    raise last
                raise OneDriveError(f"Destination {dst} is now occupied. No file was overwritten.")
            body = {"parentReference": {"id": dest_id}, "name": name}
            headers = {"Content-Type": "application/json"}
            if info.get("eTag"):
                headers["If-Match"] = info["eTag"]
            attempted = True
            try:
                # Explicitly disable generic network retries on this mutation.
                # Re-read the stable ID before a retry, since the PATCH may
                # have committed even when its response was a 410/timeout.
                reply = _request("PATCH", url, token=self.token(),
                                 data=json.dumps(body).encode(), headers=headers, tries=0)
            except OneDriveError as exc:
                # A busy drive observes the shared Retry-After cooldown;
                # stop immediately rather than issue extra Graph reads.
                if MANAGER.remaining() > 0 or "429" in str(exc):
                    raise
                if not (_missing(exc) or "409" in str(exc) or "412" in str(exc)
                        or "could not reach" in str(exc).lower()
                        or any(code in str(exc) for code in ("500", "502", "503", "504"))):
                    raise
                last = exc
                if attempt < 2:
                    time.sleep(0.5 * (attempt + 1))
                continue
            if self._merge_location(reply, dest_id, name, expected):
                self.forget_folder(src)
                return True
            # The PATCH response should identify the new parent; if not,
            # re-read the real item rather than assuming success.
            last = OneDriveError(f"OneDrive did not confirm the new parent for {dst}.")
        # The last request could have succeeded before returning a 410.
        info = _request("GET", url, token=self.token())
        if self._merge_location(info, dest_id, name, expected):
            self.forget_folder(src)
            return attempted
        raise OneDriveError(f"Move could not be verified for {src} → {dst}. The original plan is retained. Last Graph response: {last}") from last

    def _merge_json(self, path):
        try:
            value = json.loads(self._download(path).decode("utf-8"))
        except OneDriveError as exc:
            if _missing(exc):
                return None
            raise
        if not isinstance(value, dict):
            raise OneDriveError(f"Invalid JSON record: {path}")
        return value

    @staticmethod
    def _merge_key(value):
        return safe_name(str(value)).casefold()

    def _merge_card(self, cell, frame, path):
        # Old cards sometimes exist only in the CSV. Prefer the actual card
        # (including intentionally blank values), use CSV for missing fields.
        rows = frame[frame["cell"].astype(str).map(self._merge_key)
                     == self._merge_key(cell)] if "cell" in frame else frame.iloc[:0]
        indexed = rows.iloc[-1].to_dict() if not rows.empty else {}
        actual = self._merge_read_json(f"{path}/cell.json") or {}
        return dict(indexed, **actual)

    def _merge_buckets(self):
        mapping = dict(self.ITEM_FOLDERS)
        for kind in ("force_motion", "value", "test", "data"):
            mapping.setdefault(kind, safe_name(kind))
        return {name.casefold(): kind for kind, folder in mapping.items()
                for name in (kind, folder)}, mapping

    @staticmethod
    def _merge_new_name(name, cell, taken, is_folder=False, analysis=False):
        # Graph names are case insensitive. Never choose the same suffix
        # twice; filenames with a dot in a folder name are not extensions.
        if name.casefold() not in taken:
            return name
        import os
        stem, ext = (name, "") if is_folder else os.path.splitext(name)
        suffix = (f" from {plain_name(cell)[:55]}" if analysis else
                  f" (from {plain_name(cell)[:55]})")
        n = 1
        while True:
            tail = suffix + (f" {n}" if n > 1 else "") + ext
            candidate = (plain_name if analysis else safe_name)(stem[:max(1, 240-len(tail))] + tail)
            if candidate.casefold() not in taken:
                return candidate
            n += 1

    def _merge_plan(self, source, target, cell, source_id=None, target_id=None):
        """Plan only the two cells, with collision-free destination paths."""
        buckets, canonical = self._merge_buckets()
        moves = []
        root_source = self._merge_children(source, source_id)
        root_target = self._merge_children(target, target_id)
        source_by = {e["name"].casefold(): e for e in root_source}
        target_by = {e["name"].casefold(): e for e in root_target}
        legacy = self._merge_read_json(f"{source}/record.json", source_id) if "record.json" in source_by else None
        fit_files = set()
        archive = None
        if legacy is not None:
            fit_files = {"record.json", "curve.csv", "thumbnail.png"}
            for field in ("video_path", "thumbnail_path"):
                val = str(legacy.get(field) or "")
                if val.startswith(source + "/"):
                    fit_files.add(val[len(source)+1:].casefold())
            fit_files &= set(source_by)
            if any(k in target_by for k in fit_files):
                # Keep the old fitted curve and record together. Do not
                # scatter them as separately renamed root files.
                archive_name = self._merge_new_name("Merged fit", cell, set(target_by), True)
                if archive_name == "Merged fit":
                    archive_name = self._merge_new_name(
                        f"Merged fit (from {plain_name(cell)[:55]})", cell, set(target_by), True)
                archive = f"{target}/{archive_name}"
                self.ensure_folder(archive_name, target)
                target_by[archive_name.casefold()] = {"name": archive_name, "folder": {}}

        parent_ids = {target: target_id}
        def add(src, dst, entry):
            dest_parent = dst.rsplit("/", 1)[0]
            if dest_parent not in parent_ids and entry.get("id"):
                info = self._merge_exists(dest_parent)
                if not info or not info.get("id") or "file" in info:
                    raise OneDriveError(f"Cannot verify destination folder {dest_parent}.")
                parent_ids[dest_parent] = info["id"]
            moves.append({"source": src, "target": dst, "id": entry.get("id"),
                          "folder": "folder" in entry,
                          "source_parent_id": (entry.get("parentReference") or {}).get("id"),
                          "target_parent_id": parent_ids.get(dest_parent)})

        def plan_dir(src, dst, inside_items=False):
            dest = {e["name"].casefold(): e for e in self._merge_children(dst)}
            for entry in self._merge_children(src):
                name, folder = entry["name"], "folder" in entry
                old = dest.get(name.casefold())
                if old and folder and "folder" in old and not inside_items:
                    plan_dir(f"{src}/{name}", f"{dst}/{old['name']}")
                else:
                    new = self._merge_new_name(name, cell, set(dest), folder)
                    add(f"{src}/{name}", f"{dst}/{new}", entry)
                    dest[new.casefold()] = dict(entry, name=new)

        # Plan files first, and group analysis containers by kind. Legacy
        # plain kind folders and modern names belong to the same kind.
        source_groups = {}
        for entry in root_source:
            name, low, folder = entry["name"], entry["name"].casefold(), "folder" in entry
            if low in ("cell.json", self.MERGE_PLAN.casefold()):
                if folder:
                    raise OneDriveError(f"Unexpected folder named {name}; resolve it before merging.")
                continue
            if archive and low in fit_files:
                add(f"{source}/{name}", f"{archive}/{name}", entry)
                continue
            if folder and low in buckets:
                source_groups.setdefault(buckets[low], []).append(entry)
                continue
            old = target_by.get(low)
            if old and folder and "folder" in old:
                plan_dir(f"{source}/{name}", f"{target}/{old['name']}")
            else:
                # If a standard raw/picture container is blocked by a file,
                # stop rather than silently making its contents invisible.
                if old and folder and low in ("files", "pictures"):
                    raise OneDriveError(f"{target}/{name} is blocked by a file; resolve that name before merging.")
                new = self._merge_new_name(name, cell, set(target_by), folder)
                add(f"{source}/{name}", f"{target}/{new}", entry)
                target_by[new.casefold()] = dict(entry, name=new)
        for kind, group in source_groups.items():
            existing = [e for e in root_target if "folder" in e and
                        buckets.get(e["name"].casefold()) == kind]
            wanted = canonical[kind]
            if not existing and len(group) == 1 and wanted.casefold() not in target_by:
                entry = group[0]
                add(f"{source}/{entry['name']}", f"{target}/{wanted}", entry)
                target_by[wanted.casefold()] = dict(entry, name=wanted)
                continue
            if not existing:
                if wanted.casefold() in target_by:
                    raise OneDriveError(f"Analysis folder {wanted} is blocked by a file.")
                self.ensure_folder(wanted, target)
                existing = [{"name": wanted, "folder": {}}]
            dest = next((e for e in existing if e["name"].casefold() == wanted.casefold()), existing[0])
            base = f"{target}/{dest['name']}"
            taken = {e["name"].casefold() for bucket in existing
                     for e in self._merge_children(f"{target}/{bucket['name']}")}
            for group_entry in group:
                src = f"{source}/{group_entry['name']}"
                for entry in self._merge_children(src):
                    name = entry["name"]
                    new = self._merge_new_name(name, cell, taken, "folder" in entry, analysis="folder" in entry)
                    add(f"{src}/{name}", f"{base}/{new}", entry)
                    taken.add(new.casefold())
        return moves, archive

    @staticmethod
    def _merge_mapped_path(path, moves):
        text = str(path or "")
        for move in moves:
            old = move["source"]
            if text.casefold() == old.casefold() or text.casefold().startswith(old.casefold() + "/"):
                return move["target"] + text[len(old):]
        return text

    def _merge_records(self, cell, into, source, target, moves, target_id=None):
        """Read and fix item.json in the two-cell destination only.

        Use the actual folder name as item_id, and replace stale links.
        Remember the former identity so an interrupted index update can be
        resumed without confusing a same-named target analysis.
        """
        buckets, _ = self._merge_buckets()
        records = []
        lookup = {}
        physical = set()
        for entry in self._merge_children(target, target_id):
            kind = buckets.get(entry["name"].casefold())
            if not kind or "folder" not in entry:
                continue
            base = f"{target}/{entry['name']}"
            for item in self._merge_children(base, entry.get("id")):
                if "folder" not in item:
                    continue
                folder = f"{base}/{item['name']}"
                record = self._merge_read_json(f"{folder}/item.json", item.get("id"))
                if record is None:
                    continue   # an incomplete/unindexed save; files are kept
                current = dict(record)
                key = (str(record.get("kind") or kind), item["name"].casefold())
                if key in physical:
                    raise OneDriveError(f"Two legacy analysis folders have the same ID: {key}. Resolve the ambiguity before finishing.")
                physical.add(key)
                # Recover identity from the durable move plan, including
                # folders that moved wholesale. Old merges left old paths.
                prior = str(record.get("onedrive_path") or "")
                from_path = next((m["source"] + folder[len(m["target"]):]
                    for m in moves if folder.casefold() == m["target"].casefold()
                    or folder.casefold().startswith(m["target"].casefold() + "/")), "")
                if from_path and from_path.casefold().startswith(source.casefold()+"/"):
                    if self._merge_key((record.get("_afm_merge_origin") or {}).get("cell", "")) != self._merge_key(cell):
                        record["_afm_merge_origin"] = {
                            "cell": cell, "item_id": from_path.rsplit("/", 1)[-1],
                            "path": from_path, "of_item": record.get("of_item", "")}
                elif (prior.casefold().startswith(source.casefold()+"/") or
                      self._merge_key(record.get("cell", "")) == self._merge_key(cell)):
                    if self._merge_key((record.get("_afm_merge_origin") or {}).get("cell", "")) != self._merge_key(cell):
                        record["_afm_merge_origin"] = {
                            "cell": cell, "item_id": str(record.get("item_id") or item["name"]),
                            "path": prior, "of_item": record.get("of_item", "")}
                origin = record.get("_afm_merge_origin") or {}
                if self._merge_key(origin.get("cell", "")) == self._merge_key(cell):
                    lookup.setdefault(str(origin.get("item_id", "")).casefold(), []).append(record)
                record.update(cell=into, kind=key[0], item_id=item["name"], onedrive_path=folder)
                if current.get("onedrive_path") != folder or current.get("item_id") != item["name"] or current.get("cell") != into:
                    # Read the URL from the actual moved folder; a transient
                    # error should pause the merge instead of losing the link.
                    info = self._merge_exists(folder)
                    if info is None:
                        raise OneDriveError(f"Moved analysis folder is not readable yet: {folder}")
                    record["folder_url"] = info.get("webUrl") or ""
                records.append((folder, current, record))
        changed = 0
        for folder, current, record in records:
            origin = record.get("_afm_merge_origin") or {}
            # A moved figure's parent may have acquired a new folder ID.
            old_parent = str(origin.get("of_item", record.get("of_item")) or "").casefold()
            if self._merge_key(origin.get("cell", "")) == self._merge_key(cell) and old_parent:
                matches = [r for r in lookup.get(old_parent, []) if r.get("kind") != "figure"]
                # Also match directly by the new id after an earlier retry.
                if len(matches) == 1:
                    record["of_item"] = matches[0]["item_id"]
            if record != current:
                self.upload(folder, "item.json", json.dumps(record, indent=2, default=str))
                changed += 1
        return records, changed

    def _merge_index(self, cell, into, source, target, moves, records):
        """Reconcile indexed rows with physical records; never silently drop a
        source row whose file cannot be found, including old partial merges."""
        import pandas as pd
        frame = self.load_items_index()
        if not frame.empty and not {"cell", "kind", "item_id"} <= set(frame):
            raise OneDriveError("The saved-analysis index has missing columns. Back it up and repair before merging.")
        def key(row):
            return (str(row.get("kind") or ""), str(row.get("item_id") or "").casefold())
        by_path = {folder.casefold(): rec for folder, _, rec in records}
        by_key = {key(rec): rec for _, _, rec in records}
        by_origin = {}
        for _, _, rec in records:
            origin = rec.get("_afm_merge_origin") or {}
            if self._merge_key(origin.get("cell", "")) == self._merge_key(cell):
                by_origin.setdefault((str(rec["kind"]), str(origin.get("item_id") or "").casefold()), []).append(rec)
        kept, rebuilt, moved_rows = [], {}, 0
        for row in frame.to_dict("records"):
            row_key = self._merge_key(row.get("cell", ""))
            if row_key not in {self._merge_key(cell), self._merge_key(into)}:
                kept.append(row)
                continue
            is_source = row_key == self._merge_key(cell)
            old_path = row.get("onedrive_path")
            rec = None
            if isinstance(old_path, str) and old_path:
                rec = by_path.get(self._merge_mapped_path(old_path, moves).casefold())
            if is_source and (rec is None or
                    self._merge_key((rec.get("_afm_merge_origin") or {}).get("cell", "")) != self._merge_key(cell)):
                matches = by_origin.get(key(row), [])
                rec = matches[0] if len(matches) == 1 else None
            if not is_source and rec is None:
                rec = by_key.get(key(row))
            if rec is None:
                raise OneDriveError(f"Cannot verify indexed analysis {row.get('item_id')} of {row.get('cell')}. No source folder was recycled.")
            # Retain legacy columns as well as current scientific results.
            new = dict(row, **self.item_row(rec))
            for k in ("of_item", "of_name", "tag", "window"):
                if k in rec:
                    new[k] = rec[k]
            rebuilt[key(rec)] = dict(rebuilt.get(key(rec), {}), **new)
            moved_rows += int(is_source)
        for _, _, rec in records:
            row = self.item_row(rec)
            for k in ("of_item", "of_name", "tag", "window"):
                if k in rec:
                    row[k] = rec[k]
            rebuilt[key(rec)] = dict(rebuilt.get(key(rec), {}), **row)
        result = pd.DataFrame(kept + list(rebuilt.values()), columns=list(dict.fromkeys(
            list(frame.columns) + [k for r in rebuilt.values() for k in r])))
        return self._put_items_index(result), moved_rows

    def _merge_empty(self, path, root=True, folder_id=None):
        for item in self._merge_children(path, folder_id):
            if "folder" in item:
                if not self._merge_empty(f"{path}/{item['name']}", False, item.get("id")):
                    return False
            elif not (root and item["name"].casefold() in ("cell.json", self.MERGE_PLAN.casefold())):
                return False
        return True

    def _merge_validate_plan(self, plan, source, target):
        if (plan.get("source") != source or plan.get("target") != target
                or not isinstance(plan.get("moves"), list)):
            raise OneDriveError("Invalid saved merge plan. No files were moved.")
        seen_source, seen_target, seen_ids = set(), set(), set()
        for move in plan["moves"]:
            if not isinstance(move, dict):
                raise OneDriveError("Invalid saved move entry.")
            a, b = move.get("source"), move.get("target")
            if not (isinstance(a, str) and isinstance(b, str)
                    and a.startswith(source + "/") and b.startswith(target + "/")
                    and all(p not in (".", "..", "") for p in a.split("/") + b.split("/"))):
                raise OneDriveError("Invalid saved merge paths. No files were moved.")
            ident = move.get("id")
            if (a.casefold() in seen_source or b.casefold() in seen_target
                    or (ident and str(ident) in seen_ids)):
                raise OneDriveError("The saved merge contains duplicate move identities.")
            seen_source.add(a.casefold()); seen_target.add(b.casefold())
            if ident:
                seen_ids.add(str(ident))

    def _merge_retarget_locations(self, plan):
        """Verify EVERY planned item by ID before reversing any move."""
        parents, listings = {}, {}
        result = []
        def get_parent(path, expected=None):
            if path not in parents:
                info = self._merge_exists(path)
                if not info or "file" in info or not info.get("id"):
                    raise OneDriveError(f"Cannot verify former or destination folder {path}.")
                parents[path] = str(info["id"])
            ident = parents[path]
            if expected and str(expected) != ident:
                raise OneDriveError(f"Folder {path} changed since the saved merge began.")
            return ident
        for move in plan["moves"]:
            src, dst, ident = move["source"], move["target"], move.get("id")
            if not ident:
                raise OneDriveError(f"The saved plan does not identify {src} by a permanent ID. A safe redirect cannot be verified.")
            old_parent, old_name = src.rsplit("/", 1)
            new_parent, new_name = dst.rsplit("/", 1)
            old_id = get_parent(old_parent, move.get("source_parent_id"))
            new_id = get_parent(new_parent, move.get("target_parent_id"))
            info = _request("GET", self._merge_id_url(ident), token=self.token())
            if ("folder" in info) != bool(move.get("folder")):
                raise OneDriveError(f"Item type changed for {src}; the old plan is retained.")
            at_source = self._merge_location(info, old_id, old_name, ident)
            at_target = self._merge_location(info, new_id, new_name, ident)
            if not (at_source or at_target):
                raise OneDriveError(f"The saved item {src} is in neither of its planned locations. No redirect was attempted.")
            if at_target:
                if old_id not in listings:
                    listings[old_id] = self._merge_children_id(old_id)
                if any(str(e.get("name", "")).casefold() == old_name.casefold()
                       for e in listings[old_id]):
                    raise OneDriveError(f"The original location {src} is occupied. No file will be overwritten.")
            result.append((move, at_source, old_id, new_id))
        return result

    def _merge_legacy_can_redirect(self, plan, locations):
        """v10/v11 had no phase marker. Permit rollback only with positive
        evidence the previous operation did not pass the file-move stage.
        An all-moved (or empty) legacy plan is deliberately not guessed.
        """
        if not locations or not any(at_source for _, at_source, _, _ in locations):
            raise OneDriveError(
                "This older saved merge has no remaining planned item at its source. "
                "Its database updates may already have started. A safe redirect cannot be proven; "
                "leave both cells and the recovery plan intact.")
        source, target = plan["source"], plan["target"]
        # The old target card is a pre-move snapshot. Reject any change
        # rather than risk undoing another user's metadata edit.
        current = self._merge_card(plan["into"], self.load_cells_index(), target)
        snapshot = plan.get("card")
        # New schema columns defaulting to blank are not changes to the
        # previous card. A populated new field still blocks legacy rollback.
        def meaningful(fields):
            return {k: str(v) for k, v in fields.items() if v is not None and str(v).strip()}
        if not isinstance(snapshot, dict) or meaningful(current) != meaningful(snapshot):
            raise OneDriveError("The previous destination's cell card has changed. Cannot prove an uncommitted merge; the old plan is retained.")
        moved = [m for m, at_source, _, _ in locations if not at_source]
        def under_moved(path):
            p = str(path or "").casefold()
            return any(p == m["target"].casefold() or p.startswith(m["target"].casefold() + "/")
                       for m in moved)
        # The analysis index must not have rows transferred under moved
        # analysis folders. Other analyses of the old target are untouched.
        for row in self.load_items_index().to_dict("records"):
            if under_moved(row.get("onedrive_path")) and self._merge_key(row.get("cell", "")) != self._merge_key(plan["cell"]):
                raise OneDriveError("The old analysis index already points at moved files. Cannot safely redirect this older merge.")
        # Check the moved analysis record(s) themselves for an already
        # rewritten identity. Only standard analysis containers need scans.
        buckets, _ = self._merge_buckets()
        for m in moved:
            rel = m["target"][len(target)+1:].split("/")
            if not rel or rel[0].casefold() not in buckets or not m.get("folder"):
                continue
            if len(rel) == 1:
                folders = [(f"{m['target']}/{e['name']}", e.get("id"))
                           for e in self._merge_children(m["target"], m.get("id")) if "folder" in e]
            else:
                folders = [(m["target"], m.get("id"))]
            for folder, ident in folders:
                rec = self._merge_read_json(f"{folder}/item.json", ident)
                if rec is not None and self._merge_key(rec.get("cell", "")) != self._merge_key(plan["cell"]):
                    raise OneDriveError("The previous merge may already have rewritten an analysis record. No redirect was attempted.")
        # Legacy fit records can have moved independently of their curves.
        for m in moved:
            if m["source"] == source + "/record.json":
                rec = self._merge_read_json(m["target"])
                if rec is not None and self._merge_key(rec.get("cell_id", "")) != self._merge_key(plan["cell"]):
                    raise OneDriveError("The previous merge already rewrote a fitted record. No redirect was attempted.")
                base = m["target"].rsplit("/", 1)[0].casefold()
                for row in self.load_index().to_dict("records"):
                    if str(row.get("onedrive_path") or "").casefold() == base and self._merge_key(row.get("cell_id", "")) != self._merge_key(plan["cell"]):
                        raise OneDriveError("The previous fitted index already references the moved fit. No redirect was attempted.")

    def prepare_merge_redirect(self, cell, saved_into, requested_into, *, rename=False, progress=None):
        """Cancel only a verified pre-commit journal, reversing its exact IDs.
        This method does not merge into the requested destination. Callers
        explicitly start that separate merge only after successful recovery.
        """
        if AFM_ACCESS_CONTROL:
            from afm_permissions import require_admin
            require_admin()
        def say(message):
            if progress:
                progress(message)
        cell, saved_into, requested_into = (str(x or "").strip() for x in (cell, saved_into, requested_into))
        if not all((cell, saved_into, requested_into)) or len({self._merge_key(x) for x in (cell, saved_into, requested_into)}) != 3:
            raise OneDriveError("Choose three distinct IDs: source, saved destination and new destination.")
        with _ITEMS_WRITE_LOCK:
            MANAGER.invalidate()
            root = self.cells_folder()
            source, target, requested = (f"{root}/{safe_name(x)}" for x in (cell, saved_into, requested_into))
            source_info, target_info = self._merge_exists(source), self._merge_exists(target)
            if not source_info or not target_info or "file" in source_info or "file" in target_info:
                raise OneDriveError("Both the original source and saved destination must still be available.")
            source_id = source_info.get("id")
            if not source_id or not target_info.get("id"):
                raise OneDriveError("The original folder IDs could not be verified.")
            journal = f"{source}/{self.MERGE_PLAN}"
            plan = self._merge_read_json(journal, source_id)
            if not plan:
                raise OneDriveError("The old recovery plan is missing. Refresh the library and inspect both previous cells before starting another merge.")
            self._merge_validate_plan(plan, source, target)
            if (plan.get("cell") != cell or plan.get("into") != saved_into
                    or plan.get("source_id") != source_id or plan.get("target_id") != target_info.get("id")):
                raise OneDriveError("The saved journal or its original folder IDs changed. No redirect was attempted.")
            phase = plan.get("phase")
            if phase not in (None, "moving", "restoring"):
                raise OneDriveError("The saved merge has already entered the database-commit stage. It cannot be redirected safely by moving files alone. Keep the recovery plan and both original cells intact.")
            # Validate the desired operation before touching the old plan.
            new_info = self._merge_exists(requested)
            cards = self.load_cells_index()
            if new_info and "file" in new_info:
                raise OneDriveError("A file blocks the requested destination.")
            if rename and (new_info is not None or ("cell" in cards and self._merge_key(requested_into) in set(cards["cell"].astype(str).map(self._merge_key)))):
                raise OneDriveError(f"{requested_into} already exists; select Merge rather than Rename.")
            if not rename and not new_info:
                raise OneDriveError(f"{requested_into} is no longer available as a destination.")
            if new_info and self._merge_read_json(f"{requested}/{self.MERGE_PLAN}", new_info.get("id")) is not None:
                raise OneDriveError(f"{requested_into} has a pending merge of its own.")
            say("Verifying all items in the previous merge")
            locations = self._merge_retarget_locations(plan)
            if phase is None:
                self._merge_legacy_can_redirect(plan, locations)
            # Mark the verified pre-commit rollback BEFORE its first move.
            # If a response is lost, a retry checks the same permanent IDs.
            plan["phase"] = "restoring"
            self.upload(source, self.MERGE_PLAN, json.dumps(plan, indent=2, default=str))
            restored = 0
            for move, at_source, old_id, new_id in reversed(locations):
                if at_source:
                    continue
                say(f"Restoring {move['source'].rsplit('/', 1)[-1]} to {cell}")
                reverse = dict(move, source=move["target"], target=move["source"],
                               source_parent_id=new_id, target_parent_id=old_id)
                self._merge_apply_move(reverse)
                restored += 1
            # Revalidate every permanent ID at its original location; never
            # clear a journal on an ambiguous response or a name-only match.
            if any(not at_source for _, at_source, _, _ in self._merge_retarget_locations(plan)):
                raise OneDriveError("Not every item was restored. The original journal is retained; retry the safe switch.")
            say("Verifying and clearing the old recovery journal")
            latest = self._merge_read_json(journal, source_id)
            if latest != plan:
                raise OneDriveError("The recovery journal changed during restoration. It was not cleared.")
            entry = next((e for e in self._merge_children_id(source_id)
                          if e.get("name", "").casefold() == self.MERGE_PLAN.casefold()), None)
            if not entry or not entry.get("id") or "folder" in entry:
                raise OneDriveError("Cannot identify the old recovery journal. No data was deleted.")
            url = self._merge_id_url(entry["id"])
            headers = {"If-Match": entry["eTag"]} if entry.get("eTag") else None
            try:
                _request("DELETE", url, token=self.token(), headers=headers, tries=0)
            except OneDriveError as exc:
                if not _missing(exc):
                    raise
            if self._merge_read_json(journal, source_id) is not None:
                raise OneDriveError("The old journal is still present. Retry the safe switch; the files are restored.")
            MANAGER.invalidate()
            self.forget_folder(source)
            self.forget_folder(target)
            return {"restored": restored, "planned": len(locations), "source": cell,
                    "previous_destination": saved_into, "requested_destination": requested_into}

    def merge_cells(self, cell, into, progress=None, *, rename=False,
                    require_existing=False, source_edits=None):
        """Resumable merge or rename; never recycle before all indexes commit."""
        if AFM_ACCESS_CONTROL:
            from afm_permissions import require_admin
            require_admin()
        def say(text):
            if progress is not None:
                progress(text)
        cell, into = str(cell or "").strip(), str(into or "").strip()
        if not cell or not into:
            raise OneDriveError("Name both cells.")
        if self._merge_key(cell) == self._merge_key(into):
            raise OneDriveError("That is the same cell folder (OneDrive IDs are case-insensitive).")
        with _ITEMS_WRITE_LOCK:
            root = self.cells_folder()
            source, target = f"{root}/{safe_name(cell)}", f"{root}/{safe_name(into)}"
            step = "checking both cells"
            try:
                say(step)
                self.forget_folder(source)
                self.forget_folder(target)
                cards = self.load_cells_index()
                source_info = self._merge_exists(source)
                def stable_folder_id(info):
                    # Older servers may omit parentReference (and child IDs).
                    return info.get("id") if info and (info.get("parentReference") or {}).get("id") else None
                source_id = stable_folder_id(source_info)
                plan = self._merge_read_json(f"{source}/{self.MERGE_PLAN}", source_id) if source_info is not None else None
                if plan:
                    saved_into = str(plan.get("into") or "").strip()
                    if not saved_into or plan.get("source") != source or plan.get("target") != f"{root}/{safe_name(saved_into)}":
                        raise OneDriveError("The source recovery journal is invalid. Leave the files and journal in place.")
                    if plan["target"] != target:
                        raise PendingMergeConflict(cell, saved_into, into)
                target_info = self._merge_exists(target)
                target_id = stable_folder_id(target_info)
                for path, info in ((source, source_info), (target, target_info)):
                    if info and self._merge_read_json(f"{path}/{self.FILE_MOVE_PLAN}", stable_folder_id(info)) is not None:
                        raise OneDriveError("Finish the unfinished individual file move in both cells before merging or renaming.")
                if plan:
                    if target_info is None or (plan.get("target_id") and target_info.get("id") != plan["target_id"]):
                        raise OneDriveError("The destination folder changed since the merge started.")
                    if plan.get("source_id") and source_info.get("id") != plan["source_id"]:
                        raise OneDriveError("The source folder changed since the merge started.")
                    moves, archive = plan["moves"], plan.get("archive")
                    old, card = plan["old"], plan["card"]
                    if plan.get("phase") == "restoring":
                        # Explicitly choosing the original pair reverses the
                        # rollback decision; no database writes occurred.
                        plan["phase"] = "moving"
                        self.upload(source, self.MERGE_PLAN, json.dumps(plan, indent=2, default=str))
                    say("resuming the previous merge plan")
                else:
                    if source_info is None:
                        raise OneDriveError(f"{cell} has no folder in OneDrive to merge. If an earlier attempt already recycled it, restore that folder from the recycle bin before retrying; do not run a broad index rebuild first.")
                    if "file" in source_info or (target_info is not None and "file" in target_info):
                        raise OneDriveError("Both IDs must refer to folders.")
                    if rename and (target_info is not None or ("cell" in cards and
                            self._merge_key(into) in set(cards["cell"].astype(str).map(self._merge_key)))):
                        raise OneDriveError(f"{into} already exists. Use the explicit Merge action.")
                    if require_existing and target_info is None:
                        raise OneDriveError(f"{into} no longer has a folder. Refresh the library.")
                    if target_info is None:
                        self.cell_folder(into)
                        target_info = self._merge_exists(target)
                    if not target_info:
                        raise OneDriveError("Cannot verify the destination folder.")
                    target_id = stable_folder_id(target_info)
                    # Do not merge into a cell with a pending outbound merge.
                    if self._merge_read_json(f"{target}/{self.MERGE_PLAN}", target_id) is not None:
                        raise OneDriveError(f"{into} has an unfinished merge of its own.")
                    old = self._merge_card(cell, cards, source)
                    previous_source = dict(old)
                    old.update({k: v for k, v in dict(source_edits or {}).items()
                                if k in self.CELL_FIELDS and k not in ("cell", "updated_at")})
                    if source_edits and any(k in source_edits for k in ("cantilever", "k")):
                        self._associate_calibration(old, previous_source)
                    card = self._merge_card(into, cards, target)
                    step = "planning collision-free file moves"
                    say(step)
                    moves, archive = self._merge_plan(source, target, cell, source_id, target_id)
                    plan = {"source": source, "target": target, "cell": cell, "into": into,
                            "source_id": source_info.get("id"), "target_id": target_info.get("id"),
                            "moves": moves, "archive": archive, "old": old, "card": card, "phase": "moving"}
                    self.upload(source, self.MERGE_PLAN, json.dumps(plan, indent=2, default=str))
                self._merge_validate_plan(plan, source, target)
                step = "moving files and analysis folders"
                say(step)
                moved = 0
                for i, move in enumerate(moves, 1):
                    say(f"moving {i}/{len(moves)}: {move['source'].rsplit('/', 1)[-1]}")
                    try:
                        moved += int(self._merge_apply_move(move))
                    except Exception as exc:
                        raise OneDriveError(f"Move {i}/{len(moves)}: {move['source']} → {move['target']}: {exc}") from exc
                step = "checking remaining source files"
                say(step)
                if not self._merge_empty(source, folder_id=source_id):
                    raise OneDriveError("New or unplanned files remain in the source. No folder was recycled; inspect the source before retrying.")
                # Persist the commit boundary BEFORE any metadata/index
                # changes. A redirect may only undo pre-commit moves.
                step = "marking the database commit boundary"
                if plan.get("phase") != "committing":
                    plan["phase"] = "committing"
                    self.upload(source, self.MERGE_PLAN, json.dumps(plan, indent=2, default=str))
                step = "updating saved analysis records and links"
                say(step)
                records, n = self._merge_records(cell, into, source, target, moves, target_id)
                step = "updating the analysis index"
                say(step)
                items, relisted = self._merge_index(cell, into, source, target, moves, records)
                step = "updating the fitted-moduli index"
                say(step)
                fitted = self.load_index()
                if not fitted.empty and "cell_id" in fitted.columns:
                    hit = fitted["cell_id"].astype(str).map(self._merge_key) == self._merge_key(cell)
                    if hit.any():
                        fitted.loc[hit, "cell_id"] = into
                        if "onedrive_path" in fitted:
                            fitted["onedrive_path"] = fitted["onedrive_path"].astype(object)
                            fitted.loc[hit, "onedrive_path"] = archive or target
                        self.upload(self.ensure_folder(self.root_folder), self.INDEX_NAME, fitted.to_csv(index=False))
                # Keep legacy fitted record readable as a bundle.
                fit_base = archive or target
                legacy = self._merge_read_json(f"{fit_base}/record.json")
                if legacy and (archive or self._merge_key(legacy.get("cell_id", "")) == self._merge_key(cell)):
                    legacy = dict(legacy, cell_id=into, onedrive_path=fit_base)
                    for name in ("video_path", "thumbnail_path"):
                        if legacy.get(name):
                            legacy[name] = self._merge_mapped_path(legacy[name], moves)
                    self.upload(fit_base, "record.json", json.dumps(legacy, indent=2, default=str))
                step = "saving the combined card"
                say(step)
                card = dict(self._merge_card(into, self.load_cells_index(), target), cell=into)
                provenance = {}
                old_probe, keep_probe = str(old.get("cantilever") or "").strip(), str(card.get("cantilever") or "").strip()
                old_k, keep_k = str(old.get("k") or "").strip(), str(card.get("k") or "").strip()
                # The ID and its calibration are one logical unit. Fill only
                # a matching or entirely empty pair, never mix calibrations.
                if not keep_probe and not keep_k:
                    card.update(cantilever=old_probe, k=old_k)
                elif keep_probe and self._cantilever_key(keep_probe) == self._cantilever_key(old_probe) and not keep_k:
                    card["k"] = old_k
                elif (old_probe and self._cantilever_key(old_probe) != self._cantilever_key(keep_probe)) or (old_k and old_k != keep_k):
                    provenance.update({k: v for k, v in (("cantilever", old_probe), ("k", old_k)) if v})
                identity_fields = ("cell_type", "cell_source", "species", "mouse_donor_id", "strain",
                                   "genetic_status", "genotype", "passage", "culture_batch", "dish_well")
                source_conflict = any(str(old.get(f) or "").strip() and str(card.get(f) or "").strip()
                                      and str(old[f]).strip().casefold() != str(card[f]).strip().casefold()
                                      for f in identity_fields)
                if source_conflict and old.get("cell_type") and old.get("cell_type") != card.get("cell_type"):
                    provenance["cell_type"] = old["cell_type"]
                for field in self.CELL_FIELDS:
                    if field in ("cell", "updated_at", "notes", "cantilever", "k"):
                        continue
                    if field in self.BIOLOGY_FIELDS:
                        v, was = str(old.get(field) or "").strip(), str(card.get(field) or "").strip()
                        if v and (source_conflict or (was and was.casefold() != v.casefold())):
                            if v != was:
                                provenance[field] = v
                            continue
                    if card.get(field) is None or not str(card.get(field, "")).strip():
                        val = old.get(field, "")
                        if field in ("cover", "video") and val:
                            for move in moves:
                                if move["source"].rsplit("/",1)[-1] == val:
                                    val = move["target"].rsplit("/",1)[-1]
                                    break
                        card[field] = val
                notes = [str(c.get("notes") or "").strip() for c in (card, old)]
                if notes[1] and notes[1] not in notes[0]:
                    card["notes"] = "\n".join(n for n in notes if n)
                if provenance:
                    note = f"Source metadata retained from {cell}: " + "; ".join(f"{f}: {v}" for f, v in provenance.items())
                    if note not in str(card.get("notes") or ""):
                        card["notes"] = "\n".join(x for x in (card.get("notes", ""), note) if x)
                if archive:
                    note = f"An additional fitted record is preserved in {archive.rsplit('/', 1)[-1]}."
                    if note not in str(card.get("notes", "")):
                        card["notes"] = "\n".join(x for x in (card.get("notes",""), note) if x)
                card = self.save_cell_info(card, associate_calibration=False)
                self.drop_cell_row(cell)
                cards = self.load_cells_index()
                # Only after all writes, recheck that the emptied source
                # contains nothing but its own card, plan and empty folders.
                step = "verifying and recycling the empty source"
                say(step)
                if not self._merge_empty(source, folder_id=source_id):
                    raise OneDriveError("Files appeared in the source during the merge. It was not recycled.")
                current = self._merge_exists(source)
                if not current or current.get("id") != source_info.get("id"):
                    raise OneDriveError("The source folder cannot be verified before recycling. No delete was issued.")
                delete_url = self._merge_id_url(source_id) if source_id else self._by_path(source)
                headers = {"If-Match": current["eTag"]} if current.get("eTag") else None
                try:
                    if source_id:
                        _request("DELETE", delete_url, token=self.token(), headers=headers, tries=0)
                    else:
                        _request("DELETE", delete_url, token=self.token(), headers=headers)
                except OneDriveError as exc:
                    if not _missing(exc):
                        raise
                    # 410 can be a stale reference. Verify that the folder is
                    # actually gone, rather than report success on an error.
                    if source_id:
                        try:
                            _request("GET", delete_url, token=self.token())
                        except OneDriveError as check:
                            if not _missing(check):
                                raise
                        else:
                            raise OneDriveError("OneDrive did not recycle the empty source; retry the same merge.") from exc
                    if self._merge_exists(source) is not None:
                        raise OneDriveError("OneDrive still lists the empty source; retry the same merge.") from exc
                self.forget_folder(source)
                self.forget_folder(target)
                MANAGER.invalidate()
                return {"moved": moved, "planned": len(moves), "items": n,
                        "renamed": [m["target"].rsplit("/",1)[-1] for m in moves
                                    if m["source"].rsplit("/",1)[-1] != m["target"].rsplit("/",1)[-1]],
                        "relisted": relisted, "folder": safe_name(cell), "card": card,
                        "items_frame": items, "cards_frame": cards, "fitted_frame": fitted,
                        "fit_archive": archive}
            except PendingMergeConflict:
                self.forget_folder(source)
                self.forget_folder(target)
                MANAGER.invalidate()
                raise
            except Exception as exc:
                self.forget_folder(source)
                self.forget_folder(target)
                MANAGER.invalidate()
                raise OneDriveError(f"Merge paused while {step}: {exc}. Retry the same source and destination after resolving the error; completed moves are retained.") from exc

    def load_item(self, cell, kind, item_id):
        """Read the canonical folder, then the legacy kind folder if absent."""
        folder = self._item_folder(cell, kind, item_id)
        record = self._merge_json(f"{folder}/item.json")
        if record is not None:
            return record
        legacy = f"{self.cells_folder()}/{safe_name(cell)}/{safe_name(kind)}/{safe_name(item_id)}"
        return self._merge_json(f"{legacy}/item.json") if legacy != folder else None

    def item_file(self, cell, kind, item_id, rel):
        parts = [safe_name(p) for p in str(rel).strip("/").split("/") if p]
        folder = self._item_folder(cell, kind, item_id)
        try:
            return self._download(folder + "/" + "/".join(parts))
        except OneDriveError as exc:
            legacy = f"{self.cells_folder()}/{safe_name(cell)}/{safe_name(kind)}/{safe_name(item_id)}"
            if not _missing(exc) or legacy == folder:
                raise
            return self._download(legacy + "/" + "/".join(parts))

    def load_items_index(self):
        """Every analysis saved in a cell, one line each, newest first;
        empty if there is none."""
        import pandas as pd

        try:
            text = self._download(
                self.items_index_path(make=False)).decode("utf-8")
            frame = pd.read_csv(io.StringIO(text), dtype={"cell": str, "item_id": str, "kind": str})
        except OneDriveError as exc:
            if not _missing(exc):
                raise OneDriveError(f"{exc} (reading the list of saved "
                                    "analyses)") from exc
            return pd.DataFrame(columns=self.ITEMS_FIRST + self.ITEMS_LAST)
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=self.ITEMS_FIRST + self.ITEMS_LAST)
        if "saved_at" in frame.columns:
            frame = frame.sort_values("saved_at", ascending=False)
        return frame.reset_index(drop=True)

    def _put_items_index(self, frame):
        import pandas as pd

        first = [c for c in self.ITEMS_FIRST if c in frame.columns]
        last = [c for c in self.ITEMS_LAST if c in frame.columns]
        middle = [c for c in frame.columns if c not in first + last]
        frame = pd.DataFrame(frame)[first + middle + last]
        self.upload(self.ensure_folder(self.root_folder),
                    "cell_items_index.csv", frame.to_csv(index=False))
        return frame

    def append_to_items_index(self, record):
        """Add or replace one analysis's line."""
        import pandas as pd

        with _ITEMS_WRITE_LOCK:
            frame = self.load_items_index()
            row = self.item_row(record)
            if not frame.empty and {"item_id", "cell", "kind"} <= set(frame):
                same = ((frame["item_id"].astype(str) == str(row["item_id"]))
                        & (frame["cell"].astype(str) == str(row["cell"]))
                        & (frame["kind"].astype(str) == str(row["kind"])))
                frame = frame[~same]
            frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
            return self._put_items_index(frame)

    def _children(self, path):
        url = f"{self._by_path(path)}:/children"
        out = []
        while url:
            try:
                listing = _request("GET", url, token=self.token())
            except OneDriveError as exc:
                if _missing(exc) and not out:
                    return []
                raise
            out.extend(listing.get("value", []))
            url = listing.get("@odata.nextLink")
        return out

    def rebuild_items_index(self, skip=()):
        """
        Walk every cell's folders and write the index again from each
        item.json. This reads everything, so it is for Repair, not for
        an ordinary change.

        ``skip`` names folders to leave out whatever the listing says.
        A delete in OneDrive is not instant, so a folder recycled a
        moment ago can still be listed with its card still readable,
        and the walk would write that cell back into the list.
        """
        import pandas as pd

        rows, cards = [], []
        skip = {str(s).strip("/") for s in skip}
        cells = self.cells_folder()
        for cell in self._children(cells):
            if "folder" not in cell or str(cell.get("name")) in skip:
                continue
            here = f"{cells}/{cell['name']}"
            inside = {c["name"] for c in self._children(here)}
            if "cell.json" in inside:
                try:
                    cards.append(json.loads(self._download(
                        f"{here}/cell.json").decode("utf-8")))
                except Exception as exc:
                    raise OneDriveError(f"Repair stopped: could not read card in {here}: {exc}") from exc
            for kind, where in self.ITEM_FOLDERS.items():
                if where not in inside:
                    continue
                base = f"{here}/{where}"
                for item in self._children(base):
                    if "folder" not in item:
                        continue
                    try:
                        record = json.loads(self._download(
                            f"{base}/{item['name']}/item.json").decode("utf-8"))
                    except OneDriveError as exc:
                        if _missing(exc):
                            continue
                        raise
                    rows.append(self.item_row(record))
        if cards:
            # the cards' list too, from each cell.json
            frame = pd.DataFrame(cards)
            for column in self.CELL_FIELDS:
                if column not in frame:
                    frame[column] = ""
            self.upload(self.ensure_folder(self.root_folder), self.CELLS_INDEX,
                        frame[self.CELL_FIELDS].to_csv(index=False))
        return self._put_items_index(pd.DataFrame(rows))

    def cell_folders(self):
        """Every cell's folder in OneDrive (its name), the lists apart."""
        root = "/".join(p for p in (self.root_folder.strip("/"), "cells") if p)
        names, url = [], f"{self._by_path(root)}:/children?$top=200"
        while url:
            try:
                page = _request("GET", url, token=self.token())
            except OneDriveError as exc:
                if _missing(exc):
                    break
                raise
            names += [c["name"] for c in page.get("value", []) if "folder" in c]
            url = page.get("@odata.nextLink")
        return names

    # ------------------------------------------------- a cell's card
    #
    # What a cell is, apart from what was done with it: its ID (its
    # video's name, a date and a number), the date, the cantilever and its
    # spring constant, the cell type, the sample, a condition, notes, the
    # picture shown for it and its video. cell.json in its folder, and a
    # line in cells_index.csv so every cell is listed in one read.

    CANTILEVERS_FILE = "cantilevers.json"
    CANTILEVER_FIELDS = ("id", "k", "model", "diameter_um", "calibrated_on",
                         "calibration_method", "notes", "created_at", "updated_at")
    BIOLOGY_FIELDS = ("cell_source", "species", "mouse_donor_id", "strain",
                      "genetic_status", "genotype", "sex", "age", "passage",
                      "culture_batch", "dish_well")

    @staticmethod
    def _positive_number(value, label):
        import math
        try:
            number = float(str(value).strip())
            if not math.isfinite(number) or number <= 0:
                raise ValueError()
        except (TypeError, ValueError):
            raise OneDriveError(f"{label} must be a positive, finite number.")
        return number

    @staticmethod
    def _cantilever_key(value):
        return str(value or "").strip().casefold()

    def load_cantilevers(self):
        """One shared calibration registry. No cell/index migration on read."""
        root = self.root_folder.strip("/")
        path = f"{root}/{self.CANTILEVERS_FILE}"
        try:
            raw = self._download(path)
            data = json.loads(raw.decode("utf-8"))
        except OneDriveError as exc:
            if not _missing(exc):
                raise
            # Do not replace a temporarily unavailable registry with {}.
            # Confirm absence by listing the actual parent or reading by ID.
            parent = self._merge_exists(root)
            if parent is None:
                return {}
            data = self._merge_read_json(path, parent.get("id") if (parent.get("parentReference") or {}).get("id") else None)
            if data is None:
                return {}
        except (UnicodeError, ValueError) as exc:
            raise OneDriveError("Invalid cantilever registry; it was not replaced.") from exc
        if not isinstance(data, dict):
            raise OneDriveError("Invalid cantilever registry; it was not replaced.")
        seen = set()
        for ident, rec in data.items():
            if not isinstance(rec, dict) or not self._cantilever_key(ident) or rec.get("id") != ident:
                raise OneDriveError("Invalid cantilever registry record.")
            key = self._cantilever_key(ident)
            if key in seen:
                raise OneDriveError("Duplicate cantilever IDs in the calibration registry.")
            seen.add(key)
            self._positive_number(rec.get("k"), f"Spring constant for {ident}")
        return data

    def save_cantilever(self, record, *, create=True):
        """Administrator-only; calibration ID and its k are immutable.
        A recalibration gets a new ID, leaving historical assignments intact.
        Descriptive fields can be corrected without touching a cell.
        """
        if AFM_ACCESS_CONTROL:
            from afm_permissions import require_admin
            require_admin()
        ident = str(record.get("id") or "").strip()
        if not ident or len(ident) > 160:
            raise OneDriveError("Enter a unique cantilever/calibration ID (up to 160 characters).")
        with _ITEMS_WRITE_LOCK:
            records = self.load_cantilevers()
            found = next((i for i in records if self._cantilever_key(i) == self._cantilever_key(ident)), None)
            if create and found is not None:
                raise OneDriveError(f"{found} already exists. Select that entry or give a recalibration a new ID.")
            if not create and found is None:
                raise OneDriveError("That cantilever no longer exists; refresh the registry.")
            if found is not None:
                ident = found
            prior = records.get(ident, {})
            value = dict(prior, **record)
            value["id"] = ident
            k = self._positive_number(value.get("k"), "Spring constant (N/m)")
            if prior and k != self._positive_number(prior.get("k"), "Existing spring constant"):
                raise OneDriveError("A saved calibration's spring constant cannot be overwritten. Create a new calibration ID.")
            diameter = str(value.get("diameter_um") or "").strip()
            if diameter:
                self._positive_number(diameter, "Probe diameter (µm)")
            if value.get("calibrated_on"):
                import datetime as dt
                try:
                    value["calibrated_on"] = dt.date.fromisoformat(str(value["calibrated_on"])).isoformat()
                except ValueError as exc:
                    raise OneDriveError("Calibration date must use YYYY-MM-DD.") from exc
            stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
            value["created_at"] = prior.get("created_at") or stamp
            value["updated_at"] = stamp
            saved = {f: str(value.get(f) or "").strip() for f in self.CANTILEVER_FIELDS}
            # Keep the original representation of k on descriptive edits.
            saved["k"] = str(prior.get("k") or value["k"]).strip()
            records[ident] = saved
            self.upload(self.ensure_folder(self.root_folder), self.CANTILEVERS_FILE,
                        json.dumps(records, indent=2, ensure_ascii=False))
            return saved

    def _associate_calibration(self, card, previous, *, registry_cache=None):
        """Resolve explicit ID/k edits, not historical or analysis metadata.
        The stored k is a snapshot: registry creation never backfills cells.
        """
        new_id = str(card.get("cantilever") or "").strip()
        old_id = str(previous.get("cantilever") or "").strip()
        new_k = str(card.get("k") or "").strip()
        old_k = str(previous.get("k") or "").strip()
        changed_id = self._cantilever_key(new_id) != self._cantilever_key(old_id)
        changed_k = new_k != old_k
        if not (changed_id or changed_k):
            return card
        # Researcher saves must not be prevented by an unrelated registry.
        if AFM_ACCESS_CONTROL:
            from afm_permissions import is_admin
            if not is_admin():
                return card
        if new_id:
            cache = registry_cache if registry_cache is not None else {}
            if "records" not in cache:
                cache["records"] = self.load_cantilevers()
                cache["by_key"] = {self._cantilever_key(i): r for i, r in cache["records"].items()}
            record = cache["by_key"].get(self._cantilever_key(new_id))
            if record:
                registered_k = str(record["k"])
                if not changed_id and changed_k and new_k:
                    if self._positive_number(new_k, "Spring constant (N/m)") != self._positive_number(registered_k, "Registered spring constant"):
                        raise OneDriveError(f"{record['id']} is calibrated at {registered_k} N/m. Select a new calibration ID for a different k.")
                # A newly assigned ID supplies k even when the editor
                # submitted the old row's value. Old analyses stay untouched.
                card["cantilever"], card["k"] = record["id"], registered_k
                return card
        # An unregistered ID can be preserved for legacy cards. Never
        # attach an unrelated previous cantilever's k to a new unknown ID.
        if changed_id and old_id and not changed_k:
            card["k"] = ""
        elif changed_k and new_k:
            self._positive_number(new_k, "Spring constant (N/m)")
        return card

    CELLS_INDEX = "cells_index.csv"
    CELL_FIELDS = ["cell", "name", "date", "cantilever", "k", "cell_type",
                   "sample", "condition", "loading_type", *BIOLOGY_FIELDS,
                   "tags", "notes", "cover", "video", "updated_at", "afm_pre_median_nn", "afm_loading_1_nn",
                   "afm_post_median_nn", "afm_loading_2_nn", "afm_height_um"]

    def cells_index_path(self, make=True):
        root = (self.ensure_folder(self.root_folder) if make
                else str(self.root_folder or "").strip("/"))
        return f"{root}/{self.CELLS_INDEX}"

    def browse(self, method, *args, refresh=False):
        """Read-only navigation API; no cache is used for mutation code."""
        if method not in {"load_items_index", "load_cells_index", "load_index",
                          "cell_folders", "cell_pictures", "cell_files",
                          "cell_url", "load_experiments", "load_cantilevers", "item_file"}:
            raise ValueError("Not a navigation read")
        if refresh:
            MANAGER.invalidate()
        with browsing():
            return getattr(self, method)(*args)

    def load_indexes(self):
        """
        Both indexes at once: the cells and what is saved in them.
        -> (cells, items).

        They are two separate downloads with nothing to do with each
        other, so waiting for the first before asking for the second
        wastes one round trip's worth of waiting on every cold start.
        The access token is fetched first, deliberately: two threads
        arriving at an expired token would otherwise both go and
        refresh it.
        """
        import concurrent.futures as futures

        self.token()
        with futures.ThreadPoolExecutor(max_workers=2) as pool:
            cells = pool.submit(self.load_cells_index)
            items = pool.submit(self.load_items_index)
            return cells.result(), items.result()

    def load_cells_index(self):
        """Every cell's card, one line each (text); empty if none yet."""
        import pandas as pd

        try:
            text = self._download(
                self.cells_index_path(make=False)).decode("utf-8")
            frame = pd.read_csv(io.StringIO(text), dtype=str,
                                keep_default_na=False)
        except OneDriveError as exc:
            if not _missing(exc):
                raise OneDriveError(f"{exc} (reading the list of cells)"
                                    ) from exc
            return pd.DataFrame(columns=self.CELL_FIELDS)
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=self.CELL_FIELDS)
        for column in self.CELL_FIELDS:
            if column not in frame.columns:
                frame[column] = ""
        return frame

    def load_experiments(self):
        path = f"{self.root_folder.strip('/')}/experiments.json"
        try:
            records = json.loads(self._download(path).decode("utf-8"))
        except OneDriveError as exc:
            if _missing(exc):
                return {}
            raise
        if not isinstance(records, dict):
            raise OneDriveError("Invalid experiment notebook index")
        return records

    def save_experiment(self, record):
        with _ITEMS_WRITE_LOCK:
            records = self.load_experiments()
            previous = records.get(record["id"], {})
            value = dict(previous, **record)
            assigned = self._associate_calibration(
                {"cantilever": value.get("probe", ""), "k": value.get("k", "")},
                {"cantilever": previous.get("probe", ""), "k": previous.get("k", "")})
            value.update(probe=assigned["cantilever"], k=assigned["k"])
            records[record["id"]] = value
            self.upload(self.ensure_folder(self.root_folder), "experiments.json",
                        json.dumps(records, indent=2, ensure_ascii=False))

    def load_cell_info(self, cell):
        """A cell's card (cell.json), or None."""
        try:
            return json.loads(self._download(
                f"{self.cells_folder()}/{safe_name(cell)}/cell.json")
                .decode("utf-8"))
        except OneDriveError as exc:
            if _missing(exc):
                return None
            raise

    def _kept_card(self, info, frame=None, *, associate_calibration=True, registry_cache=None):
        """
        A card to write, with every field the caller did not mention
        kept as it already was. -> the card.

        A card is written field by field from CELL_FIELDS, so a field
        missing from ``info`` used to be written back as "": the call
        replaced the card rather than changing part of it. Only the
        afm_ ones were carried over, and save_many_cells carried over
        nothing at all. Anything the caller did not know about was
        erased — saving a cell's card from a screen with no Tags box
        emptied its tags, and a field added here later would be wiped
        by every older caller.

        A field is changed only when the caller names it. Naming it
        with "" still clears it, which is what a box left empty on a
        screen that shows it means.
        """
        import pandas as pd

        cell = str(info.get("cell") or "").strip()
        if frame is None:
            frame = self.load_cells_index()
        was = {}
        if frame is not None and not frame.empty and "cell" in frame:
            old = frame[frame["cell"].astype(str) == cell]
            if not old.empty:
                row = old.iloc[-1]
                for field in self.CELL_FIELDS:
                    value = row.get(field)
                    if value is not None and pd.notna(value):
                        was[field] = str(value)
        if not was and cell:
            actual = self.load_cell_info(cell)
            if actual:
                was = {field: str(actual[field]) for field in self.CELL_FIELDS
                       if field in actual and actual[field] is not None}
        card = {}
        for key in self.CELL_FIELDS:
            if key in info:
                card[key] = "" if info.get(key) is None else str(info[key])
            else:
                card[key] = was.get(key, "")
        card["cell"] = cell
        if associate_calibration:
            self._associate_calibration(card, was, registry_cache=registry_cache)
        return card

    def save_many_cells(self, cards):
        with _ITEMS_WRITE_LOCK:
            return self._save_many_cells_locked(cards)

    def _save_many_cells_locked(self, cards):
        """
        Write several cells' cards at once, rewriting the index once
        rather than once each. -> how many were written.

        ``save_cell_info`` uploads cell.json and then rewrites the whole
        index; doing that for twenty edited cells is twenty index
        rewrites of the same file, each one slower than the last as the
        list grows. This writes every card, then the index once.
        """
        import pandas as pd

        cards = [dict(c) for c in cards
                 if str(c.get("cell") or "").strip()]
        if not cards:
            return 0
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
        # read once for the lot: every card is merged against the index
        # as it stands before any of them is written
        frame = self.load_cells_index()
        registry_cache = {}
        done = [self._kept_card(info, frame, registry_cache=registry_cache) for info in cards]
        for card in done:
            card["updated_at"] = stamp
            self.upload(self.cell_folder(card["cell"]), "cell.json",
                        json.dumps(card, indent=2))
        names = {c["cell"] for c in done}
        if not frame.empty:
            frame = frame[~frame["cell"].astype(str).isin(names)]
        frame = pd.concat([frame, pd.DataFrame(done)], ignore_index=True)
        for column in self.CELL_FIELDS:
            if column not in frame:
                frame[column] = ""
        # keep any column the index already had, as save_cell_info does
        frame = frame[self.CELL_FIELDS + [c for c in frame.columns
                                          if c not in self.CELL_FIELDS]]
        self.upload(self.ensure_folder(self.root_folder), self.CELLS_INDEX,
                    frame.to_csv(index=False))
        return len(done)

    def save_cell_info(self, info, *, associate_calibration=True):
        with _ITEMS_WRITE_LOCK:
            return self._save_cell_info_locked(info, associate_calibration=associate_calibration)

    def _save_cell_info_locked(self, info, *, associate_calibration=True):
        """
        Write a cell's card: cell.json in its folder (made if new), then its
        line in cells_index.csv (replacing the old one). -> the card.
        """
        import pandas as pd

        cell = str(info.get("cell") or "").strip()
        if not cell:
            raise OneDriveError("The cell needs an ID.")
        frame = self.load_cells_index()
        card = self._kept_card(info, frame, associate_calibration=associate_calibration)
        card["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.upload(self.cell_folder(cell), "cell.json",
                    json.dumps(card, indent=2))
        if not frame.empty:
            frame = frame[frame["cell"].astype(str) != cell]
        frame = pd.concat([frame, pd.DataFrame([card])], ignore_index=True)
        frame = frame[self.CELL_FIELDS + [c for c in frame.columns
                                          if c not in self.CELL_FIELDS]]
        self.upload(self.ensure_folder(self.root_folder), self.CELLS_INDEX,
                    frame.to_csv(index=False))
        return card

    def cell_pictures(self, cells):
        """
        Each cell's pictures and videos ({cell: [{name, kind, thumb, large,
        url, size, folder}]}): the image and video files in its folder, its
        Files and its Pictures folders, with the thumbnails OneDrive makes
        for them (a video's is a frame of it), which a browser shows
        straight from OneDrive for a while. Read twenty folders at a time
        (Microsoft Graph's $batch), so a hundred cells take a few requests.
        """
        asks = []
        # the cells' folder by its path alone: no request to make sure it
        # is there (a cell without a folder just has no pictures)
        root = "/".join(part for part in (
            str(self.root_folder or "").strip("/"), "cells") if part)
        for cell in cells:
            base = f"{root}/{safe_name(cell)}"
            for folder in ("", "Files", "Pictures"):
                path = urllib.parse.quote(f"{base}/{folder}".strip("/"))
                asks.append((cell, folder,
                             f"{self._drive()}/root:/{path}:/children"
                             "?$expand=thumbnails&$top=200"))
        out = {cell: [] for cell in cells}
        for start in range(0, len(asks), 20):
            chunk = asks[start:start + 20]
            body = {"requests": [{"id": str(n), "method": "GET", "url": url}
                                 for n, (_, _, url) in enumerate(chunk)]}
            answer = _request(
                "POST", f"{GRAPH}/$batch", token=self.token(),
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"})
            for reply in answer.get("responses", []):
                try:
                    cell, folder, _ = chunk[int(reply.get("id"))]
                except (TypeError, ValueError, IndexError):
                    continue
                if int(reply.get("status") or 0) != 200:
                    continue
                for item in (reply.get("body") or {}).get("value", []):
                    kind = picture_kind(item.get("name"))
                    if "file" not in item or kind is None:
                        continue
                    thumbs = (item.get("thumbnails") or [{}])[0] or {}
                    out[cell].append({
                        "name": item.get("name", ""), "kind": kind,
                        "id": item.get("id", ""),
                        "thumb": (thumbs.get("medium") or thumbs.get("small")
                                  or {}).get("url", ""),
                        "large": (thumbs.get("large") or thumbs.get("medium")
                                  or {}).get("url", ""),
                        "url": item.get("webUrl", ""),
                        "size": item.get("size", 0), "folder": folder})
        return out

    def add_cell_pictures(self, cell, files):
        """Pictures the app makes (an AFM image, say: name → PNG) into the
        cell's Pictures folder."""
        folder = self.ensure_folder("Pictures", self.cell_folder(cell))
        for name, content in files.items():
            self.upload(folder, safe_name(name), content)
        return folder

    def cell_names(self, items=None, cards=None):
        """Every cell with anything saved or a card: from the analyses'
        index, the cards' and the fitted cells' one, sorted."""
        names = set()
        try:
            cards = self.load_cells_index() if cards is None else cards
            names |= {str(c) for c in cards.get("cell", []) if str(c).strip()}
        except Exception:
            pass
        frame = self.load_items_index() if items is None else items
        if "cell" in frame.columns:
            names |= {str(c) for c in frame["cell"].dropna() if str(c).strip()}
        # every cell's folder too: a cell is there even when a list missed it
        names |= {str(c) for c in self.cell_folders() if str(c).strip()}
        try:
            fitted = self.load_index()
            if "cell_id" in fitted.columns:
                names |= {str(c) for c in fitted["cell_id"].dropna()
                          if str(c).strip()}
        except Exception:
            pass
        return sorted(names, key=str.lower)

    def add_cell_files(self, cell, files):
        """Raw files (name → content) into the cell's Files folder."""
        folder = self.ensure_folder("Files", self.cell_folder(cell))
        for name, content in files.items():
            self.upload(folder, safe_name(name), content)
        return folder

    def cell_file(self, cell, name, folder="Files"):
        """One of a cell's files, its bytes: in its Files folder (or
        Pictures, or the cell's own folder with folder="")."""
        root = "/".join(p for p in (self.root_folder.strip("/"), "cells") if p)
        path = "/".join(p for p in (root, safe_name(cell), folder, name) if p)
        return self._download(path)

    def cell_files(self, cell):
        """The raw files in a cell's Files folder: [{name, size, url}]."""
        out = []
        for item in self._children(f"{self.root_folder.strip(chr(47))}/cells/{safe_name(cell)}"
                                   "/Files"):
            if "file" in item:
                out.append({"name": item.get("name", ""),
                            "id": item.get("id", ""),
                            "size": item.get("size", 0),
                            "url": item.get("webUrl", "")})
        return out

    def cell_url(self, cell):
        return self.web_url(f"{self.root_folder.strip(chr(47))}/cells/{safe_name(cell)}")

    # ------------------------------------------------------------ backups

    def walk(self, path, rel=""):
        """Every file under a folder, depth first: (its path inside the
        folder, its size, its full path)."""
        for item in self._children(path):
            name = item.get("name", "")
            full, inner = f"{path}/{name}", f"{rel}/{name}".strip("/")
            if "folder" in item:
                yield from self.walk(full, inner)
            else:
                yield inner, int(item.get("size") or 0), full

    def archive(self, path, max_file=200e6, max_total=800e6, progress=None):
        """
        (ZIP bytes, files left out): everything under a folder, as it is
        laid out there. A file bigger than ``max_file``, or one that would
        take the ZIP past ``max_total``, stays out (it is still in
        OneDrive) and is named in LEFT_OUT.txt inside the ZIP.
        """
        import zipfile

        buffer, left, total = io.BytesIO(), [], 0
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for rel, size, full in self.walk(path):
                if size > max_file or total + size > max_total:
                    left.append(f"{rel} ({size / 1e6:.1f} MB)")
                    continue
                archive.writestr(rel, self._download(full))
                total += size
                if progress is not None:
                    progress(rel)
            if left:
                archive.writestr(
                    "LEFT_OUT.txt",
                    "Too big for this backup ZIP; still in OneDrive:\n"
                    + "\n".join(left) + "\n")
        return buffer.getvalue(), left

    def cell_archive(self, cell, **limits):
        """One cell's folder (every analysis, its files) as a ZIP."""
        return self.archive(f"{self.cells_folder()}/{safe_name(cell)}",
                            **limits)

    def everything_archive(self, **limits):
        """The whole database (every cell, the older saves, the indexes) as
        a ZIP."""
        return self.archive(self.ensure_folder(self.root_folder), **limits)

    # --------------------------------------------------- beat analyses

    BEAT_INDEX_FIRST = ["beat_id", "name", "saved_at", "notes", "source",
                        "file"]
    BEAT_INDEX_LAST = ["onedrive_path", "folder_url"]

    def beats_folder(self):
        return self.ensure_folder("beats", self.ensure_folder(self.root_folder))

    def beat_index_path(self):
        return f"{self.ensure_folder(self.root_folder)}/beats_index.csv"

    def beat_row(self, record):
        """Its line in the index: who it is, then every result (a column
        each, its unit in its name), then where it is."""
        row = {key: record.get(key, "") for key in self.BEAT_INDEX_FIRST}
        for key, value in (record.get("results") or {}).items():
            row[str(key)] = value
        row.update({key: record.get(key, "") for key in self.BEAT_INDEX_LAST})
        return row

    def save_beats(self, record, files):
        """
        Write one beat analysis: ``files`` maps a path inside its folder to
        its content (the signal, its results, beats, peaks, report, plot).
        The files go up first, analysis.json after them, the index last.
        """
        if not str(record.get("beat_id", "")).strip():
            raise OneDriveError("The analysis needs a name before it is saved.")
        beat_id = safe_name(record["beat_id"])
        folder = self.ensure_folder(beat_id, self.beats_folder())
        self._write_files(folder, files)
        record = dict(record, beat_id=beat_id, onedrive_path=folder)
        record["folder_url"] = self.web_url(folder)
        self.upload(folder, "analysis.json",
                    json.dumps(record, indent=2, default=str))
        self.append_to_beat_index(record)
        return record

    def load_beats(self, beat_id):
        """A beat analysis's record (analysis.json), or None."""
        folder = f"{self.beats_folder()}/{safe_name(beat_id)}"
        try:
            return json.loads(
                self._download(f"{folder}/analysis.json").decode("utf-8"))
        except OneDriveError:
            return None

    def beat_file(self, beat_id, rel):
        parts = [safe_name(p) for p in str(rel).strip("/").split("/") if p]
        return self._download(
            f"{self.beats_folder()}/{safe_name(beat_id)}/" + "/".join(parts))

    def load_beat_index(self):
        """Every saved beat analysis, one line each with its results, newest
        first; empty if there is none."""
        import pandas as pd

        try:
            text = self._download(self.beat_index_path()).decode("utf-8")
            frame = pd.read_csv(io.StringIO(text))
        except Exception:
            return pd.DataFrame(columns=self.BEAT_INDEX_FIRST
                                + self.BEAT_INDEX_LAST)
        if "saved_at" in frame.columns:
            frame = frame.sort_values("saved_at", ascending=False)
        return frame.reset_index(drop=True)

    def _put_beat_index(self, frame):
        import pandas as pd

        first = [c for c in self.BEAT_INDEX_FIRST if c in frame.columns]
        last = [c for c in self.BEAT_INDEX_LAST if c in frame.columns]
        middle = [c for c in frame.columns if c not in first + last]
        frame = pd.DataFrame(frame)[first + middle + last]
        self.upload(self.ensure_folder(self.root_folder), "beats_index.csv",
                    frame.to_csv(index=False))
        return frame

    def append_to_beat_index(self, record):
        """Add or replace one analysis's line."""
        import pandas as pd

        frame = self.load_beat_index()
        row = self.beat_row(record)
        if not frame.empty and "beat_id" in frame.columns:
            frame = frame[frame["beat_id"].astype(str) != str(row["beat_id"])]
        frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
        return self._put_beat_index(frame)

    def rebuild_beat_index(self):
        """Walk the beats folder and write the index again from each
        analysis.json."""
        import pandas as pd

        listing = _request("GET", f"{self._by_path(self.beats_folder())}:/children",
                           token=self.token())
        rows = []
        for item in listing.get("value", []):
            if "folder" not in item:
                continue
            record = self.load_beats(item["name"])
            if record:
                rows.append(self.beat_row(record))
        return self._put_beat_index(pd.DataFrame(rows))


# ---------------------------------------------------------- stacked plots
#
# A plot saved from the Stack & compare (or Series) tab, one folder each,
# beside the cells:
#
#     <root>/
#         stacks_index.csv              rebuildable list of every analysis
#         stacks/
#             <stack_id>/
#                 analysis.json         what is needed to open it again
#                 plot.html             the plot, interactive
#                 aligned.csv           the data as plotted
#                 summary.csv           each file's numbers
#                 files/                the files the plot was made from
#
# Beat analyses the same way, in beats/ with beats_index.csv: one line per
# analysis with every result (counts, forces, energies, areas), so the
# index is the data sheet of everything analysed.
#
# As with the cells, analysis.json is the source of truth and the index is
# only a cache: it goes up last, so a save that fails half way leaves no
# entry pointing at a folder with files missing.

def plain_name(name):
    """A folder name of letters, digits, spaces, '-', '.' and '_' only."""
    text = re.sub(r"[^\w\- .]", "_", str(name), flags=re.UNICODE)
    return re.sub(r"_+", "_", text).strip(" ._") or "untitled"


def safe_name(name):
    """A name OneDrive accepts: the characters it refuses replaced."""
    text = "".join("_" if ch in '\\/:*?"<>|' else ch for ch in str(name))
    return text.strip().strip(".") or "untitled"


# a cell's pictures: photos, and the frames OneDrive shows for videos
PICTURE_TYPES = (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff",
                 ".webp", ".heic")
VIDEO_TYPES = (".mp4", ".mov", ".avi", ".mkv", ".wmv", ".m4v", ".webm",
               ".mpg", ".mpeg")


def picture_kind(name):
    """'image', 'video' or None, by a file's extension."""
    low = str(name or "").lower()
    if low.endswith(PICTURE_TYPES):
        return "image"
    if low.endswith(VIDEO_TYPES):
        return "video"
    return None


_ID_DATE = re.compile(r"(20\d\d)[-_. ]?(0[1-9]|1[0-2])[-_. ]?"
                      r"(0[1-9]|[12]\d|3[01])")


def date_in_id(cell_id):
    """The date a cell's ID (its video's name) starts with or holds, as
    YYYY-MM-DD (2026-11-27_03, 20261127_3, cell 2026.11.27 #3), else ''."""
    found = _ID_DATE.search(str(cell_id or ""))
    return "-".join(found.groups()) if found else ""


def next_cell_id(existing, day):
    """
    The next ID for a cell recorded on ``day`` (YYYY-MM-DD): that date and
    the next number free among the cells of the same date, two digits:
    2026-11-27_01, then 2026-11-27_02… A number after the date is read
    whatever its spelling (2026-11-27_3, 20261127-04, 2026-11-27 cell 5).
    """
    day = str(day)[:10]
    used = []
    for cell in existing or ():
        text = str(cell)
        if date_in_id(text) != day:
            continue
        rest = _ID_DATE.split(text, maxsplit=1)[-1]
        number = re.search(r"\d+", rest)
        if number:
            used.append(int(number.group()))
    return f"{day}_{(max(used) + 1) if used else 1:02d}"


def store_from_secrets(st, root_folder=None):
    """Build a store from ``st.secrets['onedrive']``, or None when unset."""
    try:
        config = dict(st.secrets.get("onedrive", {}))
    except Exception:
        config = {}
    if not config:
        return None
    return OneDriveStore(
        client_id=config.get("client_id"),
        client_secret=config.get("client_secret"),
        account=config.get("account", DEFAULT_ACCOUNT),
        tenant=config.get("tenant"),
        refresh_token=config.get("refresh_token"),
        drive_id=config.get("drive_id"),
        root_folder=root_folder or config.get("root_folder", "AFM cells"),
    )
