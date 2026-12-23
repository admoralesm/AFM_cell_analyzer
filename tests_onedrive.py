"""OneDrive store against a fake Microsoft Graph."""
import io
import json, sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import onedrive_store as od

# the real Graph call, kept before any of the fakes below replace it
REAL_REQUEST = od._request

FAILURES = []
def check(name, cond, detail=""):
    print(("  ok   " if cond else "  FAIL ") + name + ("" if cond else f" {detail}"))
    if not cond: FAILURES.append(name)

class FakeGraph:
    """Records calls; stores files by path."""
    def __init__(self):
        self.files, self.folders, self.calls = {}, set(), []
    def __call__(self, method, url, token=None, data=None, headers=None,
                 timeout=60, raw=False):
        self.calls.append((method, url))
        if "oauth2/v2.0/token" in url:
            return {"access_token": "tok", "expires_in": 3600,
                    "refresh_token": "newer-refresh"}
        if url.endswith("/me/drive"):
            return {"id": "drive1", "driveType": "business",
                    "owner": {"user": {"displayName": "David"}},
                    "quota": {"remaining": 900e9}}
        # by-path addressing
        if ":/content" in url:
            path = url.split("root:/")[1].split(":/content")[0]
            from urllib.parse import unquote
            path = unquote(path)
            if method == "PUT":
                self.files[path] = data
                return {"id": path, "name": path.split("/")[-1]}
            if method == "GET":
                if path not in self.files:
                    raise od.OneDriveError("OneDrive said 404: not found")
                body = self.files[path]
                return body if raw else json.loads(body)
        if ":/createLink" in url:
            return {"link": {"webUrl": "https://onedrive/x"}}
        if method in ("PATCH", "DELETE") and "root:/" in url:
            from urllib.parse import unquote
            path = unquote(url.split("root:/")[1])
            if path not in self.files and path not in self.folders:
                raise od.OneDriveError("OneDrive said 404: not found")
            inside = [f for f in list(self.files)
                      if f == path or f.startswith(path + "/")]
            holds = [d for d in list(self.folders)
                     if d == path or d.startswith(path + "/")]
            if method == "DELETE":
                for f in inside:
                    del self.files[f]
                for d in holds:
                    self.folders.discard(d)
                return {}
            body = json.loads(data.decode() if isinstance(data, bytes)
                              else data)
            into = str(body.get("parentReference", {}).get("id")
                       or "").strip("/")
            name = body.get("name") or path.rsplit("/", 1)[-1]
            dest = f"{into}/{name}".strip("/")
            for f in inside:
                self.files[dest + f[len(path):]] = self.files.pop(f)
            for d in holds:
                self.folders.discard(d)
                self.folders.add(dest + d[len(path):])
            for n in range(1, len(dest.split("/"))):
                self.folders.add("/".join(dest.split("/")[:n]))
            return {"id": dest, "name": name}
        if url.endswith("/children") and method == "POST":
            name = json.loads(data)["name"]
            base = ""
            if "root:/" in url:
                from urllib.parse import unquote
                base = unquote(url.split("root:/")[1].split("/children")[0].rstrip(":"))
            self.folders.add(f"{base}/{name}".strip("/"))
            return {"id": name}
        if method == "GET" and url.endswith(":/children"):
            from urllib.parse import unquote
            base = unquote(url.split("root:/")[1][:-len(":/children")])
            names = {f.split("/")[-1] for f in self.folders
                     if f.rsplit("/", 1)[0] == base and "/" in f}
            files = {f.split("/")[-1]: data for f, data in self.files.items()
                     if f.rsplit("/", 1)[0] == base}
            return {"value": [{"name": n, "folder": {}} for n in sorted(names)]
                    + [{"name": n, "file": {}, "size": len(d),
                        "webUrl": f"https://onedrive/{base}/{n}"}
                       for n, d in sorted(files.items())]}
        if method == "GET" and "root:/" in url:
            from urllib.parse import unquote
            path = unquote(url.split("root:/")[1])
            if path in self.folders:
                return {"id": path, "webUrl": f"https://onedrive/{path}"}
            raise od.OneDriveError("OneDrive said 404: not found")
        if method == "GET" and url.endswith("/root"):
            return {"id": "root"}
        raise AssertionError(f"unexpected call {method} {url}")

fake = FakeGraph()
od._request = fake

store = od.OneDriveStore(client_id="cid", refresh_token="r0", tenant="common")

print("credentials and drive")
status = store.check()
check("check reports the drive", status["ok"], str(status))
check("it names the owner", "David" in status["detail"], status["detail"])
check("it reports free space", "GB free" in status["detail"], status["detail"])
check("auth method is named", "signed in" in store.auth_method(),
      store.auth_method())

print("saving a cell")
record = {"cell_id": "Cell 04/trial 2", "Em_MPa": 0.6, "Ec_kPa": 1.2,
          "En_kPa": 0.0, "r_squared": 0.9997, "chi_squared_reduced": 1.1}
saved = store.save_cell(record, curve_csv="a,b\n1,2\n",
                        thumbnail_png=b"\x89PNG", video_bytes=None)
check("the slash in the name was replaced",
      "Cell 04_trial 2" in saved["onedrive_path"], saved["onedrive_path"])
paths = sorted(fake.files)
check("curve.csv written", any(p.endswith("curve.csv") for p in paths), str(paths))
check("record.json written", any(p.endswith("record.json") for p in paths))
check("thumbnail written", any(p.endswith("thumbnail.png") for p in paths))
check("index written", any(p.endswith("index.csv") for p in paths))

print("reading it back")
back = store.load_cell("Cell 04/trial 2")
check("the record came back", back is not None)
if back:
    check("moduli survived the round trip",
          abs(back["Em_MPa"] - 0.6) < 1e-9, str(back.get("Em_MPa")))
    check("the curve came back as text", back["curve_csv"].startswith("a,b"),
          repr(back.get("curve_csv")))
check("a missing cell returns None", store.load_cell("nope") is None)

print("the index")
frame = store.load_index()
check("one row in the index", len(frame) == 1, str(len(frame)))
check("chi squared is in the index",
      "chi_squared_reduced" in frame.columns, str(list(frame.columns)))
store.save_cell(dict(record, Em_MPa=0.9), curve_csv="a,b\n3,4\n")
frame = store.load_index()
check("re-saving replaces the row, not appends", len(frame) == 1, str(len(frame)))
check("and keeps the newer value",
      abs(float(frame.iloc[0]["Em_MPa"]) - 0.9) < 1e-9, str(frame.iloc[0]["Em_MPa"]))

print("large files")
big = b"x" * (od.SIMPLE_UPLOAD_LIMIT + 10)
sessions = []
def fake2(method, url, token=None, data=None, headers=None, timeout=60, raw=False):
    if ":/createUploadSession" in url:
        sessions.append(url); return {"uploadUrl": "https://upload/session"}
    if url == "https://upload/session":
        sessions.append(headers.get("Content-Range")); return {"id": "big"}
    return fake(method, url, token, data, headers, timeout, raw)
od._request = fake2
store._upload_large("cells/x/video.mp4", big)
check("a large file used an upload session", len(sessions) >= 2, str(sessions[:1]))
check("chunks carry a byte range",
      any(str(r).startswith("bytes ") for r in sessions[1:]), str(sessions[1:]))
od._request = fake

print("refresh token rotation")
check("the newest refresh token is kept",
      store.refresh_token == "newer-refresh", store.refresh_token)

print("no credentials")
bare = od.OneDriveStore(client_id="cid")
try:
    bare.token(); check("bare store refuses to authenticate", False)
except od.OneDriveError as exc:
    check("bare store explains what is missing", "secrets" in str(exc), str(exc))

print("saving a stacked analysis")
fake.calls.clear()
record = {"stack_id": "2026-11-09 1622 Cell 3: compressions",
          "name": "Cell 3: compressions", "saved_at": "2026-11-09T16:22:00",
          "notes": "two files", "state": {"sc_n": 2},
          "files": [{"slot": 0, "name": "a.csv", "path": "files/1_a.csv"},
                    {"slot": 1, "name": "b.csv", "path": "files/2_b.csv"}]}
saved = store.save_stack(record, {
    "files/1_a.csv": "t,F\n0,1\n", "files/2_b.csv": b"t,F\n0,2\n",
    "plot.html": "<html></html>", "aligned.csv": "x\n1\n"})
folder = saved["onedrive_path"]
check("its folder is under stacks, the colon replaced",
      folder.endswith("stacks/2026-11-09 1622 Cell 3_ compressions"), folder)
check("the files went into files/",
      f"{folder}/files/1_a.csv" in fake.files
      and f"{folder}/files/2_b.csv" in fake.files, str(sorted(fake.files)))
check("the plot and table beside them",
      f"{folder}/plot.html" in fake.files and f"{folder}/aligned.csv" in fake.files)
puts = [u for m, u in fake.calls if m == "PUT"]
check("analysis.json after the files, the index last",
      "analysis.json" in puts[-2] and "stacks_index.csv" in puts[-1],
      str(puts[-3:]))
check("the folder's address is kept (no sharing link made)",
      saved["folder_url"].startswith("https://onedrive/")
      and not any("createLink" in u for _, u in fake.calls),
      saved.get("folder_url"))

print("reading it back")
back = store.load_stack("2026-11-09 1622 Cell 3: compressions")
check("the record comes back", back is not None and back["state"] == {"sc_n": 2},
      str(back))
check("a file comes back by its path",
      store.stack_file(back["stack_id"], "files/1_a.csv") == b"t,F\n0,1\n",
      repr(store.stack_file(back["stack_id"], "files/1_a.csv")))
check("a missing analysis is None", store.load_stack("nope") is None)
index = store.load_stack_index()
check("one row in the list, with its files named",
      len(index) == 1 and index.iloc[0]["files"] == "a.csv; b.csv"
      and str(index.iloc[0]["n_files"]) == "2", index.to_dict("records"))
store.save_stack(dict(record, notes="again"), {"plot.html": "<html/>"})
index = store.load_stack_index()
check("saving it again replaces its row",
      len(index) == 1 and index.iloc[0]["notes"] == "again",
      index.to_dict("records"))
store.save_stack(dict(record, stack_id="second", saved_at="2026-11-10T09:00"),
                 {"plot.html": "<html/>"})
index = store.load_stack_index()
check("the newest first", list(index["stack_id"]) ==
      ["second", "2026-11-09 1622 Cell 3_ compressions"], list(index["stack_id"]))
fake.files.pop(store.stack_index_path())
check("the list is rebuilt from the folders",
      len(store.rebuild_stack_index()) == 2)
try:
    store.save_stack({"stack_id": " "}, {}); check("a nameless save is refused", False)
except od.OneDriveError:
    check("a nameless save is refused", True)

print("saving a beat analysis")
fake.calls.clear()
beat = {"beat_id": "2026-11-17 2230 Cell 3 beats", "name": "Cell 3 beats",
        "saved_at": "2026-11-17T22:30:00", "notes": "control",
        "source": "AFM output analysis", "file": "X202509220920.ibw",
        "results": {"Full beats": 15, "Positive peaks": 16,
                    "Energy, all peaks (total) (aJ)": 8650.5,
                    "Positive peak height, mean (µN)": 0.052},
        "settings": {"hi": 0.005}}
saved = store.save_beats(beat, {"data.csv": "t,F\n0,1\n",
                                "results.csv": "Parameter,Value,Unit\n"})
folder = saved["onedrive_path"]
check("its folder is under beats",
      folder.endswith("beats/2026-11-17 2230 Cell 3 beats"), folder)
check("its files beside analysis.json",
      f"{folder}/data.csv" in fake.files
      and f"{folder}/analysis.json" in fake.files, str(sorted(fake.files)))
puts = [u for m, u in fake.calls if m == "PUT"]
check("analysis.json after the files, the index last",
      "analysis.json" in puts[-2] and "beats_index.csv" in puts[-1],
      str(puts[-3:]))
back = store.load_beats(beat["beat_id"])
check("the record and a file come back",
      back is not None and back["settings"] == {"hi": 0.005}
      and store.beat_file(back["beat_id"], "data.csv") == b"t,F\n0,1\n")
index = store.load_beat_index()
check("one line in the index, with every result as a column",
      len(index) == 1 and index.iloc[0]["Full beats"] == 15
      and abs(index.iloc[0]["Energy, all peaks (total) (aJ)"] - 8650.5) < 1e-9
      and list(index.columns)[:3] == ["beat_id", "name", "saved_at"]
      and list(index.columns)[-1] == "folder_url", list(index.columns))
store.save_beats(dict(beat, beat_id="second", saved_at="2026-11-18T09:00",
                      results=dict(beat["results"], **{"Beats per minute (/min)": 15.0})),
                 {"data.csv": "t,F\n"})
index = store.load_beat_index()
check("a second line, newest first, a new result a new column",
      list(index["beat_id"]) == ["second", "2026-11-17 2230 Cell 3 beats"]
      and "Beats per minute (/min)" in index.columns, index.to_dict("records"))
store.save_beats(dict(beat, notes="again"), {"data.csv": "t,F\n"})
check("saving it again replaces its line",
      len(store.load_beat_index()) == 2)
fake.files.pop(store.beat_index_path())
check("the index is rebuilt from the folders",
      len(store.rebuild_beat_index()) == 2)

print("a cell's own analyses, in its folder")
fake.calls.clear()
item = {"item_id": "2026-11-18 164000 Plot 1", "cell": "Cell 7", "kind": "beats",
        "name": "Plot 1", "saved_at": "2026-11-18T16:40:00", "notes": "day 3",
        "source": "AFM output analysis", "file": "X1.ibw",
        "results": {"Full beats": 12, "Energy, all peaks (total) (J)": 6.5e-15},
        "settings": {"hi": 0.005}}
saved = store.save_item(item, {"data.csv": "t,F\n0,1\n", "report.txt": "ok"})
folder = saved["onedrive_path"]
check("it goes in the cell's folder, under its tab",
      folder.endswith("cells/Cell 7/Beat analysis/2026-11-18 164000 Plot 1"),
      folder)
check("its files beside item.json",
      f"{folder}/data.csv" in fake.files and f"{folder}/item.json" in fake.files)
puts = [u for m, u in fake.calls if m == "PUT"]
check("item.json after the files, the index last",
      "item.json" in puts[-2] and "cell_items_index.csv" in puts[-1], puts[-3:])
back = store.load_item("Cell 7", "beats", saved["item_id"])
check("it comes back, with a file",
      back is not None and back["settings"] == {"hi": 0.005}
      and store.item_file("Cell 7", "beats", saved["item_id"], "data.csv")
      == b"t,F\n0,1\n")
store.save_item(dict(item, item_id="2026-11-18 170000 Stack", kind="stack",
                     name="Stack", results={}, saved_at="2026-11-18T17:00"),
                {"plot.html": "<html/>"})
store.save_item(dict(item, cell="Cell 8", item_id="x", kind="fourier",
                     saved_at="2026-11-18T18:00"), {"spectrum.csv": "f,A\n"})
index = store.load_items_index()
check("one line each, newest first, results as columns",
      list(index["cell"]) == ["Cell 8", "Cell 7", "Cell 7"]
      and list(index["kind"]) == ["fourier", "stack", "beats"]
      and "Full beats" in index.columns, index[["cell", "kind"]].to_dict("records"))
store.save_item(dict(item, notes="again"), {"data.csv": "t,F\n"})
check("saving it again replaces its line", len(store.load_items_index()) == 3)
check("the cells, from the analyses and the fitted cells",
      "Cell 7" in store.cell_names() and "Cell 8" in store.cell_names()
      and "Cell 04/trial 2" in store.cell_names(), store.cell_names())
fake.files.pop(store.items_index_path())
check("the index is rebuilt from the folders",
      len(store.rebuild_items_index()) == 3)
store.add_cell_files("Cell 7", {"X1.ibw": b"raw", "video.mp4": b"mp4"})
check("raw files in the cell's Files folder",
      sorted(f["name"] for f in store.cell_files("Cell 7")) == ["X1.ibw", "video.mp4"]
      and store.cell_file("Cell 7", "X1.ibw") == b"raw",
      store.cell_files("Cell 7"))
print("backups")
data, left = store.cell_archive("Cell 7")
import zipfile as _zf
names = sorted(_zf.ZipFile(io.BytesIO(data)).namelist())
check("a cell's ZIP holds its analyses and raw files, laid out as in OneDrive",
      "Files/X1.ibw" in names and "Beat analysis/2026-11-18 164000 Plot 1/data.csv"
      in names and "Beat analysis/2026-11-18 164000 Plot 1/item.json" in names
      and not left, names)
data, left = store.cell_archive("Cell 7", max_file=2)
names = _zf.ZipFile(io.BytesIO(data)).namelist()
check("files too big stay out and are named",
      "Files/video.mp4" not in names and "LEFT_OUT.txt" in names
      and any("video.mp4" in x for x in left), left)
data, _ = store.everything_archive()
names = _zf.ZipFile(io.BytesIO(data)).namelist()
check("everything: every cell, the older saves and the indexes",
      "cell_items_index.csv" in names and "beats_index.csv" in names
      and any(n.startswith("cells/Cell 8/") for n in names)
      and any(n.startswith("stacks/") for n in names), sorted(names)[:8])
saved = store.save_item(dict(item, item_id="who", analysed_by="A. Morales"),
                        {"a.csv": "x"})
check("who analysed it is kept, and is a column of the index",
      store.load_items_index().set_index("item_id").loc["who", "analysed_by"]
      == "A. Morales")
try:
    store.save_item(dict(item, cell=" "), {}); check("a cell is needed", False)
except od.OneDriveError:
    check("a cell is needed", True)

print("client id")
check("a real Application (client) ID, spaces round it or not",
      od.looks_like_client_id(" 1a2b3c4d-1111-2222-3333-444455556666 "))
check("the example text, or an id cut short, is not one",
      not od.looks_like_client_id("the ID from step 2")
      and not od.looks_like_client_id("1a2b3c4d-1111-2222-3333-44445555666")
      and not od.looks_like_client_id(None))
said = ("AADSTS700016: Application with identifier 'the ID from step 2' was "
        "not found in the directory '9188040d-6c67-4c5b-b112-36a304b66dad'.")
check("Microsoft sent the example text back: say to replace it",
      "not an ID" in od.explain(said)
      and "the ID from step 2" in od.explain(said), od.explain(said))
only_work = ("AADSTS9002332: Application '68c34ad4-269c-4972-9376-8b08855b7061'"
             "(AFM_cell_analyzer) is configured for use by Azure Active "
             "Directory users only. Please do not use the /consumers endpoint")
check("a work-only registration: the manifest change, or account = work",
      "AzureADandPersonalMicrosoftAccount" in od.explain(only_work)
      and 'account = "work"' in od.explain(only_work), od.explain(only_work))
check("a real id it does not know: check it, then the account types",
      "personal Microsoft accounts" in od.explain(said.replace(
          "the ID from step 2", "1a2b3c4d-1111-2222-3333-444455556666")))

expired = ("OneDrive said 400: AADSTS700082: The refresh token has expired "
           "due to inactivity. The token was issued on 2026-07-01 and was "
           "inactive for 90.00:00:00.")
check("a sign-in that ran out: sign in again and replace it in Secrets",
      "Sign in again" in od.explain(expired)
      and "Secrets" in od.explain(expired), od.explain(expired))
revoked = ("OneDrive said 400: AADSTS50173: The provided grant has expired "
           "due to it being revoked, a fresh auth token is needed.")
check("a sign-in ended by a password change: the same fix",
      "Sign in again" in od.explain(revoked), od.explain(revoked))
torn = ("OneDrive said 400: AADSTS9002313: Invalid request. Request is "
        "malformed or invalid.")
check("a token pasted in pieces: paste the new block in one piece",
      "in one piece" in od.explain(torn), od.explain(torn))
check("no network: nothing to change, try again",
      "Nothing needs changing" in od.explain(
          "Could not reach OneDrive: [Errno -3] Temporary failure"))


# the sign-in code not used yet: Microsoft's description alone (its
# error field, authorization_pending, does not reach the message)
_request_was = od._request


def _pending(*args, **kwargs):
    raise od.OneDriveError(
        "OneDrive said 400: AADSTS70016: The provided request has not yet "
        "been authorized by the user. The user must input their code. "
        "Trace ID: x Correlation ID: y Timestamp: 2026-11-28 06:20:09Z")


def _ran_out(*args, **kwargs):
    raise od.OneDriveError("OneDrive said 400: AADSTS70019: The "
                           "verification code expired.")


try:
    od._request = _pending
    check("a code not typed yet is still waiting (None), not a failure",
          od.poll_device_login("cid", "code") is None)
    od._request = _ran_out
    try:
        od.poll_device_login("cid", "code")
        ran_out = ""
    except od.OneDriveError as exc:
        ran_out = str(exc)
    check("a code that ran out says to start again",
          "expired" in ran_out and "Start again" in ran_out, ran_out)
finally:
    od._request = _request_was


# ---- a cell's card, its ID and its pictures ----
import pandas as pd  # noqa: E402

check("pictures and videos told by their extension",
      [od.picture_kind(n) for n in ("a.JPG", "b.tif", "v.MP4", "c.mov",
                                    "x.ibw", "")]
      == ["image", "image", "video", "video", None, None])
check("the date an ID holds, however it is written",
      [od.date_in_id(n) for n in ("2026-11-27_03", "20261127_3",
                                  "cell 2026.11.27 #3", "dish 2 cell 3",
                                  "2026-13-40_1")]
      == ["2026-11-27", "2026-11-27", "2026-11-27", "", ""])
check("the next ID: the date and the next free number",
      od.next_cell_id(["2026-11-27_01", "2026-11-27_02", "20261127-05",
                       "2026-11-26_09", "other"], "2026-11-27")
      == "2026-11-27_06"
      and od.next_cell_id([], "2026-11-28") == "2026-11-28_01"
      and od.next_cell_id(["2026-11-28 cell 2"], "2026-11-28")
      == "2026-11-28_03", od.next_cell_id([], "2026-11-28"))


class _Memory(od.OneDriveStore):
    """The store with OneDrive in a dict: uploads kept, downloads read."""

    def __init__(self):
        super().__init__(client_id="c", refresh_token="r", root_folder="AFM")
        self.files, self.asked = {}, []

    def token(self):
        return "t"

    def ensure_folder(self, name, parent_path=""):
        return f"{parent_path.strip('/')}/{name}".strip("/")

    def upload(self, folder_path, name, content):
        data = content.encode() if isinstance(content, str) else content
        self.files[f"{folder_path}/{name}"] = data

    def _download(self, path):
        if path not in self.files:
            raise od.OneDriveError("404")
        return self.files[path]


mem = _Memory()
mem.save_cell_info({"cell": "2026-11-27_01", "date": "2026-11-27",
                    "cantilever": "MLCT-C", "k": 0.01})
mem.save_cell_info({"cell": "2026-11-27_02", "cantilever": "PFQNM"})
mem.save_cell_info({"cell": "2026-11-27_01", "date": "2026-11-27",
                    "cantilever": "MLCT-D", "k": "0.03", "notes": "after"})
cards = mem.load_cells_index()
first = mem.load_cell_info("2026-11-27_01")
check("cards: written, read back, and saved again in place of the old",
      list(cards["cell"]) == ["2026-11-27_02", "2026-11-27_01"]
      and cards.set_index("cell").loc["2026-11-27_01", "cantilever"]
      == "MLCT-D" and first["k"] == "0.03" and first["notes"] == "after"
      and "updated_at" in first, cards.to_dict("records"))
mem.load_items_index = lambda: pd.DataFrame()
mem.load_index = lambda: pd.DataFrame()
check("a cell with a card and nothing saved yet is listed",
      mem.cell_names() == ["2026-11-27_01", "2026-11-27_02"],
      mem.cell_names())


_BATCH_CALLS = []


def _batch(method, url, token=None, data=None, headers=None, **kwargs):
    _BATCH_CALLS.append((method, url))
    asked = json.loads(data.decode())["requests"]
    replies = []
    for ask in asked:
        if ask["url"].split(":/children")[0].endswith("/Files"):
            value = [
                {"name": "dish.jpg", "file": {}, "size": 2000,
                 "webUrl": "https://onedrive/dish.jpg",
                 "thumbnails": [{"medium": {"url": "https://t/m.jpg"},
                                 "large": {"url": "https://t/l.jpg"}}]},
                {"name": "cell.mp4", "file": {}, "size": 9e6,
                 "webUrl": "https://onedrive/cell.mp4", "thumbnails": []},
                {"name": "curve.ibw", "file": {}, "size": 10},
                {"name": "sub", "folder": {}}]
            replies.append({"id": ask["id"], "status": 200,
                            "body": {"value": value}})
        else:
            replies.append({"id": ask["id"], "status": 404, "body": {}})
    return {"responses": replies}


_request_was = od._request
try:
    od._request = _batch
    pics = _Memory().cell_pictures([f"c{n}" for n in range(9)])
finally:
    od._request = _request_was
check("pictures of 9 cells in 2 requests of 20: images and videos only, "
      "with their thumbnails",
      _BATCH_CALLS == [("POST", f"{od.GRAPH}/$batch")] * 2
      and len(pics) == 9 and all(len(v) == 2 for v in pics.values())
      and pics["c0"][0]["thumb"] == "https://t/m.jpg"
      and pics["c0"][0]["large"] == "https://t/l.jpg"
      and pics["c0"][1]["kind"] == "video" and pics["c0"][1]["thumb"] == ""
      and pics["c0"][0]["folder"] == "Files", pics["c0"])

print()
if FAILURES:
    print(f"{len(FAILURES)} failing: {FAILURES}"); sys.exit(1)
print("all passing")


# ---- a folder inside a folder is made at root:/a/b:/children (Graph
# answers 400, Invalid request, to root:/a/b/children)
_MADE = []


def _folders(method, url, token=None, data=None, headers=None, **kwargs):
    if "oauth2/v2.0/token" in url:
        return {"access_token": "t", "expires_in": 3600}
    if method == "GET" and "root:/" in url:
        raise od.OneDriveError("OneDrive said 404: not found")
    if method == "POST":
        _MADE.append(url)
        if "root:/" in url and ":/children" not in url:
            raise od.OneDriveError("OneDrive said 400: Invalid request")
        return {}
    if method == "PUT":
        raise od.OneDriveError("OneDrive said 507: Insufficient storage")
    return {"access_token": "t", "expires_in": 3600}


_saved_request = od._request
od._request = _folders
try:
    _st = od.OneDriveStore(client_id="c", refresh_token="r", root_folder="AFM")
    made = _st.ensure_folder("Beat analysis", "AFM/cells/20250922_6")
    check("a folder inside folders is made at its parent's :/children",
          made == "AFM/cells/20250922_6/Beat analysis"
          and _MADE[-1].endswith("/root:/AFM/cells/20250922_6:/children"))
    _st.ensure_folder("AFM")
    check("a folder at the top at root/children",
          _MADE[-1].endswith("/root/children"))
    try:
        _st.upload("AFM/x", "beats (before).csv", b"1,2")
        named = ""
    except od.OneDriveError as exc:
        named = str(exc)
    check("a refused upload says which file", "AFM/x/beats (before).csv" in named
          and "507" in named)
finally:
    od._request = _saved_request

print("\na passing fault at Microsoft's end")
import io as _io
import urllib.error as _ue


class _Answer:
    """What a Graph call gives back when it works."""

    def __enter__(self):
        return self

    def __exit__(self, *rest):
        return False

    def read(self):
        return b'{"ok": true}'


def _busy(code, retry_after=None):
    return _ue.HTTPError("https://graph/x", code, "busy",
                         {"Retry-After": retry_after} if retry_after else {},
                         _io.BytesIO(b'{"error":{"message":"busy"}}'))


_real_open, _real_sleep = od._OPENER.open, od.time.sleep
_waited, _went = [], []
od.time.sleep = lambda n: _waited.append(round(float(n), 2))
try:
    def _flaky(request, timeout=None):
        _went.append(1)
        if len(_went) <= 2:
            raise _busy(504)
        return _Answer()

    od._OPENER.open = _flaky
    got = REAL_REQUEST("GET", "https://graph/x")
    check("a 504 is waited out and the call goes again",
          got == {"ok": True} and len(_went) == 3, f"{_went} {got}")
    check("each wait is longer than the one before",
          _waited == [1.5, 3.0], str(_waited))

    _went.clear()
    _waited.clear()

    def _always(request, timeout=None):
        _went.append(1)
        raise _busy(503)

    od._OPENER.open = _always
    try:
        REAL_REQUEST("GET", "https://graph/x")
        check("a fault that will not pass is raised in the end", False)
    except od.OneDriveError as exc:
        check("a fault that will not pass is raised in the end",
              "503" in str(exc) and "try it again" in str(exc),
              str(exc)[:90])
    check("it gave up after five goes", len(_went) == 5, str(len(_went)))

    _went.clear()
    _waited.clear()

    def _throttled(request, timeout=None):
        _went.append(1)
        raise _busy(429, "7")

    od._OPENER.open = _throttled
    try:
        REAL_REQUEST("GET", "https://graph/x", tries=1)
    except od.OneDriveError:
        pass
    check("when Graph asks for a wait, that wait is kept",
          _waited == [7.0], str(_waited))

    _went.clear()
    _waited.clear()

    def _refused(request, timeout=None):
        _went.append(1)
        raise _ue.URLError("no route to host")

    od._OPENER.open = _refused
    try:
        REAL_REQUEST("GET", "https://graph/x")
        check("a network that cannot be reached is raised", False)
    except od.OneDriveError as exc:
        check("a network that cannot be reached is raised",
              "Could not reach" in str(exc), str(exc)[:60])
    check("and it is tried fewer times than a busy server",
          len(_went) == 3, str(len(_went)))

    _went.clear()

    def _works(request, timeout=None):
        _went.append(1)
        return _Answer()

    od._OPENER.open = _works
    REAL_REQUEST("GET", "https://graph/x")
    check("a call that works is made once and no more", len(_went) == 1)

    _went.clear()

    def _wrong(request, timeout=None):
        _went.append(1)
        raise _busy(404)

    od._OPENER.open = _wrong
    try:
        REAL_REQUEST("GET", "https://graph/x")
    except od.OneDriveError as exc:
        check("a call that was simply wrong is not tried again",
              len(_went) == 1 and "404" in str(exc), str(len(_went)))
finally:
    od._OPENER.open, od.time.sleep = _real_open, _real_sleep

print("all passing" if not FAILURES else f"{len(FAILURES)} failing")


# ---- an analysis named with brackets is saved in a plain folder
_saved_request = od._request
_g = FakeGraph()
od._request = _g
try:
    _st = od.OneDriveStore(client_id="c", refresh_token="r", root_folder="AFM")
    rec = _st.save_item({"cell": "20290922_7", "kind": "beats",
                         "item_id": "2026-11-28 174800 X2025 (before)",
                         "name": "X2025 (before)", "results": {}},
                        {"beats.csv": "a,b"})
    check("brackets kept out of the analysis's folder, its name kept",
          rec["item_id"] == "2026-11-28 174800 X2025 _before"
          and rec["name"] == "X2025 (before)"
          and "(" not in rec["onedrive_path"])
    check("and it opens again", _st.load_item("20290922_7", "beats",
                                              rec["item_id"]) is not None)
finally:
    od._request = _saved_request
print("all passing" if not FAILURES else f"{len(FAILURES)} failing")


# ---- a file's content is fetched from Graph's download address without
# the sign-in token (a redirect to another host)
import http.server
import threading

_SEEN = {}


class _Content(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/graph":
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{_B.server_port}/file")
            self.end_headers()
            return
        _SEEN["auth"] = self.headers.get("Authorization")
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"cell,kind\n")


_A = http.server.HTTPServer(("localhost", 0), _Content)
_B = http.server.HTTPServer(("127.0.0.1", 0), _Content)
for _srv in (_A, _B):
    threading.Thread(target=_srv.serve_forever, daemon=True).start()
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("_od_fresh", od.__file__)
_fresh = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_fresh)
_body = _fresh._request("GET", f"http://localhost:{_A.server_port}/graph",
                    token="secret", raw=True)
check("redirected to the download address: the file, without the token",
      _body == b"cell,kind\n" and _SEEN.get("auth") is None)
for _srv in (_A, _B):
    _srv.shutdown()
# ------------------------------------------------ two cells merged into one
fake3 = FakeGraph()
od._request = fake3
m = od.OneDriveStore(client_id="cid", refresh_token="r0", tenant="common")
m.save_cell_info({"cell": "2026-11-27_03", "name": "", "cantilever": "C",
                  "notes": "the good one"})
m.save_cell_info({"cell": "2026-11-27_3", "name": "twin",
                  "date": "2026-11-27", "cell_type": "hiPSC-CM",
                  "notes": "typed the ID wrong"})
m.save_item({"cell": "2026-11-27_03", "kind": "beats", "item_id": "a1",
             "name": "first"}, {"data.csv": "x\n1\n"})
m.save_item({"cell": "2026-11-27_3", "kind": "beats", "item_id": "b1",
             "name": "second"}, {"data.csv": "x\n2\n"})
m.save_item({"cell": "2026-11-27_3", "kind": "figure", "item_id": "b2",
             "name": "a figure"}, {"figure.json": "{}"})
m.add_cell_files("2026-11-27_03", {"rec.csv": b"x\n1\n"})
m.add_cell_files("2026-11-27_3", {"rec.csv": b"x\n9\n", "other.ibw": b"\0"})
m.append_to_index({"cell_id": "2026-11-27_3", "Em_MPa": 0.5})
moved = m.merge_cells("2026-11-27_3", "2026-11-27_03")
rows = m.load_items_index()
kept = rows[rows["cell"].astype(str) == "2026-11-27_03"]
check("every analysis is in the one cell now",
      len(rows) == 3 and len(kept) == 3, list(rows.get("cell", [])))
check("each analysis's own record says so", moved["items"] == 2, moved)
files = sorted(f["name"] for f in m.cell_files("2026-11-27_03"))
check("both cells' raw files, the clash renamed",
      files == ["other.ibw", "rec (from 2026-11-27_3).csv", "rec.csv"], files)
card = m.load_cell_info("2026-11-27_03")
check("the card takes what it had not got",
      (card.get("cantilever"), card.get("cell_type"), card.get("name"),
       card.get("date")) == ("C", "hiPSC-CM", "twin", "2026-11-27"), card)
check("both notes are kept",
      "the good one" in card.get("notes", "")
      and "typed the ID wrong" in card.get("notes", ""), card.get("notes"))
check("the emptied cell is gone from the list of cells",
      list(m.load_cells_index()["cell"]) == ["2026-11-27_03"],
      list(m.load_cells_index()["cell"]))
check("its folder went to the recycle bin",
      not [f for f in fake3.files if "/2026-11-27_3/" in f],
      [f for f in fake3.files if "/2026-11-27_3/" in f][:3])
check("the fitted moduli follow the cell",
      list(m.load_index()["cell_id"]) == ["2026-11-27_03"],
      list(m.load_index()["cell_id"]))
check("nothing was downloaded to move it: whole folders moved where they "
      "were free",
      [c[0] for c in fake3.calls].count("PATCH") == 4,
      [c[0] for c in fake3.calls].count("PATCH"))
try:
    m.merge_cells("2026-11-27_03", "2026-11-27_03")
    check("a cell cannot be merged into itself", False)
except od.OneDriveError as exc:
    check("a cell cannot be merged into itself", "same cell" in str(exc))
try:
    m.merge_cells("no such cell", "2026-11-27_03")
    check("a cell that is not there is said so", False)
except od.OneDriveError as exc:
    check("a cell that is not there is said so", "no folder" in str(exc))
# ------------------------- a save keeps the fields it was not given
# A card is written field by field from CELL_FIELDS, so a field left out
# of the call used to be written back as "": the call replaced the card
# instead of changing part of it. Saving from a screen with no Tags box
# emptied the tags.
fake4 = FakeGraph()
od._request = fake4
w = od.OneDriveStore(client_id="cid", refresh_token="r0", tenant="common")
w.save_cell_info({"cell": "K1", "name": "alpha", "tags": "treated, redo",
                  "notes": "keep me", "cover": "p.png",
                  "afm_height_um": "12"})
w.save_cell_info({"cell": "K1", "name": "beta"})        # one field only
card = w.load_cell_info("K1")
check("the field that was given is changed", card["name"] == "beta", card)
check("tags the caller never mentioned are kept",
      card["tags"] == "treated, redo", card)
check("so are notes, cover and the afm reading",
      (card["notes"], card["cover"], card["afm_height_um"])
      == ("keep me", "p.png", "12"), card)
w.save_cell_info({"cell": "K1", "notes": ""})           # cleared on purpose
card = w.load_cell_info("K1")
check("a field given as empty is still cleared", card["notes"] == "", card)
check("and its neighbours are not", card["tags"] == "treated, redo", card)
_row = w.load_cells_index()
_row = _row[_row["cell"].astype(str) == "K1"].iloc[-1]
check("the index row says the same as the card",
      str(_row["tags"]) == "treated, redo", dict(_row))

# the same for the bulk write, which carried nothing over at all
w.save_cell_info({"cell": "K2", "name": "gamma", "tags": "other"})
w.save_many_cells([{"cell": "K1", "condition": "treated"},
                   {"cell": "K2", "condition": "ctrl"}])
k1, k2 = w.load_cell_info("K1"), w.load_cell_info("K2")
check("save_many_cells keeps what it was not given",
      (k1["tags"], k2["tags"]) == ("treated, redo", "other"), (k1, k2))
check("and writes what it was",
      (k1["condition"], k2["condition"]) == ("treated", "ctrl"),
      (k1["condition"], k2["condition"]))
check("neither cell borrowed the other's fields",
      (k1["name"], k2["name"]) == ("beta", "gamma"), (k1["name"], k2["name"]))

# ------------- a folder still listed after a delete is not listed again
# OneDrive's delete is not instant. While the emptied cell's folder was
# still in the listing, rebuilding the index put that cell back as a
# second entry for the same cell, and the entry pointed at a folder in
# the recycle bin, so saving it answered 410.
fake5 = FakeGraph()
od._request = fake5
r = od.OneDriveStore(client_id="cid", refresh_token="r0", tenant="common")
r.save_cell_info({"cell": "A1", "name": "keep"})
r.save_cell_info({"cell": "A2", "name": "merged away"})
r.rebuild_items_index()
check("both cells are listed to begin with",
      sorted(r.load_cells_index()["cell"]) == ["A1", "A2"],
      list(r.load_cells_index()["cell"]))
r.rebuild_items_index(skip={"A2"})
check("a cell left out stays out, though its folder is still there",
      list(r.load_cells_index()["cell"]) == ["A1"],
      list(r.load_cells_index()["cell"]))

# ------------- a deleted folder is forgotten along with what is inside
f = od.OneDriveStore(client_id="cid", refresh_token="r0", tenant="common")
f.__dict__["_folders_seen"] = {"a/b", "a/b/Files", "a/b/Pictures",
                               "a/bc", "a/c"}
f.forget_folder("a/b")
check("the folder and its own folders are forgotten",
      not {"a/b", "a/b/Files", "a/b/Pictures"} & f._folders_seen,
      f._folders_seen)
check("a folder whose name merely starts the same is kept",
      {"a/bc", "a/c"} <= f._folders_seen, f._folders_seen)

# ------------- a merge changes two cells, it does not read everything
# merge_cells used to finish with a full rebuild: every cell folder
# walked and every card and item.json downloaded, to change two cells.
# That is why a merge was slow, and why it would not stick — the walk
# still found the folder just recycled and wrote that cell back.
fake6 = FakeGraph()
od._request = fake6
g = od.OneDriveStore(client_id="cid", refresh_token="r0", tenant="common")
for _n in range(8):
    g.save_cell_info({"cell": f"X{_n}", "name": f"cell {_n}"})
    g.save_item({"cell": f"X{_n}", "kind": "beats", "item_id": f"i{_n}",
                 "name": "a run"}, {"data.csv": "x\n1\n"})
g.save_item({"cell": "X1", "kind": "beats", "item_id": "i1b",
             "name": "another"}, {"data.csv": "x\n2\n"})
_before = len(fake6.calls)
_got = g.merge_cells("X1", "X0")
_cost = len(fake6.calls) - _before
_cells = sorted(g.load_cells_index()["cell"].astype(str))
check("the emptied cell is out of the list", "X1" not in _cells, _cells)
check("and no cell is listed twice", len(_cells) == len(set(_cells)), _cells)
check("its analyses are under the other cell now",
      (g.load_items_index()["cell"].astype(str) == "X0").sum() == 3,
      g.load_items_index()["cell"].tolist())
check("every other cell is left alone",
      _cells == ["X0", "X2", "X3", "X4", "X5", "X6", "X7"], _cells)
check("the merge names the folder it emptied", _got.get("folder") == "X1",
      _got)
check("it did not walk the whole library", _cost < 40, _cost)
_a = len(fake6.calls)
g.move_item_rows("X2", "X0")
g.drop_cell_row("X2")
_relist = len(fake6.calls) - _a
_b = len(fake6.calls)
g.rebuild_items_index()
_walk = len(fake6.calls) - _b
check("relisting two cells costs a handful of requests, a walk costs "
      "one per cell and per analysis", _relist < _walk / 4,
      (_relist, _walk))

print("all passing" if not FAILURES else f"{len(FAILURES)} failing")
