"""AFM's private OneDrive job relay. No listener, tunnel, pickle, or arbitrary tasks.

The Streamlit process submits a fixed scientific operation on an existing cell
video. A single trusted Mac worker reads the queue using the same OneDrive
configuration, runs the existing engines, and returns numeric arrays. Original
cell files and saved scientific analyses are not modified by this relay.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import time
import uuid
import zipfile

import numpy as np

import onedrive_store as od
from afm_permissions import analysis_write, require_admin

PROTOCOL = 1
CELL_TRACKING_RELAY_VERSION = 17
# The immediately preceding engine used exactly these scientific methods and
# result schemas. Resume its queued requests on the new implementation and
# allow collection of its already-finished results. No arbitrary version bypass.
PREVIOUS_ENGINE = "574518f872ff628f0026499739c931667ce2990a984a1a8c866e9efb80438b9c"
PREVIOUS_ENGINES = frozenset((PREVIOUS_ENGINE, "d532a35997bb69ff137ebd0d2fbeb1e2b11ffbf280c085ff67153ff1db9cb57b", "cc1012ab88e45ed1f57c4d82f5c91306142a4df377fcace2caf796f2c6b1c84c", "f678a8946c30f60e1b61b8eb2bdd5414eb9f2f55874d7bc96404dece909517d4", "639583d5cdb396baf3e252f2a3a0ec0bdefd5275a6e91e10edb45841902f7d3d", "aa64f54849084fe454edbe16eab717da0bc22f2a1bf83db8000a5460eb99ad34", "914f536cbed5e47e27b21598586d8cbccf91ffe5815ce9a9675c0f103b372e3a", "2a2f95ea882dc7f6cfb4878f04952e48fc8b9164f705c23b1a04a6dbdb8f28b6", "4f160ac527175ae7e7d318829d6996858e491d056f751991dd29091fce34d915", "4f053b2241159a9175d700d905e4d91fae23cc87d36e08188c58678f774db7c4", "e7785a293bd52f174af5f148f0980a2f2c9aa7df086b6a2907e31c418e880053"))
HISTORY_LIMIT = 120
SUPPORTED_TASKS = frozenset(("tracking", "automatic", "outline", "classic_automatic"))
CELL_TRACKING_UPDATE = (
    "Upload the complete Cell Tracking update to GitHub. Reboot Streamlit, restart Start_AFM_GitHub_Worker.command on your Mac, then check the worker."
)
POLL_SECONDS = 20
PREVIEW_SECONDS = 30
PREVIEW_MAX_POINTS = 240
PREVIEW_MAX_JPEG = 24 * 1024
PREVIEW_MAX_JSON = 56 * 1024
CLASSIC_PREVIEW_MAX_POINTS = 1600
CLASSIC_PREVIEW_MAX_JSON = 96 * 1024
HEARTBEAT_SECONDS = 60
SETTINGS_POLL_SECONDS = 60
WORKER_SETTINGS_NAME = "worker_settings.json"
MAX_INPUT = 500 * 1024 * 1024
MAX_RESULT = 128 * 1024 * 1024
MAX_PENDING = 20
TERMINAL = {"Completed", "Cancelled", "Failed"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".wmv", ".m4v", ".webm", ".mpg", ".mpeg"}
ID_RE = re.compile(r"^[0-9a-f]{32}$")


def engine_version():
    h = hashlib.sha256()
    for name in ("auto_analysis.py", "cell_tracking.py", "outline_tracking.py", "remote_processing.py", "afm_compute_worker.py", "afm_mac_runtime.py", "classic_auto_analysis.py", "classic_cell_tracking.py", "video_run_history.py", "video_review.py", "afm_auto_archive.py", "adaptive_object_tracking.py", "paired_tracking.py"):
        h.update((Path(__file__).resolve().parent / name).read_text(encoding="utf-8").encode("utf-8"))
    return h.hexdigest()


def file_origin(path, cell, name, folder, data=None):
    """Bind a request to the exact bytes previously opened in the browser."""
    if data is None:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        digest = h.hexdigest()
    else:
        digest = hashlib.sha256(data).hexdigest()
    stat = os.stat(path)
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "cell": od.safe_name(str(cell)), "name": str(name), "folder": str(folder or ""),
            "sha256": digest}


def origin_for(path, origin):
    if not isinstance(origin, dict) or origin.get("path") != str(path):
        raise ValueError("For Mac processing, open a video already saved in a cell in OneDrive (Cells → Pictures/Videos → Open in Video tab).")
    stat = os.stat(path)
    if stat.st_size != origin["size"] or stat.st_mtime_ns != origin["mtime_ns"]:
        raise ValueError("The loaded video changed. Reopen it from the cell before sending it to the Mac.")
    return {k: origin[k] for k in ("cell", "name", "folder", "size", "sha256")}


def _source_valid(source):
    if not isinstance(source, dict):
        raise ValueError("Invalid video source.")
    cell, name, folder = source.get("cell"), source.get("name"), source.get("folder")
    if not isinstance(cell, str) or not cell or not isinstance(name, str) or not name:
        raise ValueError("Missing cell or video name.")
    if not all(not any(c in x for c in ("/", "\\", "\x00")) and x not in (".", "..") for x in (cell, name)):
        raise ValueError("Invalid cell or video name.")
    if folder not in ("", "Files", "Pictures") or Path(name).suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError("Only a video in an existing cell can be processed.")
    if type(source.get("size")) is not int or not 0 < source["size"] <= MAX_INPUT:
        raise ValueError("Video size outside the 500 MB worker limit.")
    if not re.fullmatch(r"[0-9a-f]{64}", str(source.get("sha256", ""))):
        raise ValueError("Missing video fingerprint.")


def _plain(value):
    """Only JSON data travels in requests. No callable or path supplied."""
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(x) for x in value]
    if value is None or isinstance(value, (str, int, bool, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("A processing setting is not finite.")
        return value
    raise TypeError("Unsupported processing setting.")


def _json_bytes(value):
    return json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


class Relay:
    def __init__(self, store):
        self.store = store
        self.root = f"{str(store.root_folder).strip('/')}/_afm_processing"
        self.inbox = self.root + "/inbox"
        self.jobs = self.root + "/jobs"

    def ensure(self):
        with analysis_write():
            self.store.ensure_path(self.inbox)
            self.store.ensure_path(self.jobs)

    def job_path(self, ident):
        if not ID_RE.fullmatch(str(ident)):
            raise ValueError("Invalid job ID.")
        return self.jobs + "/" + ident

    def read(self, path):
        try:
            return json.loads(self.store._download(path).decode("utf-8"))
        except od.OneDriveError as exc:
            if od._missing(exc):
                return None
            raise

    def write(self, path, value):
        parent, name = path.rsplit("/", 1)
        if path == self.root + "/" + WORKER_SETTINGS_NAME:
            raise PermissionError("Mac capacity must be changed through the administrator settings.")
        with analysis_write():
            self.store.upload(parent, name, _json_bytes(value))

    def worker_settings(self):
        """One small, private settings document; worker can read it without UI auth."""
        data=self.read(self.root + "/" + WORKER_SETTINGS_NAME)
        if data is None:
            return None
        if (not isinstance(data,dict) or set(data)!={"schema","revision","mode","workers","buffer_mib"}
                or type(data["schema"]) is not int or data["schema"]!=1
                or not ID_RE.fullmatch(str(data["revision"]))):
            raise ValueError("Invalid Mac capacity document.")
        if data["mode"]=="launcher":
            if data["workers"] is not None or data["buffer_mib"] is not None:
                raise ValueError("Invalid launcher defaults.")
        else:
            from afm_mac_runtime import validate_policy
            mode,workers,buffer_mib=validate_policy(data["mode"],data["workers"],data["buffer_mib"])
            data=dict(data,mode=mode,workers=workers,buffer_mib=buffer_mib)
        return data

    def save_worker_settings(self,mode,workers=None,buffer_mib=None):
        # Never use the researcher analysis-write context for this setting.
        require_admin()
        if mode=="launcher":
            workers=buffer_mib=None
        else:
            from afm_mac_runtime import validate_policy
            mode,workers,buffer_mib=validate_policy(mode,workers,buffer_mib)
        data=dict(schema=1,revision=uuid.uuid4().hex,mode=mode,workers=workers,buffer_mib=buffer_mib)
        self.store.ensure_path(self.root)
        self.store.upload(self.root,WORKER_SETTINGS_NAME,_json_bytes(data))
        return data

    def worker_info(self):
        data=self.read(self.root + "/worker.json")
        return data if isinstance(data,dict) else {}

    def verify_cell_tracking_worker(self, engine):
        """Fail before publishing any task if the known worker cannot run it."""
        data = self.read(self.root + "/worker.json")
        if not isinstance(data, dict):
            raise RuntimeError("Mac worker has not connected. Start Start_AFM_Worker.command, then check the Mac worker.")
        if data.get("protocol") != PROTOCOL or data.get("engine") != engine:
            raise RuntimeError("Mac worker and website have different Cell Tracking versions. " + CELL_TRACKING_UPDATE)
        # A matching offline worker can still take a queued request when awake.
        return True

    def submit(self, kind, source, settings, label, signature, live_preview=False, tracking_mode="detailed", quick_fps=20., after_id=None, priority=False, auto_save=False, analyst=""):
        _source_valid(source)
        if kind not in SUPPORTED_TASKS:
            raise ValueError("Unknown processing task.")
        try:
            engine = engine_version()
        except FileNotFoundError as exc:
            raise RuntimeError("A matching analysis file is missing. " + CELL_TRACKING_UPDATE) from exc
        if kind == "classic_automatic":
            self.verify_cell_tracking_worker(engine)
        if kind == "outline":
            if tracking_mode not in ("quick","detailed"):
                raise ValueError("Unknown Cell Tracking mode.")
            if tracking_mode=="quick" and (not math.isfinite(float(quick_fps)) or not 5<=float(quick_fps)<=60):
                raise ValueError("Quick analysis rate must be 5–60 frames/s.")
            if after_id is not None and (tracking_mode!="detailed" or not ID_RE.fullmatch(str(after_id))):
                raise ValueError("Invalid Quick Analysis dependency.")
            self.verify_cell_tracking_worker(engine)
            if after_id is not None:
                earlier=self.read(self.job_path(str(after_id))+"/request.json")
                if (not isinstance(earlier,dict) or earlier.get("kind")!="outline" or
                    earlier.get("tracking_mode")!="quick" or earlier.get("source")!=source or earlier.get("engine") not in ({engine} | PREVIOUS_ENGINES)):
                    raise ValueError("Detailed Analysis dependency is not a matching Quick Analysis job.")
        self.ensure()
        if len(self.store._children(self.inbox)) >= MAX_PENDING:
            raise RuntimeError("The Mac processing queue is full. Wait for existing jobs.")
        ident = uuid.uuid4().hex
        job = self.job_path(ident)
        with analysis_write():
            self.store.ensure_folder(ident, self.jobs)
        request = {"protocol": PROTOCOL, "id": ident, "engine": engine,
                   "kind": kind, "source": source, "settings": _plain(settings),
                   "label": str(label)[:240], "created": time.time()}
        if kind == "classic_automatic" and auto_save is True:
            request.update(auto_save=True, analyst=str(analyst)[:160])
        if kind == "outline":
            request["tracking_mode"]=tracking_mode
            if live_preview is True:
                request["live_preview"]=True
            if tracking_mode=="quick":
                request["quick_fps"]=float(quick_fps)
            if after_id is not None:
                request["after_id"]=str(after_id)
            if tracking_mode=="detailed" and priority is True:
                request["priority"]=True
        encoded = _json_bytes(request)
        if len(encoded) > 256 * 1024:
            raise ValueError("The tracking settings are too large.")
        self.write(job + "/request.json", request)
        # Publish the inbox marker last. No duplicate video upload.
        self.write(f"{self.inbox}/{ident}.json", request)
        return RemoteJob(self, ident, signature, label, kind, request=request)

    def recover(self, ident):
        request = self.read(self.job_path(ident) + "/request.json")
        if not request or request.get("id") != ident or request.get("protocol") != PROTOCOL:
            raise ValueError("No matching saved Mac job was found.")
        if request.get("engine") not in ({engine_version()} | PREVIOUS_ENGINES):
            raise ValueError("This job used a different analysis version. Keep the original application version to collect it.")
        _source_valid(request.get("source"))
        if request.get("kind") not in SUPPORTED_TASKS:
            raise ValueError("Unknown job type.")
        return RemoteJob(self, ident, None, request["label"], request["kind"], request=request)

    def heartbeat(self,data=None):
        if data is None:
            data = self.worker_info()
        if not data:
            return "Mac worker has not connected yet."
        try:
            age = max(0.0, time.time() - float(data["at"]))
            if data.get("engine") != engine_version() or data.get("protocol") != PROTOCOL:
                return "Mac worker version differs. " + CELL_TRACKING_UPDATE
            if age > 180 or data.get("state") == "Stopped":
                return "Mac worker is offline or asleep. Queued jobs will wait."
            result="Mac worker online · " + str(data.get("state", "Ready")) + " · Cell Tracking enabled"
            resources=data.get("resources")
            if isinstance(resources,dict) and resources.get("mode") in ("balanced","performance","turbo","overnight"):
                result += f" · {resources['mode'].title()} · {resources.get('configured_slots',1)} maximum job(s)"
            return result
        except (KeyError, TypeError, ValueError):
            return "Mac worker sent invalid status."

    def pending(self):
        return sorted((item for item in self.store._children(self.inbox)
                       if "file" in item and re.fullmatch(r"[0-9a-f]{32}\.json", str(item.get("name", "")))),
                      key=lambda x: (x.get("createdDateTime", ""), x["name"]))

    def job_catalog(self):
        """Persistent queue/history. No session-local registry or index write race."""
        require_admin()
        pending=self.pending()
        active=[x["name"].removesuffix(".json") for x in pending]
        ids=set(active)
        history=sorted((x for x in self.store._children(self.jobs)
                         if "folder" in x and ID_RE.fullmatch(str(x.get("name","")))
                         and x["name"] not in ids),
                       key=lambda x:(x.get("createdDateTime",""),x["name"]),reverse=True)
        return active+[x["name"] for x in history],set(active)

    def remove_marker(self, entry, ident):
        if entry.get("name") != ident + ".json":
            raise ValueError("Invalid queue marker.")
        # Remove only the exact queue marker, not any source or result files.
        item_id = entry.get("id")
        if not item_id:
            raise RuntimeError("Cannot verify the queue marker item ID.")
        url = self.store._merge_id_url(item_id)
        try:
            with analysis_write():
                od._request("DELETE", url, token=self.store.token(),
                            headers={"If-Match": entry["eTag"]} if entry.get("eTag") else None,
                            tries=0)
        except od.OneDriveError as exc:
            if not od._missing(exc):
                raise


class _Cancel:
    def __init__(self, job):
        self.job, self.requested = job, False

    def is_set(self):
        return self.requested

    def set(self):
        self.job.relay.write(self.job.relay.job_path(self.job.id) + "/cancel.json",
                             {"id": self.job.id, "at": time.time()})
        self.requested = True


def format_submission_time(timestamp,zone_name="UTC"):
    """Display the immutable OneDrive request's original UTC epoch in a chosen zone."""
    from datetime import datetime,timezone
    from zoneinfo import ZoneInfo
    if timestamp is None:return "Unknown"
    try:
        instant=datetime.fromtimestamp(float(timestamp),timezone.utc)
        try:zone=ZoneInfo(zone_name)
        except Exception:zone=timezone.utc
        return instant.astimezone(zone).strftime("%Y-%m-%d %H:%M:%S %Z")
    except (ValueError,TypeError,OverflowError,OSError):
        return "Unknown"


class RemoteJob:
    """Interface shared with AnalysisJob; reads only every 20 s, not every rerun."""
    def __init__(self, relay, ident, signature, label, kind, request=None):
        self.relay, self.id, self.signature, self.label, self.kind = relay, ident, signature, label, kind
        request = request or {}
        self.auto_save = request.get("auto_save") is True
        self.source = request.get("source")
        self.settings = request.get("settings")
        self.tracking_mode = request.get("tracking_mode","detailed")
        self.after_id = request.get("after_id")
        self.quick_fps = request.get("quick_fps")
        self.live_preview = (kind == "outline" and request.get("live_preview") is True)
        try:
            when=float(request["created"])
            self.submitted_at=when if math.isfinite(when) and when>=0 else None
        except (KeyError,TypeError,ValueError,OverflowError):
            self.submitted_at=None
        self.created=self.submitted_at if self.submitted_at is not None else time.time()
        self.cancel = _Cancel(self)
        self._state = {"state": "Queued", "done": 0, "total": 0}
        self._polled = -1e9
        self._poll_error = None

    def snapshot(self):
        now = time.monotonic()
        if now - self._polled >= POLL_SECONDS and self._state["state"] not in TERMINAL:
            self._polled = now
            try:
                state = self.relay.read(self.relay.job_path(self.id) + "/status.json")
                if state and state.get("id") == self.id and state.get("state") in (
                        "Queued", "Downloading", "Processing", "Returning result", "Saving to cell", "Save pending", *TERMINAL):
                    self._state = state
                self._poll_error = None
            except Exception:
                # Temporary Graph failure is not evidence of a failed calculation.
                self._poll_error = "OneDrive status temporarily unavailable; check again shortly."
        state = self._state
        now = time.time()
        elapsed = max(0.0, float(state.get("finished", now)) - self.created)
        return (state["state"], int(state.get("done", 0)), int(state.get("total", 0)),
                elapsed, state.get("eta"), state.get("error") or self._poll_error)

    def telemetry(self):
        """Already-polled status only."""
        return self._state.get("resources",{}),self._state.get("frames_per_s")

    def preview(self):
        """Use the existing polled status only; never fetch another file."""
        if not self.live_preview:
            return None
        item = self._state.get("preview")
        if not isinstance(item, dict):
            return None
        try:
            if (len(_json_bytes(item)) > PREVIEW_MAX_JSON or
                not isinstance(item.get("time_s"), list) or
                not 1 <= len(item["time_s"]) <= PREVIEW_MAX_POINTS or
                any(not isinstance(item.get(k),list) or len(item[k]) != len(item["time_s"])
                    for k in ("measured_pct","estimated_pct","speed_um_s"))):
                return None
            return item
        except (TypeError, ValueError, OverflowError):
            return None

    def shortening_preview(self):
        """Read the chart from the already-polled status; no separate network call."""
        if self.kind != "classic_automatic":
            return None
        item = self._state.get("shortening_preview")
        if not isinstance(item,dict):
            return None
        try:
            t,p = item["time_s"],item["shortening_pct"]
            n,v = item["n_frames"],item["valid_frames"]
            if (not isinstance(t,list) or not isinstance(p,list)
                    or not 1<=len(t)==len(p)<=CLASSIC_PREVIEW_MAX_POINTS
                    or type(n) is not int or type(v) is not int or not 0<=v<=n
                    or len(t)>n or len(_json_bytes(item))>CLASSIC_PREVIEW_MAX_JSON
                    or not all(type(x) in (float,int) and math.isfinite(x) for x in t)
                    or any(b<a for a,b in zip(t,t[1:]))
                    or not all(x is None or (type(x) in (float,int) and math.isfinite(x)) for x in p)):
                return None
            return item
        except (KeyError,TypeError,ValueError,OverflowError):
            return None

    @property
    def result(self):
        if self._state["state"] != "Completed":
            raise RuntimeError("The Mac has not finished this analysis.")
        receipt=self._state.get("saved_item")
        if receipt:
            from afm_auto_archive import item_id
            expected={"cell":self.source["cell"],"kind":"data","item_id":item_id(self.id)}
            if receipt!=expected:
                raise ValueError("Saved result does not match its original job.")
            bundle=unpack_result(self.relay.store.item_file(expected["cell"],"data",expected["item_id"],"full_result.zip"))
            if (bundle.get("meta") or {}).get("source")!=self.source:
                raise ValueError("Saved source does not match the job.")
            return bundle["raw"]
        body = self.relay.store._download(self.relay.job_path(self.id) + "/result.zip")
        return unpack_result(body)


def pack_result(value):
    """Preserve NumPy dtype, shape, tuples and non-finite scientific values."""
    sink = io.BytesIO()
    size = 0
    count = 0
    with zipfile.ZipFile(sink, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        def encode(x):
            nonlocal size, count
            if isinstance(x, np.ndarray):
                if x.dtype.hasobject:
                    raise ValueError("Object-dtype output is not permitted.")
                arr = io.BytesIO()
                np.save(arr, x, allow_pickle=False)
                body = arr.getvalue()
                size += len(body)
                count += 1
                if size > MAX_RESULT or count > 2000:
                    raise ValueError("The job result exceeded its safe size limit.")
                name = f"a{count}.npy"
                archive.writestr(name, body)
                return {"array": name}
            if isinstance(x, np.generic):
                return encode(x.item())
            if isinstance(x, dict):
                return {"dict": [[encode(k), encode(v)] for k, v in x.items()]}
            if isinstance(x, tuple):
                return {"tuple": [encode(v) for v in x]}
            if isinstance(x, list):
                return {"list": [encode(v) for v in x]}
            if isinstance(x, float) and not math.isfinite(x):
                return {"float": "nan" if math.isnan(x) else "inf" if x > 0 else "-inf"}
            if x is None or isinstance(x, (str, int, bool, float)):
                return x
            raise TypeError(f"Unsupported scientific result type: {type(x).__name__}")
        meta = _json_bytes({"protocol": PROTOCOL, "result": encode(value)})
        if size + len(meta) > MAX_RESULT:
            raise ValueError("The job result exceeded its safe size limit.")
        archive.writestr("manifest.json", meta)
    return sink.getvalue()


def unpack_result(body):
    if len(body) > MAX_RESULT:
        raise ValueError("The job result exceeded its safe size limit.")
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        entries = archive.infolist()
        names = [i.filename for i in entries]
        if (len(names) != len(set(names)) or len(names) > 2001
                or sum(i.file_size for i in entries) > MAX_RESULT
                or any(n != "manifest.json" and not re.fullmatch(r"a[1-9][0-9]*\.npy", n) for n in names)):
            raise ValueError("Invalid Mac result archive.")
        data = json.loads(archive.read("manifest.json"))
        if data.get("protocol") != PROTOCOL:
            raise ValueError("The Mac result version is not supported.")
        def decode(x):
            if not isinstance(x, dict):
                if x is None or isinstance(x, (str, int, bool, float)):
                    return x
                raise ValueError("Invalid result value.")
            if len(x) != 1:
                raise ValueError("Invalid result record.")
            tag, value = next(iter(x.items()))
            if tag == "array":
                if value not in names or not re.fullmatch(r"a[1-9][0-9]*\.npy", value):
                    raise ValueError("Invalid array reference.")
                # Never unpickle; numeric arrays only.
                return np.load(io.BytesIO(archive.read(value)), allow_pickle=False)
            if tag == "tuple":
                return tuple(decode(v) for v in value)
            if tag == "list":
                return [decode(v) for v in value]
            if tag == "dict":
                return {decode(k): decode(v) for k, v in value}
            if tag == "float" and value in ("nan", "inf", "-inf"):
                return float(value)
            raise ValueError("Invalid result field.")
        result = decode(data["result"])
        if not isinstance(result, dict):
            raise ValueError("Expected a scientific result dictionary.")
        return result


def make_live_preview(frame, got, frames, statuses, lengths, baseline, fps, sphere, sphere_observed, microns):
    """UI-only recent trace and small JPEG. Never alters the analysis arrays.

    Time and speed here use nominal frame/fps; final exports use the engine's
    validated camera timestamps when available. All gaps remain explicit.
    """
    frames = np.asarray(frames, dtype=np.int64)[-PREVIEW_MAX_POINTS:]
    state = np.asarray(statuses, dtype=np.uint8)[-PREVIEW_MAX_POINTS:]
    length = np.asarray(lengths, dtype=float)[-PREVIEW_MAX_POINTS:]
    if not 1 <= len(frames) == len(state) == len(length) <= PREVIEW_MAX_POINTS:
        raise ValueError("Invalid preview arrays.")
    t = frames / float(fps)
    measured = (state == 1) & np.isfinite(length) & (length > 0)
    estimated = (state == 2) & np.isfinite(length) & (length > 0)
    normalized = np.full(len(frames), np.nan)
    if baseline is not None and np.isfinite(baseline) and baseline > 0:
        normalized = 100 * (float(baseline) - length) / float(baseline)
    speed = np.full(len(frames), np.nan)
    valid = np.flatnonzero(measured)
    if len(valid):
        breaks = np.flatnonzero((np.diff(valid) != 1) | (np.diff(frames[valid]) != 1)) + 1
        for run in np.split(valid, breaks):
            if len(run) >= 2 and np.all(np.diff(t[run]) > 0):
                speed[run] = -np.gradient(length[run], t[run]) * microns
    def number(v):
        return round(float(v), 5) if np.isfinite(v) else None
    def series(a):
        return [number(v) for v in a]
    item = {
        "frame": int(frames[-1]), "sampled_at": time.time(),
        "measurement": int(state[-1]), "match_score": number(got.get("confidence", np.nan)),
        "occluded_fraction": number(got.get("occluded_fraction", np.nan)),
        "sphere_observed": bool(sphere_observed),
        "time_s": series(t), "measured_pct": series(np.where(measured, normalized, np.nan)),
        "estimated_pct": series(np.where(estimated, normalized, np.nan)),
        "speed_um_s": series(speed),
    }
    # Pillow is already installed with Streamlit. Resize before drawing the
    # contour and JPEG-compress; the original frame is never transmitted.
    try:
        from PIL import Image, ImageFilter, ImageDraw
        image = np.asarray(frame)
        h, w = image.shape[:2]
        rgb = Image.fromarray(image[:, :, :3][:, :, ::-1] if image.ndim == 3 else image).convert("RGB")
        scale = min(1., 480/w, 320/h)
        size = (max(1, round(w*scale)), max(1, round(h*scale)))
        rgb = rgb.resize(size, Image.Resampling.LANCZOS)
        if got.get("mask") is not None:
            mask = Image.fromarray(np.asarray(got["mask"], dtype=np.uint8)*255).resize(size, Image.Resampling.NEAREST)
            edge = (np.asarray(mask)>0) & (np.asarray(mask.filter(ImageFilter.MinFilter(3)))==0)
            hidden = np.zeros(edge.shape, dtype=bool)
            if got.get("hidden") is not None:
                hidden_img = Image.fromarray(np.asarray(got["hidden"], dtype=np.uint8)*255).resize(size, Image.Resampling.NEAREST)
                hidden = np.asarray(hidden_img.filter(ImageFilter.MaxFilter(5)))>0
            pixels = np.array(rgb)
            pixels[edge & ~hidden] = (40, 235, 126)
            pixels[edge & hidden] = (255, 151, 30)
            rgb = Image.fromarray(pixels)
        draw = ImageDraw.Draw(rgb)
        x,y,r = (float(v)*scale for v in sphere)
        if all(math.isfinite(v) for v in (x,y,r)) and r>0:
            draw.ellipse((x-r,y-r,x+r,y+r), outline=(255, 220, 70) if sphere_observed else (166,166,166), width=2)
        geometry = got.get("geometry")
        if geometry is not None:
            ends = np.asarray(geometry["ends"],float)*scale
            if ends.shape==(2,2) and np.isfinite(ends).all():
                draw.line(tuple(map(tuple,ends)),fill=(85,205,255) if state[-1]==1 else (255,151,30),width=1)
        for quality in (62, 45, 30):
            out=io.BytesIO()
            rgb.save(out,format="JPEG",quality=quality)
            if out.tell() <= PREVIEW_MAX_JPEG:
                item["jpeg"] = base64.b64encode(out.getvalue()).decode("ascii")
                break
    except Exception:
        # Numeric progress is valuable even without an encodable thumbnail.
        pass
    if len(_json_bytes(item)) > PREVIEW_MAX_JSON:
        item.pop("jpeg", None)
    if len(_json_bytes(item)) > PREVIEW_MAX_JSON:
        raise ValueError("Preview exceeds the telemetry limit.")
    return item


def compute(kind, video_path, settings, progress, preview=None, quick_fps=None, parallelism=1, shortening_callback=None, frame_buffer_mib=384):
    """Only these fixed calls can be executed by the worker."""
    import cell_tracking as ct
    if kind == "outline":
        from outline_tracking import analyze
        allowed = {"start_frame", "end_frame", "cell_outline", "probe_circle", "probe_diameter_um"}
        if not isinstance(settings, dict) or set(settings) != allowed:
            raise ValueError("Invalid whole-cell outline settings.")
        options={}
        if preview is not None:
            options["preview_callback"]=preview
        if quick_fps is not None:
            options["quick_fps"]=quick_fps
        if parallelism>1:
            options["parallelism"]=parallelism
        return analyze(video_path, progress_callback=progress, **settings, **options)
    if kind == "classic_automatic":
        from classic_auto_analysis import AutoCellAnalysis
        allowed = {"start_frame", "end_frame", "um_per_px", "probe_diameter_um",
                   "hint_xy", "probe_hint", "cell_outline"}
        if (not isinstance(settings,dict) or set(settings) not in (allowed, allowed|{"adaptive_tracking"},allowed|{"adaptive_tracking","standard_tracking"},allowed|{"adaptive_tracking","standard_tracking","box_params"})
                or ("standard_tracking" in settings and (settings["standard_tracking"] is not True or settings.get("adaptive_tracking") is not True))
                or ("adaptive_tracking" in settings and type(settings["adaptive_tracking"]) is not bool)):
            raise ValueError("Invalid Cell Tracking settings.")
        options = {}
        if shortening_callback is not None:
            options["shortening_callback"] = shortening_callback
        if parallelism > 1:
            options["parallelism"] = parallelism
            options["frame_buffer_mib"] = frame_buffer_mib
        return AutoCellAnalysis.analyze(video_path, progress_callback=progress, **settings, **options)
    if kind == "automatic":
        from auto_analysis import AutoCellAnalysis
        allowed = {"start_frame", "end_frame", "um_per_px", "probe_diameter_um",
                   "hint_xy", "probe_hint", "cell_outline", "under_probe"}
        if not isinstance(settings, dict) or set(settings) != allowed:
            raise ValueError("Invalid automatic-analysis settings.")
        return AutoCellAnalysis.analyze(video_path, progress_callback=progress, **settings)
    if kind != "tracking":
        raise ValueError("Unknown job type.")
    required = {"seeds", "markers", "start_frame", "end_frame", "area_anchored", "corrections",
                "radius", "contrast", "window_size", "gentle", "anchor", "axis_source"}
    if not isinstance(settings, dict) or set(settings) != required:
        raise ValueError("Invalid tracking settings.")
    seeds = np.asarray(settings["seeds"], dtype=np.float32)
    markers = np.asarray(settings["markers"], dtype=np.float64)
    if seeds.shape != (4, 2) or markers.shape != (4, 2) or not np.isfinite(seeds).all() or not np.isfinite(markers).all():
        raise ValueError("Four valid cell markers are required.")
    start, end = int(settings["start_frame"]), int(settings["end_frame"])
    radius, contrast = int(settings["radius"]), float(settings["contrast"])
    if start < 0 or end < start or not 1 <= radius <= 250 or not 0 < contrast <= 50:
        raise ValueError("Tracking range or parameters are invalid.")
    corrections = settings["corrections"]
    if corrections:
        anchors = {start: seeds}
        for f, p in corrections.items():
            f, p = int(f), np.asarray(p, dtype=np.float64)
            if not start < f <= end or p.shape != (4, 2) or not np.isfinite(p).all():
                raise ValueError("Invalid correction point.")
            anchors[f] = p
        found = ct.track_points_corrected(video_path, anchors, end_frame=end,
                                          radius=radius, contrast=contrast, progress=progress)
    elif settings["area_anchored"]:
        found = ct.track_points_ref(video_path, seeds, start_frame=start, end_frame=end,
                                    radius=radius, contrast=contrast, progress=progress)
    else:
        found = ct.track_points(video_path, seeds, start_frame=start, end_frame=end,
                                window_size=int(settings["window_size"]), contrast=contrast,
                                gentle=bool(settings["gentle"]), anchor=bool(settings["anchor"]),
                                progress=progress)
    pair = max(((a, b) for a in range(4) for b in range(a + 1, 4)),
               key=lambda ij: np.linalg.norm(markers[ij[0]] - markers[ij[1]]))
    found["long_axis_pair"] = pair
    found["axis_source"] = str(settings["axis_source"])
    return found
