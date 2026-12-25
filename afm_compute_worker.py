"""Run one AFM Mac processing worker from the private local application folder."""
from __future__ import annotations

import os
# Stable, modest threading for a laptop; no Streamlit import here.
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(key, "2")

import argparse
import fcntl
import hashlib
from pathlib import Path
import tempfile
import time
import tomllib

import onedrive_store as od
from afm_request_manager import MANAGER
import remote_processing as rp


def connect(secrets_path):
    with open(secrets_path, "rb") as f:
        config = tomllib.load(f).get("onedrive", {})
    if not config.get("client_id") or not (config.get("refresh_token") or config.get("client_secret")):
        raise RuntimeError("Set up your existing [onedrive] secrets locally before starting the worker.")
    return od.OneDriveStore(
        client_id=config.get("client_id"), client_secret=config.get("client_secret"),
        account=config.get("account", od.DEFAULT_ACCOUNT), tenant=config.get("tenant"),
        refresh_token=config.get("refresh_token"), drive_id=config.get("drive_id"),
        root_folder=config.get("root_folder", "AFM cells"))


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


class Worker:
    def __init__(self, relay):
        self.relay = relay
        self.engine = rp.engine_version()
        self.last_heartbeat = -1e9

    def heartbeat(self, state, force=False):
        now = time.monotonic()
        if force or now - self.last_heartbeat >= rp.HEARTBEAT_SECONDS:
            self.relay.write(self.relay.root + "/worker.json",
                             {"protocol": rp.PROTOCOL, "engine": self.engine,
                              "at": time.time(), "state": state})
            self.last_heartbeat = now

    def _retry_publish(self, action):
        # Preserve the computed result while OneDrive recovers. Do not
        # repeatedly hammer a drive which has sent Retry-After.
        for i in range(8):
            try:
                return action()
            except od.OneDriveError:
                if i == 7:
                    raise
                wait = max(5.0, MANAGER.remaining(), min(60.0, 2.0 ** i))
                log(f"OneDrive temporarily unavailable while publishing; waiting {wait:.0f}s.")
                time.sleep(wait)

    def process(self, entry):
        ident = entry["name"].removesuffix(".json")
        job_path = self.relay.job_path(ident)
        status_path = job_path + "/status.json"
        old = self.relay.read(status_path)
        if old and old.get("id") == ident and old.get("state") in rp.TERMINAL:
            self.relay.remove_marker(entry, ident)
            return
        started = time.time()
        done = total = 0
        cancelled = False
        last_poll = -1e9
        first_tick = None
        latest_preview = None
        last_preview = -1e9

        def observe_preview(*args):
            nonlocal latest_preview, last_preview
            now = time.monotonic()
            # No extra reads or writes. Generate a preview only on a regular
            # progress publication tick, at most every 30 seconds.
            if now-last_poll < rp.POLL_SECONDS or now-last_preview < rp.PREVIEW_SECONDS or MANAGER.remaining()>0:
                return
            last_preview = now
            try:
                latest_preview = rp.make_live_preview(*args)
            except Exception:
                # Optional telemetry must never interrupt the scientific job.
                pass

        def status(state, error=None, final=False):
            elapsed = time.time() - started
            eta = None
            if state == "Processing" and first_tick and done > first_tick[1] and total > done:
                eta = (time.monotonic() - first_tick[0]) * (total - done) / (done - first_tick[1])
            data = {"id": ident, "state": state, "done": done, "total": total,
                    "elapsed": elapsed, "eta": eta, "at": time.time()}
            if state == "Processing" and latest_preview is not None:
                data["preview"] = latest_preview
            if error:
                data["error"] = str(error)[:700]
            if final:
                data["finished"] = time.time()
                return self._retry_publish(lambda: self.relay.write(status_path, data))
            self.relay.write(status_path, data)

        def check_cancel():
            data = self.relay.read(job_path + "/cancel.json")
            return bool(data and data.get("id") == ident)

        def progress(n, n_total):
            nonlocal done, total, cancelled, last_poll, first_tick
            done, total = int(n), int(n_total)
            now = time.monotonic()
            if first_tick is None:
                first_tick = (now, done)
            if now - last_poll >= rp.POLL_SECONDS:
                last_poll = now
                try:
                    cancelled = check_cancel()
                    if not cancelled:
                        status("Processing")
                    self.heartbeat("Processing")
                except Exception:
                    # A temporary status-write failure must not stop analysis.
                    pass
            return cancelled

        try:
            request = self.relay.read(self.relay.inbox + "/" + entry["name"])
            if not request or request.get("id") != ident or request.get("protocol") != rp.PROTOCOL:
                raise ValueError("Invalid processing request.")
            if request.get("engine") != self.engine:
                raise ValueError("The Mac and website have different analysis files. Update both copies together.")
            source = request["source"]
            rp._source_valid(source)
            cancelled = check_cancel()
            if not cancelled:
                status("Downloading")
                self.heartbeat("Downloading")
                log(f"Job {ident[:8]}: {request['kind']} · {source['cell']} / {source['name']}")
                try:
                    raw = self.relay.store.cell_file(source["cell"], source["name"], source["folder"])
                except od.OneDriveError as exc:
                    if od._missing(exc):
                        raise ValueError("The original cell video is unavailable. Open it again from the correct cell and retry.") from exc
                    raise
                if len(raw) != source["size"] or hashlib.sha256(raw).hexdigest() != source["sha256"]:
                    raise ValueError("The OneDrive video no longer matches the reference opened on the website. Reopen it and retry.")
                with tempfile.TemporaryDirectory(prefix="afm-worker-") as temp:
                    video = Path(temp) / ("input" + Path(source["name"]).suffix.lower())
                    video.write_bytes(raw)
                    del raw
                    cancelled = check_cancel()
                    if not cancelled:
                        status("Processing")
                        if request["kind"] == "outline" and request.get("live_preview") is True:
                            result = rp.compute(request["kind"], str(video), request["settings"], progress, preview=observe_preview)
                        else:
                            result = rp.compute(request["kind"], str(video), request["settings"], progress)
                        cancelled = cancelled or check_cancel()
                        if not cancelled:
                            if result is None:
                                raise RuntimeError("The analysis did not produce a result.")
                            # The receiving app supplies its own local preview path.
                            result.pop("video_path", None)
                            payload = rp.pack_result(result)
                            del result
                            status("Returning result")
                            self._retry_publish(lambda: self.relay.store.upload(job_path, "result.zip", payload))
                            done = max(done, total)
                            del payload
            status("Cancelled" if cancelled else "Completed", final=True)
            log(f"Job {ident[:8]}: {'Cancelled' if cancelled else 'Completed'}.")
        except KeyboardInterrupt:
            # Keep the request so restarting the worker can redo it.
            raise
        except Exception as exc:
            # Infrastructure failures should keep the request queued for
            # retry rather than misreport a scientific failure.
            if isinstance(exc, od.OneDriveError):
                raise
            status("Failed", error=exc, final=True)
            log(f"Job {ident[:8]} failed: {type(exc).__name__}: {exc}")
        self.relay.remove_marker(entry, ident)

    def run(self, once=False):
        self.relay.ensure()
        log("Mac processing server connected. Leave this Terminal open.")
        while True:
            try:
                self.heartbeat("Ready")
                pending = self.relay.pending()
                if pending:
                    self.process(pending[0])
                if once:
                    return
                if not pending:
                    time.sleep(rp.POLL_SECONDS)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                # Never print secrets; Graph exception messages and plain
                # errors are enough to identify configuration problems.
                log(f"Queue paused: {type(exc).__name__}: {exc}")
                if once:
                    raise
                time.sleep(max(rp.POLL_SECONDS, MANAGER.remaining()))


def main():
    parser = argparse.ArgumentParser(description="AFM dedicated Mac processing server")
    parser.add_argument("--secrets", default=".streamlit/secrets.toml")
    parser.add_argument("--once", action="store_true", help="Process one queued job, then stop (testing)")
    args = parser.parse_args()
    # Do not run two workers from the same installation.
    lock = Path(args.secrets).resolve().parent / ".afm-worker.lock"
    with open(lock, "a") as hold:
        try:
            fcntl.flock(hold, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A worker is already running from this AFM installation.")
        worker = Worker(rp.Relay(connect(args.secrets)))
        try:
            worker.run(once=args.once)
        except KeyboardInterrupt:
            log("Stopping Mac worker. Unfinished jobs remain in the queue.")
        finally:
            try:
                worker.heartbeat("Stopped", force=True)
            except Exception:
                pass


if __name__ == "__main__":
    main()
