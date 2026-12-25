"""Run one AFM Mac processing worker from the private local application folder."""
from __future__ import annotations

import os
# Parallelism is allocated by our video pipeline, not multiplied by BLAS
# thread pools inside small matrix-vector products. Must precede NumPy import.
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
from pathlib import Path
import threading
import time
import tomllib
import tempfile
import afm_auto_archive as archive

import onedrive_store as od
from afm_request_manager import MANAGER
import remote_processing as rp
from afm_mac_runtime import MODES, Resources, SerializedStore, VideoCache


class WorkerStopped(Exception):
    pass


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
    def __init__(self, relay, mode="balanced", resources=None, cache=None, spool_dir=None):
        self.relay = relay
        if not isinstance(relay.store, SerializedStore):
            relay.store = SerializedStore(relay.store)
        self.engine = rp.engine_version()
        self.last_heartbeat = -1e9
        self._heartbeat_lock = threading.RLock()
        self.resources = resources or Resources(mode)
        self.cache = cache or VideoCache()
        self.stop_event = threading.Event()
        self.active_jobs=0
        self._settings_checked=-1e9
        self._temp_spool = tempfile.TemporaryDirectory(prefix="afm-spool-") if spool_dir is None else None
        self.spool_dir = Path(spool_dir or self._temp_spool.name)

    def refresh_settings(self,force=False):
        # Configuration is read at most once/minute while idle and once
        # immediately before a new job. Never change a running analysis.
        if self.active_jobs:
            return False
        now=time.monotonic()
        if not force and now-self._settings_checked<rp.SETTINGS_POLL_SECONDS:
            return False
        self._settings_checked=now
        try:
            policy=self.relay.worker_settings()
            changed=self.resources.configure(policy)
            if changed:
                info=self.resources.snapshot()
                log(f"Mac capacity: {self.resources.mode.title()} · "
                    f"{info['fft_threads_per_job']} calculation workers · "
                    f"{info['frame_buffer_mib']} MiB frame budget (next video).")
            return changed
        except Exception as exc:
            log(f"Capacity settings unchanged: {type(exc).__name__}: {str(exc)[:150]}")
            return False

    def heartbeat(self, state, force=False):
        with self._heartbeat_lock:
            now = time.monotonic()
            if force or now-self.last_heartbeat>=rp.HEARTBEAT_SECONDS:
                if self.active_jobs and state!="Stopped":
                    state=f"Processing {self.active_jobs} job(s)"
                self.relay.write(self.relay.root + "/worker.json",
                                 {"protocol":rp.PROTOCOL,"engine":self.engine,"at":time.time(),
                                  "state":state,"resources":self.resource_status()})
                self.last_heartbeat=now

    def resource_status(self):
        data=self.resources.snapshot()
        data["active_jobs"]=self.active_jobs
        data["admitted_slots"]=self.resources.slots(data)
        return data

    def request_for(self,entry):
        return self.relay.read(self.relay.inbox + "/" + entry["name"])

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

    def process(self, entry, request=None):
        ident = entry["name"].removesuffix(".json")
        job_path = self.relay.job_path(ident)
        status_path = job_path + "/status.json"
        spool=self.spool_dir / (archive.item_id(ident)+".zip")
        old = self.relay.read(status_path)
        if old and old.get("id") == ident and old.get("state") in rp.TERMINAL:
            self.relay.remove_marker(entry, ident)
            spool.unlink(missing_ok=True)
            return
        started = time.time()
        done = total = 0
        cancelled = False
        first_tick = None
        progress_lock = threading.Lock()
        monitor_stop = threading.Event()
        monitor_wake = threading.Event()
        last_advance = time.monotonic()
        history = []
        monitor = None
        latest_preview = None
        latest_shortening = None
        last_preview = -1e9
        input_started=None
        download_s=None
        compute_s=None
        returning_started=None
        job_capacity=None
        saved_item=None
        saving=False

        def observe_preview(*args):
            nonlocal latest_preview, last_preview
            now = time.monotonic()
            # No extra reads or writes. Generate a preview at most every
            # 30 seconds for the next regular progress publication.
            if now-last_preview < rp.PREVIEW_SECONDS or MANAGER.remaining()>0:
                return
            last_preview = now
            try:
                latest_preview = rp.make_live_preview(*args)
            except Exception:
                # Optional telemetry must never interrupt the scientific job.
                pass

        def observe_shortening(t, pct):
            nonlocal latest_shortening
            try:
                from classic_auto_analysis import make_shortening_preview
                item = make_shortening_preview(t,pct)
                if len(rp._json_bytes(item)) <= rp.CLASSIC_PREVIEW_MAX_JSON:
                    with progress_lock:
                        latest_shortening = item
                    # Wake the status publisher now, rather than waiting for
                    # the next 20-second heartbeat. No network on compute thread.
                    monitor_wake.set()
            except Exception as exc:
                log(f"Shortening display preview unavailable: {exc}")

        def status(state, error=None, final=False):
            # Snapshot local counters once. No network access under the lock.
            now=time.monotonic()
            with progress_lock:
                n, target, first, advance, preview, shortening = done,total,first_tick,last_advance,latest_preview,latest_shortening
            elapsed = time.time() - started
            eta = rate = None
            if first and n > first[1]:
                rate=(n-first[1])/max(.001,now-first[0])
                if state=="Processing" and target>n and rate>0:
                    eta=(target-n)/rate
            data={"id":ident,"state":state,"done":n,"total":target,
                  "elapsed":elapsed,"eta":eta,"at":time.time(),
                  "engine":self.engine,"seconds_since_progress":round(max(0.,now-advance),1)}
            if state=="Processing" and preview is not None:
                data["preview"]=preview
            if shortening is not None and state in ("Processing","Returning result","Saving to cell","Save pending","Completed"):
                data["shortening_preview"] = shortening
            if download_s is not None:
                data["input_s"]=round(download_s,1)
            if compute_s is not None:
                data["compute_s"]=round(compute_s,1)
            if returning_started is not None and final:
                data["return_s"]=round(now-returning_started,1)
            if state in ("Downloading","Processing","Returning result","Saving to cell","Save pending") or final:
                resources=self.resource_status()
                if job_capacity is not None:
                    resources.update(job_capacity)
                data["resources"]=resources
                if rate is not None:
                    data["frames_per_s"]=round(rate,2)
                if target>0:
                    # Every sample uses the same existing small status file.
                    # Keep the start plus the last 119 samples, no history reads.
                    previous=history[-1] if history else None
                    point={"elapsed":round(elapsed,1),"done":n,"total":target,
                           "cpu_total_pct":resources.get("cpu_total_pct"),
                           "rss_mib":resources.get("rss_mib")}
                    if previous and point["elapsed"]>previous["elapsed"]:
                        point["rate"]=round(max(0,n-previous["done"])/(point["elapsed"]-previous["elapsed"]),2)
                    else:
                        point["rate"]=None
                    if not previous or point["elapsed"]>previous["elapsed"]:
                        history.append(point)
                    elif n!=previous["done"]:
                        # On very short jobs preserve the actual final count.
                        point["rate"]=previous["rate"]
                        history[-1]=point
                    if len(history)>rp.HISTORY_LIMIT:
                        del history[1:len(history)-rp.HISTORY_LIMIT+1]
                    data["history"]=list(history)
            if saved_item is not None:
                data["saved_item"]=saved_item
            if error:
                data["error"] = str(error)[:700]
            if final:
                data["finished"] = time.time()
                return self._retry_publish(lambda: self.relay.write(status_path, data))
            self.relay.write(status_path, data)
            if state=="Processing" and target:
                log(f"Job {ident[:8]}: {n:,}/{target:,} ({100*n/target:.1f}%)"
                    + (f" · {rate:.1f}/s" if rate is not None else "")
                    + (f" · ETA {eta/60:.1f} min" if eta is not None else ""))

        def check_cancel():
            data = self.relay.read(job_path + "/cancel.json")
            return bool(data and data.get("id") == ident)

        def progress(n, n_total):
            nonlocal done,total,first_tick,last_advance
            if self.stop_event.is_set():
                raise WorkerStopped()
            now=time.monotonic()
            with progress_lock:
                if int(n)>done:
                    last_advance=now
                done,total=int(n),int(n_total)
                if first_tick is None:
                    first_tick=(now,done)
                    monitor_wake.set()
                return cancelled

        def monitor_progress():
            nonlocal cancelled
            # Network waits must not interrupt decoding or contour tracking.
            # One monitor per job; it writes at most once per previous cadence.
            monitor_wake.wait(rp.POLL_SECONDS)
            while not monitor_stop.is_set():
                monitor_wake.clear()
                try:
                    if MANAGER.remaining()<=0:
                        if check_cancel():
                            with progress_lock:
                                cancelled=True
                            break
                        status("Processing")
                        self.heartbeat("Processing")
                except Exception:
                    # OneDrive may be briefly unavailable; local computation
                    # continues. Age of last publication is visible in the UI.
                    pass
                monitor_wake.wait(rp.POLL_SECONDS)
                if monitor_stop.is_set():
                    break

        def stop_monitor():
            monitor_stop.set()
            monitor_wake.set()
            if monitor is not None:
                monitor.join()

        try:
            if request is None:
                request=self.request_for(entry)
            if not request or request.get("id") != ident or request.get("protocol") != rp.PROTOCOL:
                raise ValueError("Invalid processing request.")
            if request.get("engine") not in ({self.engine} | rp.PREVIOUS_ENGINES):
                raise ValueError("The Mac and website have different analysis files. Update both copies together.")
            source = request["source"]
            rp._source_valid(source)
            autosave=request.get("kind")=="classic_automatic" and request.get("auto_save") is True
            if autosave and spool.exists():
                saving=True
                result, checkpoint_engine, job_capacity=archive.read_checkpoint(spool,request)
                done=total=len(result.get("t",[]))
                if "t" in result and "length_pct" in result:
                    observe_shortening(result["t"],result["length_pct"])
                status("Saving to cell")
                saved_item=archive.save_archive(self.relay.store,request,result,
                              checkpoint_engine,job_capacity)
                status("Completed",final=True)
                self.relay.remove_marker(entry,ident)
                spool.unlink(missing_ok=True)
                log(f"Job {ident[:8]}: saved to {source['cell']}.")
                return
            cancelled = check_cancel()
            if not cancelled:
                input_started=time.monotonic()
                status("Downloading")
                self.heartbeat("Downloading")
                log(f"Job {ident[:8]}: {request['kind']} · {source['cell']} / {source['name']}")
                def load_video():
                    try:
                        return self.relay.store.cell_file(source["cell"],source["name"],source["folder"])
                    except od.OneDriveError as exc:
                        if od._missing(exc):
                            raise ValueError("The original cell video is unavailable. Open it again from the correct cell and retry.") from exc
                        raise
                with self.cache.borrow(source,load_video) as video:
                    download_s=time.monotonic()-input_started
                    if self.stop_event.is_set():
                        raise WorkerStopped()
                    cancelled=check_cancel()
                    if not cancelled:
                        sample=self.resource_status()
                        job_capacity={k:sample[k] for k in ("fft_threads_per_job","frame_buffer_mib","capacity_note","mode","config_revision") if k in sample}
                        status("Processing")
                        options={}
                        if request["kind"]=="outline":
                            mode=request.get("tracking_mode","detailed")
                            if mode not in ("quick","detailed"):
                                raise ValueError("Invalid Cell Tracking mode.")
                            if mode=="quick":
                                options["quick_fps"]=float(request.get("quick_fps",20.))
                            if request.get("live_preview") is True:
                                options["preview"]=observe_preview
                        parallelism=int(job_capacity.get("fft_threads_per_job",1))
                        if request["kind"] in ("outline","classic_automatic") and parallelism>1:
                            options["parallelism"]=parallelism
                        if request["kind"]=="classic_automatic":
                            options["shortening_callback"]=observe_shortening
                            if parallelism>1:
                                options["frame_buffer_mib"]=int(job_capacity.get("frame_buffer_mib",384))
                        from scipy import fft
                        compute_started=time.monotonic()
                        monitor=threading.Thread(target=monitor_progress,name="afm-status-"+ident[:8],daemon=True)
                        monitor.start()
                        try:
                            with fft.set_workers(1):
                                result=rp.compute(request["kind"],str(video),request["settings"],progress,**options)
                                if request["kind"]=="classic_automatic" and isinstance(result,dict):
                                    if latest_shortening is None and "t" in result and "length_pct" in result:
                                        observe_shortening(result["t"],result["length_pct"])
                                    if not cancelled and not self.stop_event.is_set():
                                        try:
                                            from classic_auto_analysis import prepare_default_speed_cache
                                            prepare_default_speed_cache(result)
                                        except Exception as exc:
                                            log(f"Optional speed cache skipped: {exc}")
                            compute_s=time.monotonic()-compute_started
                        finally:
                            # Join before publishing result/terminal status so
                            # a delayed progress update cannot overwrite it.
                            stop_monitor()
                        # A completed automatic result is checkpointed before
                        # any further network access. Cancellation observed
                        # during measurement still stops the job.
                        if not autosave:
                            cancelled=cancelled or self._retry_publish(check_cancel)
                        if not cancelled:
                            if result is None:
                                raise RuntimeError("The analysis did not produce a result.")
                            result.pop("video_path",None)
                            if autosave:
                                # Checkpoint before any network writes. Keep it until
                                # the immutable result and terminal receipt are durable.
                                saving=True
                                archive.checkpoint(self.spool_dir,ident,result,request,self.engine,job_capacity or {})
                                returning_started=time.monotonic()
                                status("Saving to cell")
                                saved_item=archive.save_archive(self.relay.store,request,result,self.engine,job_capacity or {})
                                status("Completed",final=True)
                                self.relay.remove_marker(entry,ident)
                                spool.unlink(missing_ok=True)
                                log(f"Job {ident[:8]}: saved to {source['cell']}.")
                                return
                            returning_started=time.monotonic()
                            self._retry_publish(lambda:status("Returning result"))
                            try:
                                payload=rp.pack_result(result)
                            except ValueError:
                                # Optional speed cache cannot cause a previously
                                # valid large video to exceed the relay limit.
                                if "_afm_speed_cache" not in result:
                                    raise
                                result.pop("_afm_speed_cache",None)
                                payload=rp.pack_result(result)
                            del result
                            self._retry_publish(lambda:self.relay.store.upload(job_path,"result.zip",payload))
                            # The tracker reports actual processed samples.
                            # Do not fabricate completion counters.
                            del payload
            status("Cancelled" if cancelled else "Completed", final=True)
            log(f"Job {ident[:8]}: {'Cancelled' if cancelled else 'Completed'}.")
        except WorkerStopped:
            log(f"Job {ident[:8]} paused by worker shutdown. It remains queued for restart from the beginning.")
            return
        except KeyboardInterrupt:
            # Keep the request so restarting the worker can redo it.
            raise
        except Exception as exc:
            # Infrastructure failures should keep the request queued for
            # retry rather than misreport a scientific failure.
            if saving:
                log(f"Job {ident[:8]} save pending: {exc}")
                try:
                    status("Save pending",error=exc)
                except Exception:
                    pass
                # Retain inbox marker and checkpoint; retry after normal poll.
                return
            if isinstance(exc, od.OneDriveError):
                raise
            status("Failed", error=exc, final=True)
            log(f"Job {ident[:8]} failed: {type(exc).__name__}: {exc}")
        self.relay.remove_marker(entry, ident)

    @staticmethod
    def ready_entries(pending,metadata,active):
        """Quick jobs first; paired full analysis waits for its Quick marker."""
        pending_ids={entry["name"].removesuffix(".json") for entry in pending}
        ready=[]
        for entry in pending:
            ident=entry["name"].removesuffix(".json")
            if ident in active or ident not in metadata:
                continue
            request=metadata[ident] or {}
            dependency=request.get("after_id")
            if isinstance(dependency,str) and dependency!=ident and dependency in (pending_ids|set(active)):
                continue
            priority=0 if request.get("tracking_mode")=="quick" else 1 if request.get("priority") is True else 2
            ready.append((priority,str(entry.get("createdDateTime","")),entry["name"],entry))
        return [row[-1] for row in sorted(ready,key=lambda row:row[:3])]

    def run(self, once=False):
        self.relay.ensure()
        self.refresh_settings(force=True)
        log(f"Mac processing server connected. {self.resources.mode.title()} mode; up to {self.resources.limit} job(s). Leave this Terminal open.")
        if once:
            self.heartbeat("Ready",force=True)
            pending=self.relay.pending()
            if pending:
                self.process(pending[0])
            return
        active={}
        metadata={}
        retry_after={}
        pool=ThreadPoolExecutor(max_workers=self.resources.limit,thread_name_prefix="afm-job")
        try:
            while not self.stop_event.is_set():
                for ident,future in list(active.items()):
                    if future.done():
                        active.pop(ident)
                        metadata.pop(ident,None)
                        try:
                            future.result()
                            retry_after[ident]=time.monotonic()+120
                        except Exception as exc:
                            log(f"Queue task paused: {type(exc).__name__}: {exc}")
                self.active_jobs=len(active)
                try:
                    changed=self.refresh_settings() if not active else False
                    self.heartbeat("Ready" if not active else "Processing",force=changed)
                    pending=self.relay.pending()
                    ids={e["name"].removesuffix(".json") for e in pending}
                    retry_after={k:v for k,v in retry_after.items() if k in ids}
                    for key in list(metadata):
                        if key not in ids and key not in active:
                            metadata.pop(key,None)
                    slots=self.resources.slots()
                    if len(active)<slots:
                        # Read each new inbox request at most once. Limit the
                        # number of new metadata reads per polling interval.
                        new_count=0
                        for entry in pending:
                            ident=entry["name"].removesuffix(".json")
                            if ident not in metadata and ident not in active:
                                metadata[ident]=self.request_for(entry)
                                new_count+=1
                                if new_count>=4:
                                    break
                        ready=[e for e in self.ready_entries(pending,metadata,active) if time.monotonic()>=retry_after.get(e["name"].removesuffix(".json"),0)]
                        if any((metadata.get(k) or {}).get("tracking_mode")=="quick" for k in active) or any(
                            (metadata.get(e["name"].removesuffix(".json")) or {}).get("tracking_mode")=="quick" for e in ready):
                            ready=[e for e in ready if (metadata.get(e["name"].removesuffix(".json")) or {}).get("tracking_mode")=="quick"]
                        if ready and not active and time.monotonic()-self._settings_checked>2:
                            if self.refresh_settings(force=True):
                                self.heartbeat("Ready",force=True)
                        for entry in ready:
                            if len(active)>=slots:
                                break
                            ident=entry["name"].removesuffix(".json")
                            self.active_jobs=len(active)+1
                            active[ident]=pool.submit(self.process,entry,metadata[ident])
                    self.stop_event.wait(max(rp.POLL_SECONDS,MANAGER.remaining()))
                except Exception as exc:
                    log(f"Queue paused: {type(exc).__name__}: {exc}")
                    self.stop_event.wait(max(rp.POLL_SECONDS,MANAGER.remaining()))
        finally:
            self.stop_event.set()
            pool.shutdown(wait=True,cancel_futures=True)
            self.active_jobs=0


def main():
    parser = argparse.ArgumentParser(description="AFM dedicated Mac processing server")
    parser.add_argument("--secrets", default=".streamlit/secrets.toml")
    parser.add_argument("--once", action="store_true", help="Process one queued job, then stop (testing)")
    parser.add_argument("--mode", choices=tuple(MODES), default=os.environ.get("AFM_WORKER_MODE","balanced"),
                        help="Local capacity; override with AFM_WORKER_MODE or --mode.")
    args = parser.parse_args()
    # Do not run two workers from the same installation.
    lock = Path(args.secrets).resolve().parent / ".afm-worker.lock"
    with open(lock, "a") as hold:
        try:
            fcntl.flock(hold, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A worker is already running from this AFM installation.")
        worker = Worker(rp.Relay(connect(args.secrets)),mode=args.mode,
                        spool_dir=Path(args.secrets).resolve().parent/".afm-result-spool")
        try:
            import cv2
            cv2.setNumThreads(1)  # Avoid oversubscription with our frame/FFT workers.
        except Exception:
            pass
        try:
            worker.run(once=args.once)
        except KeyboardInterrupt:
            log("Stopping Mac worker. Unfinished jobs remain in the queue.")
        finally:
            try:
                worker.heartbeat("Stopped", force=True)
            except Exception:
                pass
            worker.cache.close()


if __name__ == "__main__":
    main()
