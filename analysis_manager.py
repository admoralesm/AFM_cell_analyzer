"""Session-owned background automatic analysis; no Streamlit calls in workers."""
import copy
import os
import shutil
import tempfile
import threading
import time

_SLOT = threading.BoundedSemaphore(1)

class AnalysisJob:
    def __init__(self, analyze, path, signature, kwargs, label):
        self.signature, self.label = signature, label
        self.started = time.monotonic()
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.done = self.total = 0
        self.first = None
        self.status = 'Preparing video'
        self.result = self.error = self.finished = None
        if not _SLOT.acquire(blocking=False):
            raise RuntimeError('Another background analysis is running. Try again when it finishes.')
        try:
            self.folder = tempfile.mkdtemp(prefix='afm-job-')
            target = os.path.join(self.folder, 'video' + os.path.splitext(path)[1])
            # Independent file lifetime, even when the user switches videos.
            shutil.copyfile(path, target)
            args = copy.deepcopy(kwargs)
            threading.Thread(target=self._run, args=(analyze, target, args), daemon=True).start()
        except BaseException:
            shutil.rmtree(getattr(self, 'folder', ''), ignore_errors=True)
            _SLOT.release()
            raise

    def _tick(self, done, total):
        with self.lock:
            if self.first is None:
                self.first = time.monotonic(), done
            self.done, self.total = done, total
            self.status = 'Final calculations' if done >= total else 'Processing frames'
        return self.cancel.is_set()

    def _run(self, analyze, path, kwargs):
        result = error = None
        try:
            if not self.cancel.is_set():
                result = analyze(path, progress_callback=self._tick, **kwargs)
        except Exception as exc:
            error = str(exc)
        finally:
            shutil.rmtree(self.folder, ignore_errors=True)
            with self.lock:
                self.error = error
                self.result = None if self.cancel.is_set() else result
                self.status = ('Cancelled' if self.cancel.is_set() else 'Failed' if error or result is None else 'Completed')
                self.finished = time.monotonic()
            _SLOT.release()

    def snapshot(self):
        with self.lock:
            now = self.finished or time.monotonic()
            eta = None
            if self.first and self.finished is None and self.total > self.done:
                t, n = self.first
                if self.done > n and now-t >= 2:
                    eta = (now-t)*(self.total-self.done)/(self.done-n)
            return self.status, self.done, self.total, now-self.started, eta, self.error
