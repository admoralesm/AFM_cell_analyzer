"""Process-wide Graph pacing and private, disposable SQLite read-through cache."""
import contextvars
import hashlib
import json
import math
import os
import sqlite3
import tempfile
import threading
import time
from contextlib import contextmanager
from email.utils import parsedate_to_datetime
from urllib.error import HTTPError

_browse = contextvars.ContextVar("afm_browse", default=False)

@contextmanager
def browsing():
    token = _browse.set(True)
    try:
        yield
    finally:
        _browse.reset(token)

def browsing_enabled():
    return _browse.get()

def retry_after(headers, default=0):
    value = next((v for k, v in (headers or {}).items()
                  if str(k).lower() == "retry-after"), None)
    if value is not None:
        try:
            seconds = float(value)
            if math.isfinite(seconds):
                return max(0, seconds)
        except (ValueError, TypeError):
            try:
                return max(0, parsedate_to_datetime(value).timestamp() - time.time())
            except (ValueError, TypeError, OverflowError, AttributeError):
                pass
    return default

class CoolingDown(RuntimeError):
    pass

class RequestManager:
    def __init__(self, max_bytes=64*1024*1024, max_entry=4*1024*1024, max_entries=512):
        self.max_bytes, self.max_entry, self.max_entries = max_bytes, max_entry, max_entries
        self.slots = threading.BoundedSemaphore(2)
        self.lock = threading.RLock()
        self.read_lock = threading.Lock()
        self.until = 0.
        self.generation = 0
        self.stats = dict(requests=0, hits=0, throttles=0)
        self._tmp = tempfile.TemporaryDirectory(prefix="afm-cache-")
        self.db = sqlite3.connect(os.path.join(self._tmp.name, "navigation.sqlite"), check_same_thread=False)
        self.db.execute("CREATE TABLE cache (key TEXT PRIMARY KEY, stamp REAL, touched REAL, value BLOB)")
        self.db.commit()

    def cooldown(self, seconds):
        with self.lock:
            self.until = max(self.until, time.monotonic() + seconds)
            self.stats["throttles"] += 1

    def remaining(self):
        with self.lock:
            return max(0., self.until-time.monotonic())

    def invalidate(self):
        with self.lock:
            self.generation += 1
            self.db.execute("DELETE FROM cache")
            self.db.commit()

    def network(self, callback):
        # No long sleeps on the Streamlit thread. Fail fast during shared cooldown.
        with self.slots:
            remaining = self.remaining()
            if remaining:
                raise CoolingDown(f"OneDrive cooling down; retry in {math.ceil(remaining)} s.")
            with self.lock:
                self.stats["requests"] += 1
            try:
                return callback()
            except HTTPError as exc:
                if exc.code in (429, 503):
                    self.cooldown(retry_after(exc.headers, 15))
                raise

    def read(self, key, loader, ttl=180):
        # Single flight for duplicate cache misses; serialized cache fills.
        with self.read_lock:
            with self.lock:
                row = self.db.execute("SELECT stamp,value FROM cache WHERE key=?", (key,)).fetchone()
                now = time.monotonic()
                if row and now-row[0] < ttl:
                    self.db.execute("UPDATE cache SET touched=? WHERE key=?", (now,key))
                    self.db.commit()
                    self.stats["hits"] += 1
                    return bytes(row[1])
                generation = self.generation
            value = loader()
            if len(value) <= self.max_entry:
                with self.lock:
                    if generation == self.generation:
                        now = time.monotonic()
                        self.db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?)", (key,now,now,value))
                        count,total = self.db.execute("SELECT count(*),coalesce(sum(length(value)),0) FROM cache").fetchone()
                        while count>self.max_entries or total>self.max_bytes:
                            old,size = self.db.execute("SELECT key,length(value) FROM cache ORDER BY touched LIMIT 1").fetchone()
                            self.db.execute("DELETE FROM cache WHERE key=?", (old,))
                            count-=1
                            total-=size
                        self.db.commit()
            return value

    @staticmethod
    def key(url, token, body=None):
        # Never persist credentials or request URLs.
        return hashlib.sha256(json.dumps([url, token, (body or b"").hex()]).encode()).hexdigest()

MANAGER = RequestManager()
