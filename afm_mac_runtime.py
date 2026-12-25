"""Local-only resource management for the AFM Mac worker.

No server, no credentials in the cache, no extra telemetry requests. OneDrive
network operations are serialized to protect its token/cache and avoid bursts.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time

MODES={"balanced":1,"performance":1,"overnight":1}
MIB=1024*1024

class SerializedStore:
    def __init__(self,store):
        self._store=store
        self._lock=threading.RLock()
    def __getattr__(self,name):
        value=getattr(self._store,name)
        if not callable(value):
            return value
        def call(*args,**kwargs):
            with self._lock:
                return value(*args,**kwargs)
        return call

class Resources:
    def __init__(self,mode="balanced"):
        if mode not in MODES:
            raise ValueError("AFM_WORKER_MODE must be balanced, performance, or overnight.")
        self.mode=mode
        self.limit=MODES[mode]
        self._lock=threading.RLock()
        self._last_wall=time.monotonic()
        self._last_cpu=time.process_time()
        self._sample_at=-1e9
        self._cached={}
    @staticmethod
    def _command(args):
        try:
            return subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                                  text=True,timeout=2,check=True).stdout.strip()
        except (OSError,subprocess.SubprocessError):
            return ""
    def snapshot(self):
        with self._lock:
            now=time.monotonic()
            if now-self._sample_at<30:
                return dict(self._cached)
            cpu=time.process_time()
            usage=max(0.,100*(cpu-self._last_cpu)/max(.001,now-self._last_wall))
            self._last_cpu,self._last_wall=cpu,now
            ram=None
            free=None
            rss=None
            if sys.platform=="darwin":
                raw=self._command(["/usr/sbin/sysctl","-n","hw.memsize"])
                if raw.isdigit():
                    ram=int(raw)/MIB
                # Query only; never use memory_pressure's stress/test flags.
                status=self._command(["/usr/bin/memory_pressure","-Q"])
                hit=re.search(r"free percentage:\s*(\d+)\s*%",status,re.I)
                if hit:
                    free=int(hit.group(1))
            else:
                try:
                    ram=os.sysconf("SC_PHYS_PAGES")*os.sysconf("SC_PAGE_SIZE")/MIB
                except (OSError,ValueError,AttributeError):
                    pass
            # Account for live spectral subprocesses as well as the parent.
            # Child %CPU is an OS estimate, while the parent is sampled from
            # its cumulative CPU time. Shared pages can be counted twice.
            raw=self._command(["ps","-axo","pid=,ppid=,%cpu=,rss="])
            rows={}
            for line in raw.splitlines():
                try:
                    pid,ppid,pcpu,prss=line.split()
                    rows[int(pid)]=(int(ppid),float(pcpu),int(prss))
                except (ValueError,TypeError):
                    pass
            owner=os.getpid()
            family={owner}
            while True:
                enlarged=family | {pid for pid,row in rows.items() if row[0] in family}
                if enlarged==family:
                    break
                family=enlarged
            if owner in rows:
                rss=sum(rows[pid][2] for pid in family if pid in rows)/1024
                usage+=sum(rows[pid][1] for pid in family if pid!=owner and pid in rows)
            else:
                raw=self._command(["ps","-o","rss=","-p",str(owner)])
                if raw.isdigit():
                    rss=int(raw)/1024
            self._cached=dict(mode=self.mode,configured_slots=self.limit,logical_cores=os.cpu_count(),
                              cpu_pct=round(usage,1),cpu_total_pct=round(min(100.,usage/max(1,os.cpu_count() or 1)),1),
                              fft_threads_per_job=self.parallelism(),rss_mib=round(rss,1) if rss is not None else None,
                              memory_mib=round(ram,1) if ram is not None else None,free_memory_pct=free)
            self._sample_at=now
            return dict(self._cached)
    def parallelism(self):
        """Independent FFTs per video, budgeted across configured job slots."""
        if self.mode=="balanced":
            return 1
        free=self._cached.get("free_memory_pct")
        capacity=max(1,min(6,(os.cpu_count() or 2)//self.limit-2))
        if free is not None and free < 20:
            return min(2,capacity)
        return capacity

    def slots(self, sample=None):
        """Conservative Mac admission control. Never cancel running jobs."""
        s=self.snapshot() if sample is None else sample
        if self.limit==1:
            return 1
        ram,free,rss=s.get("memory_mib"),s.get("free_memory_pct"),s.get("rss_mib")
        # Unknown pressure must not admit extra jobs on a 16 GB laptop.
        if ram is None or free is None or rss is None or free<25 or rss>ram*.50:
            return 1
        if ram<12000:
            return 1
        if self.limit==3 and (free<40 or rss>ram*.35 or ram<15500):
            return 2
        return self.limit

class VideoCache:
    """Private, process-lifetime cache of already verified immutable bytes."""
    def __init__(self,max_bytes=1536*MIB,max_entries=4,ttl=30*60):
        self.max_bytes=max_bytes
        self.max_entries=max_entries
        self.ttl=ttl
        self.temp=tempfile.TemporaryDirectory(prefix="afm-worker-cache-")
        self._lock=threading.RLock()
        self._items={}
        self._key_locks={}
    def _prune(self,now,extra=0,extra_entry=0):
        while True:
            candidates=[(k,v) for k,v in self._items.items() if not v["users"]]
            size=sum(v["size"] for v in self._items.values())
            expired=[(k,v) for k,v in candidates if now-v["at"]>self.ttl]
            if expired:
                key,item=min(expired,key=lambda kv:kv[1]["at"])
            elif (size+extra>self.max_bytes or len(self._items)+extra_entry>self.max_entries) and candidates:
                key,item=min(candidates,key=lambda kv:kv[1]["at"])
            else:
                return
            item["path"].unlink(missing_ok=True)
            self._items.pop(key,None)
    @contextmanager
    def borrow(self,source,loader):
        key=(source["sha256"],source["size"],source["cell"],source["folder"],source["name"])
        # Bounded striped locks avoid an ever-growing per-file lock registry.
        slot=hash(key)%16
        with self._lock:
            lock=self._key_locks.setdefault(slot,threading.Lock())
        private=None
        item=None
        with lock:
            with self._lock:
                self._prune(time.monotonic())
                item=self._items.get(key)
                if item is not None:
                    item["users"]+=1
                    item["at"]=time.monotonic()
            if item is None:
                raw=loader()
                if len(raw)!=source["size"] or hashlib.sha256(raw).hexdigest()!=source["sha256"]:
                    raise ValueError("The OneDrive video no longer matches the reference opened on the website. Reopen it and retry.")
                with self._lock:
                    self._prune(time.monotonic(),len(raw),1)
                    used=sum(v["size"] for v in self._items.values())
                    if used+len(raw)<=self.max_bytes and len(self._items)<self.max_entries:
                        name=hashlib.sha256(repr(key).encode()).hexdigest()+Path(source["name"]).suffix.lower()
                        path=Path(self.temp.name)/name
                        path.write_bytes(raw)
                        item=dict(path=path,size=len(raw),users=1,at=time.monotonic())
                        self._items[key]=item
                    else:
                        # All cached entries may be active. Use a temporary
                        # single-job file, rather than exceeding the cache cap.
                        private=tempfile.TemporaryDirectory(prefix="afm-worker-input-")
                        path=Path(private.name)/("input"+Path(source["name"]).suffix.lower())
                        path.write_bytes(raw)
                        item=dict(path=path,size=len(raw),users=1,at=time.monotonic())
                del raw
        try:
            yield item["path"]
        finally:
            if private is not None:
                private.cleanup()
            else:
                with self._lock:
                    item["users"]-=1
                    item["at"]=time.monotonic()
                    self._prune(time.monotonic())
    def close(self):
        self.temp.cleanup()
