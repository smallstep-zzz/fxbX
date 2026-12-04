"""Bounded host staging for SDK-owned, event-fenced weight transfers."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from time import perf_counter

AUTO_READ_THREADS = 4


def resolve_read_threads(value, paths):
    """Reader thread count: an explicit int, else $FXBX_READ_THREADS, else 'auto'.

    'auto' reads in parallel only when every file sits on storage the kernel reports as
    non-rotational; a disk that is rotational or unknown keeps the one-at-a-time order.
    """
    if value == 'auto' and os.environ.get('FXBX_READ_THREADS'):
        value = os.environ['FXBX_READ_THREADS']
        value = value if value == 'auto' else int(value)
    if value != 'auto':
        return value
    try:
        for path in paths:
            st = os.stat(path)
            node = Path(f'/sys/dev/block/{os.major(st.st_dev)}:{os.minor(st.st_dev)}').resolve()
            flag = next((d / 'queue' / 'rotational' for d in (node, node.parent) if (d / 'queue' / 'rotational').exists()), None)
            if flag is None or flag.read_text().strip() != '0':
                return 1
    except OSError:
        return 1
    return AUTO_READ_THREADS if paths else 1


class Readahead:
    """Runs upcoming reads on worker threads, in the order the upload window will ask for them.

    ``items`` is a list of ``(key, read, estimated_bytes)``. At most ``threads * 2`` reads are queued
    or running and their estimated bytes stay within ``max_bytes`` (one read is always allowed, so a
    tensor larger than the budget still loads, alone). ``take(key)`` must be called in list order.
    """
    def __init__(self, items, *, threads, max_bytes=512*1024**2):
        self.items, self.threads, self.max_bytes = list(items), threads, max_bytes
        self.pool = ThreadPoolExecutor(threads, thread_name_prefix='fxbx-read')
        self.futures, self.submitted, self.taken, self.bytes = {}, 0, 0, 0

    def _fill(self):
        while self.submitted < len(self.items) and len(self.futures) < self.threads * 2:
            key, read, size = self.items[self.submitted]
            if self.futures and self.bytes + size > self.max_bytes:
                break
            self.futures[key] = (self.pool.submit(read), size)
            self.bytes += size
            self.submitted += 1

    def take(self, key):
        if self.taken >= len(self.items) or self.items[self.taken][0] != key:
            raise KeyError(f'readahead consumed out of order: {key}')
        self.taken += 1
        self._fill()
        future, size = self.futures.pop(key)
        self.bytes -= size
        try:
            return future.result()
        finally:
            self._fill()

    def close(self):
        for future, _ in self.futures.values():
            future.cancel()
        self.pool.shutdown(wait=True)
        self.futures.clear()


class WeightTransfers:
    def __init__(self, *, upload, synchronize, record=None, slots=2, max_bytes=256*1024**2):
        if type(slots) is not int or slots not in (1,2):raise ValueError('Weight transfer slots must be 1 or 2')
        if type(max_bytes) is not int or max_bytes<1:raise ValueError('Weight buffer budget must be positive')
        self.upload,self.synchronize,self.record=upload,synchronize,record
        self.started=perf_counter()
        self.slots=slots if callable(record) else 1;self.budget=max_bytes;self.pending=deque();self.current=None;self.bytes=0
        self.stats={'mode':'double_buffer' if self.slots==2 else 'serial','read_s':0.,'submit_s':0.,'wait_s':0.,'count':0,'peak_queued_bytes':0,'peak_staging_bytes':0,'oversize_serial':0}

    def _retire(self):
        value,event,size=self.pending[0]
        start=perf_counter()
        event.synchronize()  # Keep the source alive until the SDK completes its copy.
        self.stats['wait_s']+=perf_counter()-start
        self.pending.popleft();self.bytes-=size

    def transfer(self, read, spec, estimated_bytes):
        if type(estimated_bytes) is not int or estimated_bytes<0:raise ValueError('Unknown weight staging size')
        while self.pending and (len(self.pending)>=self.slots or self.bytes+estimated_bytes>self.budget):self._retire()
        async_copy=self.slots==2 and estimated_bytes<=self.budget
        if not async_copy:
            while self.pending:self._retire()
        start=perf_counter();value=read();self.stats['read_s']+=perf_counter()-start;self.current=value
        start=perf_counter()
        try:
            output=self.upload(value,spec,async_copy)
            if async_copy:
                event=self.record()
                self.pending.append((value,event,estimated_bytes));self.bytes+=estimated_bytes
            else:
                self.synchronize()
                if estimated_bytes>self.budget:self.stats['oversize_serial']+=1
        except BaseException:
            # An exception can follow a successful enqueue. Fence the current source too.
            self.synchronize();self.current=None
            raise
        self.current=None
        self.stats['submit_s']+=perf_counter()-start;self.stats['count']+=1
        self.stats['peak_queued_bytes']=max(self.stats['peak_queued_bytes'],self.bytes)
        self.stats['peak_staging_bytes']=max(self.stats['peak_staging_bytes'],self.bytes,estimated_bytes)
        return output

    def __enter__(self):return self
    def __exit__(self,*exc):
        # Keep references if synchronization fails; the session retains this window.
        start=perf_counter();self.synchronize();self.stats['wait_s']+=perf_counter()-start
        self.pending.clear();self.current=None;self.bytes=0;self.stats['wall_s']=perf_counter()-self.started
