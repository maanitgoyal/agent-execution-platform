"""Process-safe stop flags kept in one shared memory block."""

import sys
import threading
import time
from multiprocessing import shared_memory
from typing import Dict, List, Optional

_attached: Dict[str, shared_memory.SharedMemory] = {}
_attached_lock = threading.Lock()


def attach(name: str) -> shared_memory.SharedMemory:
    with _attached_lock:
        memory = _attached.get(name)
        if memory is None:
            memory = open_without_tracking(name)
            _attached[name] = memory
        return memory

def open_without_tracking(name: str) -> shared_memory.SharedMemory:
    if sys.version_info >= (3, 13):
        return shared_memory.SharedMemory(name=name, track=False)
    # Workers share the owner's resource tracker, so registering again is a no-op and must not be undone here.
    return shared_memory.SharedMemory(name=name)


class SharedStop:
    def __init__(self, name: str, index: int, memory: Optional[shared_memory.SharedMemory] = None) -> None:
        self.name = name
        self.index = index
        self._memory = memory

    def __getstate__(self):
        return {"name": self.name, "index": self.index}

    def __setstate__(self, state) -> None:
        self.name = state["name"]
        self.index = state["index"]
        self._memory = None

    def _buffer(self):
        if self._memory is None:
            self._memory = attach(self.name)
        return self._memory.buf

    def is_set(self) -> bool:
        return self._buffer()[self.index] == 1

    def set(self) -> None:
        self._buffer()[self.index] = 1

    def wait(self, timeout: Optional[float] = None) -> bool:
        deadline = None if timeout is None else time.monotonic() + timeout
        while not self.is_set():
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                return False
            time.sleep(0.01 if remaining is None else min(0.01, remaining))
        return True


class StopFlagPool:
    def __init__(self, size: int = 4096) -> None:
        self._memory = shared_memory.SharedMemory(create=True, size=size)
        self.name = self._memory.name
        self._free: List[int] = list(range(size - 1, -1, -1))
        self._lock = threading.Lock()
        self._closed = False

    def allocate(self) -> SharedStop:
        with self._lock:
            if self._closed or not self._free:
                raise RuntimeError("no stop flags available")
            index = self._free.pop()
            self._memory.buf[index] = 0
        return SharedStop(self._memory.name, index, self._memory)

    def release(self, stop: SharedStop) -> None:
        with self._lock:
            if not self._closed:
                self._free.append(stop.index)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._memory.close()
        try:
            self._memory.unlink()
        except FileNotFoundError:
            pass
