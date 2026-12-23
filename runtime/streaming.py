"""Bounded progress buffer between a running tool and the connection that streams it."""

import threading
from collections import deque
from typing import Callable, Deque, List, Optional, Tuple

ProgressItem = Tuple[int, Optional[int]]


class ProgressChannel:
    def __init__(self, capacity: int, on_ready: Optional[Callable[[], None]] = None) -> None:
        if capacity < 1:
            raise ValueError("progress buffer must hold at least one event")
        self._capacity = capacity
        self._items: Deque[ProgressItem] = deque()
        self._condition = threading.Condition()
        self._signalled = False
        self._closed = False
        self._on_ready = on_ready
        self.published = 0
        self.coalesced = 0
        self.peak = 0

    def publish(self, done: int, total: Optional[int] = None) -> None:
        with self._condition:
            if self._closed:
                return
            self.published += 1
            if len(self._items) >= self._capacity:
                self._items[-1] = (done, total)
                self.coalesced += 1
            else:
                self._items.append((done, total))
                self.peak = max(self.peak, len(self._items))
            self._signalled = True
            self._condition.notify_all()
        if self._on_ready is not None:
            self._on_ready()

    def notify(self) -> None:
        with self._condition:
            self._signalled = True
            self._condition.notify_all()
        if self._on_ready is not None:
            self._on_ready()

    def wait(self, timeout: float) -> None:
        with self._condition:
            if not self._signalled and not self._closed:
                self._condition.wait(timeout)
            self._signalled = False

    def drain(self) -> List[ProgressItem]:
        with self._condition:
            items = list(self._items)
            self._items.clear()
            return items

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    def __len__(self) -> int:
        with self._condition:
            return len(self._items)
