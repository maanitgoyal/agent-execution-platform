"""Top-level functions that worker processes can import during tests."""

import os
import threading
import time

from runtime.registry import ToolCancelled


def spin_forever(*_args):
    while True:
        pass

def sleep_then_return(seconds, value):
    time.sleep(seconds)
    return value

def return_lock():
    return threading.Lock()

def ignore_stop(arguments, context):
    deadline = time.monotonic() + arguments.get("seconds", 60)
    while time.monotonic() < deadline:
        pass
    return {"finished": True}

def crash_worker(arguments, context):
    os._exit(3)

def cooperative_spin(arguments, context):
    while not context.stop.is_set():
        pass
    raise ToolCancelled()
