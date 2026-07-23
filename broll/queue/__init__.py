# BRoll pipeline queue package.
#
# This package name collides with Python's stdlib `queue` module.
# When broll/ is on sys.path, third-party packages that do `import queue`
# (e.g., psycopg_pool) find this package instead of stdlib.
#
# Fix: load stdlib queue.py by absolute path (using os.__file__ as stdlib anchor)
# and re-export all stdlib queue symbols at this namespace level.
# Loading via a different module name (_broll_stdlib_queue) avoids recursion.

import os as _os
import importlib.util as _iu
import sys as _sys

_stdlib_dir = _os.path.dirname(_os.path.abspath(_os.__file__))
_stdlib_queue_path = _os.path.join(_stdlib_dir, "queue.py")

if _os.path.isfile(_stdlib_queue_path):
    _spec = _iu.spec_from_file_location("_broll_stdlib_queue", _stdlib_queue_path)
    _m = _iu.module_from_spec(_spec)
    _sys.modules["_broll_stdlib_queue"] = _m
    _spec.loader.exec_module(_m)  # type: ignore[union-attr]

    Queue = _m.Queue
    LifoQueue = _m.LifoQueue
    PriorityQueue = _m.PriorityQueue
    SimpleQueue = _m.SimpleQueue
    Empty = _m.Empty
    Full = _m.Full

del _os, _iu, _sys, _stdlib_dir, _stdlib_queue_path
