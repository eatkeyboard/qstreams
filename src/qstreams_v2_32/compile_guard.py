"""Parent-observed first-call compilation deadline, separate from measurement time."""
from contextlib import contextmanager
from contextvars import ContextVar
import os,time
from pathlib import Path
from .artifacts import atomic_json
_depth=ContextVar('qstreams_v2_32_compile_guard_depth',default=0)

@contextmanager
def compilation_guard(enabled):
    name=os.environ.get('QSTREAMS_V2_32_COMPILE_GUARD')
    if not enabled or not name:
        yield;return
    if _depth.get():
        yield;return
    token=_depth.set(1)
    path=Path(name)
    atomic_json(path,{'active':True,'pid':os.getpid(),'start':time.time(),'limit_seconds':600})
    try:yield
    finally:
        atomic_json(path,{'active':False,'pid':os.getpid(),'end':time.time()});_depth.reset(token)
