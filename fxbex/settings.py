"""User-owned process settings, never read from an untrusted model package."""
import json
import os
import sys
import contextlib
import fcntl
from contextvars import ContextVar
from pathlib import Path

_adapter_lease = ContextVar('fxbx_adapter_lease', default=None)


def config_path():
    return Path(os.environ.get('FXBEX_CONFIG',Path(os.environ.get('XDG_CONFIG_HOME',Path.home()/'.config'))/'fxbex/config.json'))


def settings():
    path=config_path()
    value=json.loads(path.read_text()) if path.exists() else {}
    if not isinstance(value,dict):raise ValueError('FXBEX config must be a JSON object')
    return value


def cache_root():
    return Path(os.environ.get('XDG_CACHE_HOME',Path.home()/'.cache'))/'fxbex'


def lock_path():
    path=Path(os.environ.get('FXBEX_NPU_LOCK',settings().get('npu_lock',str(cache_root()/'npu.lock')))).expanduser().resolve()
    from .devices import is_first_chip
    # The first chip keeps the shared name (older fxbX versions still exclude each other there); other chips lock separately.
    return path if is_first_chip() else path.with_name(path.name+'.npu'+os.environ['FXBX_NPU'])


@contextlib.contextmanager
def delegate_npu_lock(fd):
    """Let a bundled adapter adopt its session's lease during construction."""
    token = _adapter_lease.set(fd)
    try:
        yield
    finally:
        _adapter_lease.reset(token)


def inherited_lease_fd():
    """The scheduler lease descriptor this process holds, for a child process that must share it."""
    inherited = _adapter_lease.get()
    if inherited is None:
        inherited = os.environ.get('FXBEX_NPU_LOCK_FD')
    if inherited is None:
        raise RuntimeError('No inherited NPU lease')
    return int(inherited)


@contextlib.contextmanager
def npu_lock():
    """Acquire or adopt a scheduler lease; never unlock the parent's file description."""
    path=lock_path();path.parent.mkdir(parents=True,exist_ok=True)
    inherited=_adapter_lease.get()
    if inherited is None:
        inherited=os.environ.get('FXBEX_NPU_LOCK_FD')
    if inherited is not None:
        fd=os.dup(int(inherited))
        try:
            actual,expected=os.fstat(fd),path.stat()
            if (actual.st_dev,actual.st_ino)!=(expected.st_dev,expected.st_ino):
                raise RuntimeError('Inherited NPU lease does not match canonical lock')
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            yield fd
        finally:os.close(fd)
    else:
        with path.open('a') as stream:
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
            yield stream.fileno()


def runs_path():
    return Path(settings().get('reports_dir',str(cache_root()/'runs'))).expanduser().resolve()


def runtime_python():
    """Host-owned SDK interpreter; never selected by executable package metadata."""
    value=os.environ.get('FXBEX_WORKER_PYTHON') or settings().get('runtime_python') or sys.executable
    if not isinstance(value,str) or not Path(value).is_absolute() or not Path(value).is_file():
        raise ValueError('FXBEX runtime_python must be an existing absolute interpreter path')
    return str(Path(value))
