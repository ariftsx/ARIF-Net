"""Kunci proses tunggal dan pencegah sleep selama pipeline berjalan."""
from __future__ import annotations

import contextlib
import json
import logging
import os
import platform
import socket
import subprocess
from pathlib import Path

from .io import atomic_write_text, now_utc

log = logging.getLogger("system")


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        except OSError:
            return True
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class ProcessLock:
    """Cegah dua orkestrator berjalan bersamaan pada repo yang sama. Kunci basi (PID mati) diambil alih."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def acquire(self) -> None:
        if self.path.exists():
            try:
                info = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                info = {}
            same_host = info.get("host") == socket.gethostname()
            if same_host and _pid_alive(int(info.get("pid", -1))):
                raise RuntimeError(f"Pipeline lain masih berjalan (PID {info.get('pid')}, mulai {info.get('started')}). "
                                   f"Tutup proses itu atau hapus {self.path} bila yakin tidak ada.")
            log.warning("Kunci basi ditemukan (%s), diambil alih.", info)
        atomic_write_text(self.path, json.dumps({"pid": os.getpid(), "host": socket.gethostname(),
                                                 "started": now_utc()}))

    def release(self) -> None:
        with contextlib.suppress(OSError):
            self.path.unlink()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


@contextlib.contextmanager
def keep_awake(enabled: bool = True):
    """Minta OS tidak masuk sleep selama blok berjalan (Windows: SetThreadExecutionState; macOS: caffeinate)."""
    proc = None
    if enabled and platform.system() == "Windows":
        try:
            import ctypes
            ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
            log.info("Mode cegah-sleep aktif (layar boleh mati, komputer tetap menyala).")
        except (AttributeError, OSError):
            pass
    elif enabled and platform.system() == "Darwin":
        with contextlib.suppress(OSError):
            proc = subprocess.Popen(["caffeinate", "-ims", "-w", str(os.getpid())])
    try:
        yield
    finally:
        if enabled and platform.system() == "Windows":
            with contextlib.suppress(AttributeError, OSError):
                import ctypes
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        if proc is not None:
            proc.terminate()
