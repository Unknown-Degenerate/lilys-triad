"""Start and stop game processes the same way on Windows and Linux.

Every game is started in its own process group / session so that stop() kills the whole tree (launcher scripts,
Wine, the game itself). stop() is bounded: terminate, wait, then kill; it never waits forever.
"""
import os
import signal
import subprocess
import time

from . import IS_WINDOWS


def launch(cmd, cwd=None, env=None, log_path=None, **kw):
    """Popen in a new process group. cmd is a list. stdout/stderr go to log_path (or are discarded)."""
    out = open(log_path, "ab") if log_path else kw.pop("output", subprocess.DEVNULL)
    if IS_WINDOWS:
        kw.setdefault("creationflags", subprocess.CREATE_NEW_PROCESS_GROUP)
    else:
        kw.setdefault("start_new_session", True)
    return subprocess.Popen(cmd, cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT,
                            stdin=kw.pop("stdin", subprocess.DEVNULL), **kw)


def alive(proc):
    return proc is not None and proc.poll() is None


def stop(proc, grace=3.0):
    """Stop a process and its children. Safe to call on None or on a dead process."""
    if proc is None:
        return
    if proc.poll() is not None:
        return
    try:
        if IS_WINDOWS:
            subprocess.run(["taskkill", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=5)
        else:
            os.killpg(proc.pid, signal.SIGTERM)
    except (OSError, subprocess.SubprocessError):
        pass
    deadline = time.time() + grace
    while time.time() < deadline and proc.poll() is None:
        time.sleep(0.1)
    if proc.poll() is None:
        try:
            if IS_WINDOWS:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=5)
            else:
                os.killpg(proc.pid, signal.SIGKILL)
        except (OSError, subprocess.SubprocessError):
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


def find_executable(folder, candidates=(), exts=None):
    """First existing candidate (relative names, glob patterns allowed) inside folder; else the most likely binary.

    Windows looks for .exe / .bat; Linux for files with the executable bit (no .so / .sh helpers unless named)."""
    import glob
    for c in candidates:
        for p in sorted(glob.glob(os.path.join(folder, c))):
            if os.path.isfile(p):
                return p
    exts = exts or ((".exe",) if IS_WINDOWS else ("", ".x86_64", ".sh", ".AppImage"))
    best, best_size = None, -1
    for name in os.listdir(folder):
        p = os.path.join(folder, name)
        if not os.path.isfile(p):
            continue
        stem, ext = os.path.splitext(name)
        low = name.lower()
        if any(bad in low for bad in ("unins", "crash", "setup", "redist", "launcher_helper", "vc_redist")):
            continue
        if IS_WINDOWS:
            ok = ext.lower() in exts
        else:
            ok = os.access(p, os.X_OK) and (ext in exts or ext.lower() in exts) and not low.endswith(".so")
        if ok:
            size = os.path.getsize(p)
            if size > best_size:
                best, best_size = p, size
    return best
