#!/usr/bin/env python3
"""Manage the optional host-side Voyeur monitor, never the trainer."""
import argparse
import fcntl
import functools
import http.server
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from bot_config import BOTS, write_json

SRC = Path(__file__).resolve().parent
LEGACY = SRC.parent / "logs" / "voyeur"
RUN = Path(os.environ.get("VOYEUR_STATE_DIR") or
           Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "voyeur").expanduser().resolve()
WEB = RUN / "web"
STATE = RUN / "monitor.json"
REGISTRY = RUN / "bots.json"
DEFAULT_PORT = 6080
OWNER = str(SRC.parent)


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_request(self, code="-", size="-"):
        pass  # Keep routine HTTP polling out of the CLI and log files.


def identity(pid):
    """Linux process start time, guarding against recycled or zombie PIDs."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except (OSError, IndexError, ValueError):
        return None


def active(path=STATE):
    try:
        state = json.loads(path.read_text())
        if isinstance(state["pid"], int) and state["pid"] > 1 and state["identity"] is not None and identity(state["pid"]) == state["identity"]:
            return state
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def stop_process(path):
    state = active(path)
    if state is None:
        return
    try:
        os.kill(state["pid"], signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        if identity(state["pid"]) != state["identity"]:
            return
        time.sleep(0.1)
    raise RuntimeError("Previous Voyeur monitor did not stop; see " + str(path.parent / "monitor.log"))


def trainer_running(container):
    try:
        proc = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", container],
            capture_output=True, text=True, timeout=5,
        )
        if proc.returncode == 0:
            return proc.stdout.strip() == "true"
        # A missing container means this run ended. Temporary Docker errors
        # should not immediately stop the monitor.
        return False if "no such" in proc.stderr.lower() else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def terminate_children(children):
    for p in children:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 2
    for p in children:
        try:
            p.wait(timeout=max(0.01, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    for p in children:
        # Also kill remaining group members if the shell itself exited first.
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait(timeout=2)


def stop_legacy():
    """Migrate safely from the former per-checkout launcher."""
    if LEGACY != RUN:
        stop_process(LEGACY / "monitor.json")


@contextmanager
def registry_lock(nonblocking=False):
    RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (RUN / "registry.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
        yield


def registry():
    try:
        return json.loads(REGISTRY.read_text())
    except FileNotFoundError:
        return {}


def stop(bot=None):
    """Unregister only this checkout's bot; never stop any Docker container."""
    stop_legacy()
    with registry_lock():
        rows = registry()
        for key, row in list(rows.items()):
            if row.get("owner") == OWNER and (bot is None or bot == key):
                del rows[key]
        write_json(REGISTRY, rows)


def stop_all():
    stop_legacy()
    with registry_lock():
        stop_process(STATE)
        write_json(REGISTRY, {})


def remove_exited_trainers():
    # Docker can block briefly, so probe outside the lock. Do not remove a new
    # registration if a rebuild happened while we were checking the old one.
    old = registry()
    ended = {bot for bot, row in old.items()
             if trainer_running(row["container"]) is False}
    if not ended:
        return
    try:
        with registry_lock(nonblocking=True):
            rows = registry()
            for bot in ended:
                if rows.get(bot) == old[bot]:
                    del rows[bot]
            write_json(REGISTRY, rows)
    except BlockingIOError:
        pass  # A client is attaching/detaching; retry on the next poll.


def serve(port, token):
    RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    WEB.mkdir(exist_ok=True)
    shutdown = threading.Event()
    children = []
    server = None
    serving = None
    state_written = False
    with (RUN / "monitor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, lambda *_: shutdown.set())
        signal.signal(signal.SIGINT, lambda *_: shutdown.set())
        try:
            handler = functools.partial(QuietHandler, directory=str(WEB))
            server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
            subprocess.run(["bash", str(SRC / "install.sh"), str(WEB)], check=True)
            for path in WEB.glob("monster-*.jpg"):
                path.unlink()
            for filename in ("workers.json", "stats.json"):
                (WEB / filename).unlink(missing_ok=True)
            env = dict(os.environ, VOYEUR_REGISTRY=str(REGISTRY))
            for cmd, filename in [
                (["bash", str(SRC / "voyeur-snapshot"), str(WEB)], "snapshot.log"),
                ([sys.executable, str(SRC / "collector.py"), str(WEB)], "telemetry.log"),
            ]:
                with (RUN / filename).open("ab") as log:
                    children.append(subprocess.Popen(
                        ["nice", "-n", "19", *cmd], env=env, stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                    ))
            serving = threading.Thread(target=server.serve_forever, daemon=True)
            serving.start()
            write_json(STATE, dict(pid=os.getpid(), identity=identity(os.getpid()),
                                  port=port, token=token))
            state_written = True
            while not shutdown.wait(5):
                if any(p.poll() is not None for p in children):
                    raise RuntimeError("Voyeur collector exited; see snapshot.log and telemetry.log")
                remove_exited_trainers()
                # Keep one idle dashboard available between independent rebuilds.
        finally:
            if serving is not None:
                server.shutdown()
                serving.join(timeout=2)
            if server is not None:
                server.server_close()
            terminate_children(children)
            if state_written:
                STATE.unlink(missing_ok=True)


def start(bot, container, envs, port=None):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", container):
        raise ValueError("Expected one Docker container name or ID")
    if trainer_running(container) is not True:
        raise RuntimeError("Trainer is not running")
    stop_legacy()
    with registry_lock():
        state = active()
        if state is not None and port is not None and state["port"] != port:
            raise RuntimeError(f"Shared Voyeur already uses port {state['port']}; use that port")
        rows = registry()
        previous = dict(rows)
        rows[bot] = dict(container=container, displays=list(range(99, 99 + envs)), owner=OWNER)
        write_json(REGISTRY, rows)
        if state is not None:
            print(f"http://127.0.0.1:{state['port']}")
            return
        try:
            spawn_monitor(port or DEFAULT_PORT)
        except (OSError, RuntimeError, subprocess.SubprocessError):
            write_json(REGISTRY, previous)
            raise


def spawn_monitor(port):
    """Start the shared monitor while the caller owns the registry lock."""
    token = uuid.uuid4().hex
    with (RUN / "monitor.log").open("ab") as log:
        p = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "serve", str(port), token],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        state = active()
        if state is not None and state.get("token") == token:
            print(f"http://127.0.0.1:{port}")
            return
        if p.poll() is not None:
            break
        time.sleep(0.1)
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=2)
    raise RuntimeError("Voyeur did not start; see " + str(RUN / "monitor.log"))


def reload_monitor():
    """Reload only the dashboard, preserving bot registrations and caches."""
    with registry_lock():
        state = active()
        if state is None:
            raise RuntimeError("No active shared Voyeur monitor; use start")
        port = state["port"]
        stop_process(STATE)
        spawn_monitor(port)


def port_number(value):
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be 1..65535")
    return port


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("stop", help="Unregister only this checkout's bot")
    p.add_argument("bot", choices=BOTS, nargs="?")
    sub.add_parser("stop-all", help="Stop shared Voyeur only, not Docker")
    sub.add_parser("reload", help="Restart shared Voyeur, keeping registrations and caches")
    p = sub.add_parser("start")
    p.add_argument("bot", choices=BOTS)
    p.add_argument("container")
    p.add_argument("envs", type=int, choices=(1, 2, 3))
    p.add_argument("port", type=port_number, nargs="?")
    p = sub.add_parser("serve")
    p.add_argument("port", type=port_number)
    p.add_argument("token")
    args = ap.parse_args()
    try:
        if args.command == "stop":
            stop(args.bot)
        elif args.command == "stop-all":
            stop_all()
        elif args.command == "reload":
            reload_monitor()
        elif args.command == "start":
            port = args.port
            if port is None and os.environ.get("VOYEUR_PORT"):
                port = port_number(os.environ["VOYEUR_PORT"])
            start(args.bot, args.container, args.envs, port)
        else:
            serve(args.port, args.token)
    except (OSError, RuntimeError, ValueError, KeyError, argparse.ArgumentTypeError, subprocess.SubprocessError) as exc:
        print(f"Voyeur: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
