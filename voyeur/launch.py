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

SRC = Path(__file__).resolve().parent
RUN = SRC.parent / "logs" / "voyeur"
WEB = RUN / "web"
STATE = RUN / "monitor.json"
DEFAULT_PORTS = {"yuri": 6080, "triad": 6081}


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


def active():
    try:
        state = json.loads(STATE.read_text())
        if isinstance(state["pid"], int) and state["pid"] > 1 and state["identity"] is not None and identity(state["pid"]) == state["identity"]:
            return state
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def stop():
    state = active()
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
    raise RuntimeError("Previous Voyeur monitor did not stop; see " + str(RUN / "monitor.log"))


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


def serve(bot, container, envs, port, token):
    RUN.mkdir(parents=True, exist_ok=True)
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
            if trainer_running(container) is not True:
                raise RuntimeError("Trainer is not running")
            handler = functools.partial(QuietHandler, directory=str(WEB))
            server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
            subprocess.run(["bash", str(SRC / "install.sh"), str(WEB)], check=True)
            # Old images are not evidence for the new run. Keep the collector's
            # cursor/state, which is keyed by Docker container identity.
            for path in WEB.glob("monster-*.jpg"):
                path.unlink()
            for filename in ("workers.json", "stats.json"):
                (WEB / filename).unlink(missing_ok=True)
            env = os.environ.copy()
            env.update(TRIAD_CONTAINER="", YURI_CONTAINER="")
            env[bot.upper() + "_CONTAINER"] = container
            env[bot.upper() + "_DISPLAYS"] = ",".join(str(99 + i) for i in range(envs))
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
            state = dict(pid=os.getpid(), identity=identity(os.getpid()),
                         bot=bot, container=container, envs=envs, port=port, token=token)
            tmp = STATE.with_suffix(".tmp")
            tmp.write_text(json.dumps(state))
            tmp.replace(STATE)
            state_written = True
            failures = 0
            while not shutdown.wait(5):
                if any(p.poll() is not None for p in children):
                    raise RuntimeError("Voyeur collector exited; see snapshot.log and telemetry.log")
                running = trainer_running(container)
                if running is False:
                    break
                failures = failures + 1 if running is None else 0
                if failures >= 3:
                    raise RuntimeError("Docker is unavailable")
        finally:
            if serving is not None:
                server.shutdown()
                serving.join(timeout=2)
            if server is not None:
                server.server_close()
            terminate_children(children)
            if state_written:
                STATE.unlink(missing_ok=True)


def start(bot, container, envs, port):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", container):
        raise ValueError("Expected one Docker container name or ID")
    state = active()
    if state is not None:
        if all(state.get(k) == v for k, v in dict(bot=bot, container=container, envs=envs, port=port).items()):
            print(f"http://127.0.0.1:{port}")
            return
        stop()
    RUN.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    with (RUN / "monitor.log").open("ab") as log:
        p = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "serve", bot, container,
             str(envs), str(port), token], stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        s = active()
        if s is not None and s.get("token") == token:
            print(f"http://127.0.0.1:{port}")
            return
        if p.poll() is not None:
            break
        time.sleep(0.1)
    if p.poll() is None:
        p.terminate()
    raise RuntimeError("Voyeur did not start; see " + str(RUN / "monitor.log"))


def port_number(value):
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be 1..65535")
    return port


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("stop", help="Stop only the monitor from this checkout")
    for action in ("start", "serve"):
        p = sub.add_parser(action)
        p.add_argument("bot", choices=DEFAULT_PORTS)
        p.add_argument("container")
        p.add_argument("envs", type=int, choices=(1, 2, 3))
        p.add_argument("port", type=port_number, nargs="?" if action == "start" else None)
        if action == "serve":
            p.add_argument("token")
    args = ap.parse_args()
    try:
        if args.command == "stop":
            stop()
        elif args.command == "start":
            port = args.port or port_number(os.environ.get("VOYEUR_PORT") or DEFAULT_PORTS[args.bot])
            start(args.bot, args.container, args.envs, port)
        else:
            serve(args.bot, args.container, args.envs, args.port, args.token)
    except (OSError, RuntimeError, ValueError, argparse.ArgumentTypeError, subprocess.SubprocessError) as exc:
        print(f"Voyeur: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
