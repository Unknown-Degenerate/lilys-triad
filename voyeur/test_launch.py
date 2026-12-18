"""Exercise the launcher with a mocked Docker CLI (no game or Docker daemon)."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.request import urlopen

SRC = Path(__file__).resolve().parent

FAKE_DOCKER = r"""#!/usr/bin/env python3
import os, sys
from pathlib import Path
args = sys.argv[1:]
if args[0] == "compose":
    if "ps" in args and "-q" in args:
        print("fake-trainer")
    sys.exit(0)
elif args[0] == "inspect":
    if ".State.Running" in args[2]:
        print("true" if Path(os.environ["FAKE_RUNNING"]).exists() else "false")
    else:
        print("fake-trainer 2026-12-17T00:00:00Z")
elif args[0] == "logs":
    print("2026-12-17T00:00:01Z | total_timesteps | 768 |")
    print("2026-12-17T00:00:02Z | n_updates | 10 |")
    print("2026-12-17T00:00:03Z -------------------")
elif args[0] == "exec":
    sys.stdout.buffer.write(b"\xff\xd8\xff\xd9")
else:
    sys.exit(2)
"""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.src = self.root / "voyeur"
        shutil.copytree(SRC, self.src, ignore=shutil.ignore_patterns("__pycache__"))
        fake = self.root / "docker"
        fake.write_text(FAKE_DOCKER)
        fake.chmod(0o755)
        self.running = self.root / "running"
        self.running.touch()
        self.env = os.environ.copy()
        self.env.update(PATH=str(self.root) + os.pathsep + self.env["PATH"],
                        FAKE_RUNNING=str(self.running))
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.run = self.root / "logs" / "voyeur"
        self.addCleanup(lambda: self.command("stop"))

    def command(self, *args):
        return subprocess.run([sys.executable, str(self.src / "launch.py"), *args],
                              env=self.env, capture_output=True, text=True, timeout=20)

    def get(self, path):
        with urlopen(self.url + path, timeout=1) as resp:
            return resp.read()

    def eventually(self, action, timeout=10):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                result = action()
                if result:
                    return result
            except (OSError, ValueError):
                pass
            time.sleep(0.1)
        self.fail("Condition not reached before timeout")

    def test_start_reuse_and_stop(self):
        cmd = ("start", "yuri", "fake-trainer", "3", str(self.port))
        started = self.command(*cmd)
        self.assertEqual(started.returncode, 0, started.stderr)
        self.assertEqual(started.stdout.strip(), self.url)
        state = json.loads((self.run / "monitor.json").read_text())
        self.assertEqual(self.command(*cmd).stdout.strip(), self.url)
        self.assertEqual(json.loads((self.run / "monitor.json").read_text())["pid"], state["pid"])
        workers = self.eventually(lambda: json.loads(self.get("/workers.json")))
        self.assertEqual([w["file"] for w in workers],
                         [f"monster-yuri-{d}.jpg" for d in (99, 100, 101)])
        self.assertIn(b"Voyeur", self.get("/index.html"))
        data = self.eventually(lambda: json.loads(self.get("/stats.json")))
        self.assertEqual(data["yuri"]["metrics"]["total_timesteps"], 768)
        self.assertNotIn("GET /", (self.run / "monitor.log").read_text())
        self.assertEqual(self.command("stop").returncode, 0)
        with self.assertRaises(OSError):
            self.get("/index.html")
        self.assertTrue(self.running.exists())  # stop never touches the trainer

    def test_rebuild_starts_monitor(self):
        script = SRC.parent / "rebuild_bots.sh"
        shutil.copy2(script, self.root / script.name)
        bot = "triad" if "launch.py start triad" in script.read_text() else "yuri"
        env = dict(self.env, ENVS="3", STEPS="256", VOYEUR="1", VOYEUR_PORT=str(self.port))
        proc = subprocess.run(["bash", str(self.root / script.name), "worker"], env=env,
                              capture_output=True, text=True, timeout=25)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("=== Follow logs ===", proc.stdout)
        self.assertIn("Voyeur: " + self.url, proc.stdout)
        self.assertEqual(json.loads((self.run / "monitor.json").read_text())["bot"], bot)
        env["VOYEUR"] = "0"
        proc = subprocess.run(["bash", str(self.root / script.name), "worker"], env=env,
                              capture_output=True, text=True, timeout=25)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("Voyeur: " + self.url, proc.stdout)
        self.assertFalse((self.run / "monitor.json").exists())

    def test_port_conflict(self):
        with socket.socket() as blocked:
            blocked.bind(("127.0.0.1", self.port))
            blocked.listen()
            started = self.command("start", "triad", "fake-trainer", "1", str(self.port))
            self.assertNotEqual(started.returncode, 0)
        self.assertTrue(self.running.exists())
        self.assertFalse((self.run / "monitor.json").exists())

    def test_stops_when_trainer_exits(self):
        started = self.command("start", "triad", "fake-trainer", "1", str(self.port))
        self.assertEqual(started.returncode, 0, started.stderr)
        workers = self.eventually(lambda: json.loads(self.get("/workers.json")))
        self.assertEqual([w["file"] for w in workers], ["monster-triad-99.jpg"])
        self.running.unlink()
        self.eventually(lambda: not (self.run / "monitor.json").exists(), timeout=12)
        with self.assertRaises(OSError):
            self.get("/index.html")


if __name__ == "__main__":
    unittest.main()
