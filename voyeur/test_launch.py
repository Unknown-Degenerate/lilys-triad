"""Shared launcher integration tests with fake Docker and real HTTP."""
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
        print(args[-1] + " 2026-12-17T00:00:00Z")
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
        self.src = self.root / "yuri" / "voyeur"
        self.other = self.root / "triad" / "voyeur"
        for path in (self.src, self.other):
            shutil.copytree(SRC, path, ignore=shutil.ignore_patterns("__pycache__"))
        fake = self.root / "docker"
        fake.write_text(FAKE_DOCKER)
        fake.chmod(0o755)
        self.running = self.root / "running"
        self.running.touch()
        self.run = self.root / "shared"
        self.env = dict(os.environ, PATH=str(self.root) + os.pathsep + os.environ["PATH"],
                        FAKE_RUNNING=str(self.running), VOYEUR_STATE_DIR=str(self.run))
        self.env.pop("VOYEUR_PORT", None)
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.addCleanup(lambda: self.command("stop-all"))

    def command(self, *args, src=None):
        return subprocess.run([sys.executable, str((src or self.src) / "launch.py"), *args],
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
            except (OSError, ValueError, KeyError):
                pass
            time.sleep(0.1)
        self.fail("Condition not reached before timeout")

    def workers(self):
        return json.loads(self.get("/workers.json"))

    def test_both_checkouts_share_server_and_unregister_independently(self):
        a = self.command("start", "yuri", "fake-yuri", "3", str(self.port))
        self.assertEqual(a.returncode, 0, a.stderr)
        self.assertEqual(a.stdout.strip(), self.url)
        pid = json.loads((self.run / "monitor.json").read_text())["pid"]
        self.eventually(lambda: len(self.workers()) == 3)
        b = self.command("start", "triad", "fake-triad", "2", src=self.other)
        self.assertEqual(b.returncode, 0, b.stderr)
        self.assertEqual(b.stdout.strip(), self.url)
        self.assertEqual(json.loads((self.run / "monitor.json").read_text())["pid"], pid)
        self.eventually(lambda: len(self.workers()) == 5)
        rows = {w["file"]: w["interval"] for w in self.workers()}
        self.assertEqual(rows["monster-yuri-99.jpg"], 45)
        self.assertEqual(rows["monster-triad-99.jpg"], 30)
        self.eventually(lambda: len(json.loads(self.get("/stats.json"))) == 2)
        self.assertEqual(json.loads(self.get("/stats.json"))["triad"]["metrics"]["total_timesteps"], 768)
        self.assertIn(b"Research", self.get("/index.html"))
        self.assertIn(b"VoyeurResearch", self.get("/research.js"))
        history=self.eventually(lambda: json.loads(self.get("/research.json"))["bots"].get("triad"))
        self.assertEqual(history["runs"][0]["points"][0]["metrics"]["total_timesteps"],768)
        self.assertTrue((self.run/"web"/".voyeur-state-v5.json").exists())
        # Expand Triad while Yuri is still running; same server now serves six slots.
        expanded = self.command("start", "triad", "fake-triad", "3", src=self.other)
        self.assertEqual(expanded.returncode, 0, expanded.stderr)
        self.eventually(lambda: len(self.workers()) == 6)
        self.assertEqual(json.loads((self.run / "monitor.json").read_text())["pid"], pid)
        self.assertEqual({w["interval"] for w in self.workers()}, {45})
        self.assertNotIn("GET /", (self.run / "monitor.log").read_text())
        self.assertEqual(self.command("stop", "triad", src=self.other).returncode, 0)
        self.eventually(lambda: len(self.workers()) == 3)
        self.eventually(lambda: set(json.loads(self.get("/stats.json"))) == {"yuri"})
        self.assertEqual(json.loads((self.run / "monitor.json").read_text())["pid"], pid)
        self.assertTrue(self.running.exists())

    def test_rebuild_registers_and_disabling_unregisters(self):
        script = SRC.parent / "rebuild_bots.sh"
        shutil.copy2(script, self.src.parent / script.name)
        bot = "triad" if "launch.py start triad" in script.read_text() else "yuri"
        env = dict(self.env, ENVS="3", STEPS="256", VOYEUR="1", VOYEUR_PORT=str(self.port))
        for enabled in (True, False):
            env["VOYEUR"] = "1" if enabled else "0"
            proc = subprocess.run(["bash", str(self.src.parent / script.name), "worker"],
                                  env=env, capture_output=True, text=True, timeout=25)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("=== Follow logs ===", proc.stdout)
            self.assertEqual("Voyeur: " + self.url in proc.stdout, enabled)
            self.assertEqual(bot in json.loads((self.run / "bots.json").read_text()), enabled)

    def test_reload_preserves_registry_and_history(self):
        self.assertEqual(self.command("start","yuri","fake-yuri","1",str(self.port)).returncode,0)
        before=self.eventually(lambda: json.loads(self.get("/research.json"))["bots"]["yuri"])
        registry_before=json.loads((self.run/"bots.json").read_text())
        pid_before=json.loads((self.run/"monitor.json").read_text())["pid"]
        result=self.command("reload",src=self.other)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertNotEqual(json.loads((self.run/"monitor.json").read_text())["pid"],pid_before)
        self.assertEqual(json.loads((self.run/"bots.json").read_text()),registry_before)
        after=self.eventually(lambda: json.loads(self.get("/research.json"))["bots"]["yuri"])
        self.assertEqual(after["runs"],before["runs"])
        self.assertTrue(self.running.exists())

    def test_port_conflict_does_not_touch_training(self):
        with socket.socket() as blocked:
            blocked.bind(("127.0.0.1", self.port))
            blocked.listen()
            started = self.command("start", "triad", "fake-trainer", "1", str(self.port))
            self.assertNotEqual(started.returncode, 0)
            self.assertTrue(self.running.exists())
            self.assertFalse((self.run / "monitor.json").exists())
            self.assertEqual(json.loads((self.run / "bots.json").read_text()), {})

    def test_exited_trainer_unregistered_and_shared_server_stops_explicitly(self):
        result = self.command("start", "triad", "fake-trainer", "1", str(self.port))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.eventually(lambda: len(self.workers()) == 1)
        self.assertEqual(self.workers()[0]["interval"], 45)
        self.running.unlink()
        self.eventually(lambda: json.loads((self.run / "bots.json").read_text()) == {}, timeout=12)
        self.eventually(lambda: self.workers() == [])
        self.assertEqual(self.command("stop-all").returncode, 0)
        with self.assertRaises(OSError):
            self.get("/index.html")

if __name__ == "__main__":
    unittest.main()
