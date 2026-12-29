"""Publish existing screen observations. No capture, audio, control or simulator."""
import cProfile
import json
import os
from pathlib import Path
import re
import time

from .log_images import log_dir


def _encode(value):
    if isinstance(value, set):
        return sorted(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(type(value).__name__)


class WorkerTelemetry:
    def __init__(self):
        self.feed = os.getenv("ML_STATE_FEED", "0").lower()
        self.profile = cProfile.Profile(timer=time.thread_time) if os.getenv("ML_CPU_PROFILE") == "1" else None
        self.episode = self.seq = self.samples = 0
        self.cpu = self.wall = 0.0
        self.failed = False
        self.root = Path(os.environ.get("ML_FEED_DIR") or log_dir())

    def path(self, ext):
        label = os.getenv("HOSTNAME", "worker") + "-" + os.getenv("DISPLAY", "0")
        label = re.sub("[^a-zA-Z0-9_.-]", "_", label)
        return self.root / f"worker-{label}-{os.getpid()}.{ext}"

    def publish(self, env, state, action=None, reward=None, done=False, truncated=False):
        if self.feed not in ("1", "record") or self.failed:
            return
        if action is None:
            self.episode += 1
        self.seq += 1
        tracker = getattr(env, "enchants", None)
        clean = tracker and tracker.ready() and not getattr(env, "_enchant_dirty", True)
        observation = {k: state.get(k) for k in ("screen_type", "ui", "map", "statuses",
                                                "enemy_legend", "message_log", "modal_text",
                                                "prompt_text", "prompt_kind")}
        observation["visible_inventory"] = state.get("inventory")
        observation["inventory"] = tracker.tabs if clean else None
        row = dict(seq=self.seq, episode=self.episode, time_ns=time.monotonic_ns(),
                   step=getattr(env, "steps", None), action=action,
                   key=getattr(env, "_last_action", None) if action is not None else None,
                   reward=reward, done=bool(done), truncated=bool(truncated), state=observation)
        row["input_audit"] = getattr(env, "_action_audit", None) if action is not None else None
        if getattr(env, "_nurse_check", None):
            row["dry_nurse"] = env._nurse_check
        if done:
            row["terminal"] = getattr(env, "_terminal_record", None)
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            data = (json.dumps(row, separators=(",", ":"), default=_encode, allow_nan=False)+"\n").encode()
            if self.feed == "record":
                path = self.path("jsonl")
                if path.exists() and path.stat().st_size + len(data) > 8 * 1024 * 1024:
                    path.replace(self.path("jsonl.1"))
                with path.open("ab") as f:
                    f.write(data)
            else:
                path = self.path("json")
                tmp = self.path("json.tmp")
                tmp.write_bytes(data)
                tmp.replace(path)
        except (OSError, TypeError, ValueError) as exc:
            self.failed = True
            print(f"[Feed] disabled after output error: {exc}", flush=True)

    def timed(self, step, action):
        wall, cpu = time.perf_counter(), time.process_time()
        result = self.profile.runcall(step, action)
        self.wall += time.perf_counter() - wall
        self.cpu += time.process_time() - cpu
        self.samples += 1
        if self.samples >= 100 or result[2] or result[3]:
            try:
                self.root.mkdir(parents=True, exist_ok=True)
                tmp = self.path("prof.tmp")
                self.profile.dump_stats(str(tmp))
                tmp.replace(self.path("prof"))
                print(f"[CPU] {self.samples} env steps, CPU {1000*self.cpu/self.samples:.2f} ms/step, "
                      f"elapsed {1000*self.wall/self.samples:.2f} ms/step, {self.path('prof')}", flush=True)
                self.profile.clear()
                self.samples = 0
                self.cpu = self.wall = 0.0
            except OSError as exc:
                print(f"[CPU] disabled after output error: {exc}", flush=True)
                self.profile = None
        return result
