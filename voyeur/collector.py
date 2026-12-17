#!/usr/bin/env python3
"""Read-only PPO telemetry from existing Docker containers."""
import subprocess
import re
import json
import time
import os
import sys
import math
from pathlib import Path

KEYS = set("time_elapsed total_timesteps approx_kl clip_fraction clip_range entropy_loss explained_variance learning_rate loss n_updates policy_gradient_loss value_loss".split())

def parse(lines):
    blocks = []
    block = {}
    for line in lines:
        m = re.match(r'\s*\|\s*(\w+)\s*\|\s*(\S+)\s*\|', line)
        if m and m[1] in KEYS:
            if m[1] in block:
                blocks.append(block)
                block = {}
            try:
                value = float(m[2])
                if math.isfinite(value):
                    block[m[1]] = value
            except ValueError:
                pass
        if re.match(r'^\s*-{10,}\s*$', line) and block:
            blocks.append(block)
            block = {}
    if block:
        blocks.append(block)
    complete = [b for b in blocks if KEYS <= b.keys()]
    return complete[-1] if complete else {}

def collect(bot):
    container = os.environ.get(bot.upper() + "_CONTAINER", "monster-" + bot)
    try:
        if not container:
            raise RuntimeError("Bot not configured")
        p = subprocess.run(["docker", "logs", "--tail", "2500", container],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, errors="replace", timeout=12)
        if p.returncode:
            raise RuntimeError(p.stdout.strip()[-300:])
        lines = p.stdout.splitlines()
        metrics = parse(lines)
        events = [l for l in lines if "[Env" in l or "[Perf" in l][-30:]
        return dict(metrics=metrics, events=events, polled=time.time(),
                    error=None if metrics else "No complete PPO table in log tail")
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        return dict(metrics={}, events=[], error=str(exc), polled=time.time())

def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    while True:
        started = time.monotonic()
        data = {bot: collect(bot) for bot in ("triad", "yuri")}
        tmp = out / "stats.tmp"
        tmp.write_text(json.dumps(data, allow_nan=False))
        os.chmod(tmp, 0o644)
        tmp.replace(out / "stats.json")
        time.sleep(max(0, 45 - (time.monotonic() - started)))

if __name__ == "__main__":
    main()
