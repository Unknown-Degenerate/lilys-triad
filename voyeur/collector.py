#!/usr/bin/env python3
"""Incremental, read-only Docker telemetry for Voyeur."""
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from bot_config import read_bots

KEYS = set("time_elapsed total_timesteps approx_kl clip_fraction clip_range entropy_loss explained_variance learning_rate loss n_updates policy_gradient_loss value_loss".split())
ROW = re.compile(r"^\s*\|\s*(\w+)\s*\|\s*(\S+)\s*\|")
BORDER = re.compile(r"^\s*[-+]{10,}\s*$")
STAMP = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z)\s+(.*)$")
LEGACY_FLOOR = re.compile(r"\[Env [^\]]+\] new floor (\d+)\b")
EVENT = re.compile(r"\[VOYEUR\] event=(\w+) worker=(\S+) depth=(\d+)\b")

def new_state(container_id):
    return dict(container_id=container_id, cursor="", cursor_count=0,
                pending={}, metrics={}, metrics_at=None, events=[],
                progression=dict(deepest=None, deaths=0, death_depth_sum=0,
                                 descents=0, wins=0, starts=0,
                                 inferred_ends=0, truncations=0))

def consume(state, records):
    """Read timestamped records in order, including partial PPO tables."""
    for stamp, line in records:
        if stamp < state["cursor"]:
            continue
        row = ROW.match(line)
        pending = state["pending"]
        if row and row[1] in KEYS:
            key = row[1]
            if key in pending:
                pending.clear()
            try:
                number = float(row[2])
                pending[key] = number if math.isfinite(number) else None
            except ValueError:
                pending[key] = None
        elif BORDER.match(line) and pending:
            has_progress = "total_timesteps" in pending and pending["total_timesteps"] is not None
            has_clock = "n_updates" in pending or "time_elapsed" in pending
            if has_progress and has_clock:
                state["metrics"] = dict(pending)
                state["metrics_at"] = stamp
            pending.clear()

        prog = state["progression"]
        legacy = LEGACY_FLOOR.search(line)
        event = EVENT.search(line)
        if legacy or event:
            depth = int(event[3] if event else legacy[1])
            if depth > 0:
                prog["deepest"] = max(prog["deepest"] or 0, depth)
                if event:
                    kind = event[1]
                    if kind == "death":
                        prog["deaths"] += 1
                        prog["death_depth_sum"] += depth
                    elif kind == "descent":
                        prog["descents"] += 1
                    elif kind == "victory":
                        prog["wins"] += 1
                    elif kind == "start":
                        prog["starts"] += 1
                    elif kind == "terminal_unknown":
                        prog["inferred_ends"] += 1
                    elif kind == "truncated":
                        prog["truncations"] += 1
        if any(tag in line for tag in ("[Env", "[Perf", "[VOYEUR]", "[PPO", "[Stat")):
            state["events"] = (state["events"] + [line])[-60:]
        if stamp == state["cursor"]:
            state["cursor_count"] += 1
        else:
            state["cursor"] = stamp
            state["cursor_count"] = 1

def ingest(state, output):
    """Docker --since can replay the boundary timestamp; skip its consumed rows."""
    records = []
    for line in output.splitlines():
        m = STAMP.match(line)
        if m:
            # Docker emits RFC3339Nano. Normalize fractions for lexical ordering.
            base, _, fraction = m[1][:-1].partition(".")
            stamp = base + "." + fraction.ljust(9, "0") + "Z"
            records.append((stamp, m[2]))
    records.sort(key=lambda item: item[0])
    cursor, skip = state["cursor"], state["cursor_count"]
    unseen = []
    for stamp, line in records:
        if stamp < cursor:
            continue
        if stamp == cursor and skip:
            skip -= 1
            continue
        unseen.append((stamp, line))
    consume(state, unseen)

def docker(*args):
    p = subprocess.run(["docker", *args], stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, errors="replace", timeout=20)
    if p.returncode:
        raise RuntimeError(p.stdout.strip()[-300:])
    return p.stdout

def derived_metrics(metrics):
    out = dict(metrics)
    total = out.get("total_timesteps")
    elapsed = out.get("time_elapsed")
    if isinstance(total, (int, float)) and isinstance(elapsed, (int, float)) and total > 0 and elapsed > 0:
        out["steps_per_second"] = total / elapsed
        out["ms_per_step"] = elapsed * 1000 / total
    return out


def resource_stats(container):
    try:
        output = docker("stats", "--no-stream", "--format",
                        "{{.CPUPerc}}|{{.MemUsage}}|{{.MemPerc}}|{{.PIDs}}", container).strip()
        cpu, memory, memory_percent, pids = output.split("|")
        return {"cpu_percent": float(cpu.rstrip("%")), "memory_usage": memory,
                "memory_percent": float(memory_percent.rstrip("%")), "pids": int(pids)}
    except (OSError, RuntimeError, subprocess.TimeoutExpired, ValueError) as exc:
        return {"error": str(exc)}


def collect(bot, state, container=None):
    if container is None:
        container = os.environ.get(bot.upper() + "_CONTAINER", "monster-" + bot)
    error = None
    try:
        if not container:
            raise RuntimeError("Bot not configured")
        identity = docker("inspect", "-f", "{{.Id}} {{.State.StartedAt}}", container).strip().split()
        if len(identity) != 2:
            raise RuntimeError("Container identity unavailable")
        cid, started = identity
        if state.get("container_id") != cid:
            state = new_state(cid)
        if state.get("started") != started:
            state["pending"] = {}
            state["metrics"] = {}
            state["metrics_at"] = None
            state["started"] = started
        args = ["logs", "--timestamps"]
        if state["cursor"]:
            args += ["--since", state["cursor"]]
        else:
            # Include retained history for depth records. No assumption that it is complete.
            args += ["--tail", "10000"]
        ingest(state, docker(*args, container))
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        error = str(exc)
    prog = dict(state.get("progression", new_state("")["progression"]))
    prog["mean_death_depth"] = (prog["death_depth_sum"] / prog["deaths"]
                               if prog["deaths"] else None)
    resources = resource_stats(container) if container else {}
    return state, dict(metrics=derived_metrics(state.get("metrics", {})),
                       resources=resources,
                       metrics_at=state.get("metrics_at"),
                       events=state.get("events", []), progression=prog,
                       polled=time.time(), error=error)

def write_json(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    os.chmod(tmp, 0o644)
    tmp.replace(path)

def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    saved = out / ".voyeur-state-v4.json"
    try:
        states = json.loads(saved.read_text())
    except (OSError, ValueError):
        states = {}
    while True:
        started = time.monotonic()
        data = {}
        bots = read_bots()
        for bot, (container, _) in bots.items():
            states[bot], data[bot] = collect(bot, states.get(bot, new_state("")), container)
        write_json(saved, states)
        write_json(out / "stats.json", data)
        # Wake immediately on a registration change instead of waiting 45 seconds.
        deadline = started + 45
        while time.monotonic() < deadline:
            time.sleep(min(1, max(0, deadline - time.monotonic())))
            if read_bots() != bots:
                break

if __name__ == "__main__":
    main()

