#!/usr/bin/env python3
"""Incremental, read-only Docker telemetry for Voyeur."""
import json
import math
import os
import re
import subprocess
import tempfile
import sys
import time
from pathlib import Path
from bot_config import read_bots

KEYS = set("time_elapsed total_timesteps ep_rew_mean ep_len_mean fps approx_kl clip_fraction clip_range entropy_loss explained_variance learning_rate loss n_updates policy_gradient_loss value_loss".split())
ROW = re.compile(r"^\s*\|\s*(\w+)\s*\|\s*(\S+)\s*\|")
BORDER = re.compile(r"^\s*[-+]{10,}\s*$")
STAMP = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z)\s+(.*)$")
LEGACY_FLOOR = re.compile(r"\[Env ([^\]]+)\] new floor (\d+)\b")
EVENT = re.compile(r"\[VOYEUR\] event=(\w+) worker=(\S+) depth=(\d+)\b")
LEGACY_END = re.compile(r"\[Env ([^\]]+)\] Episode ended on PRESS_ANY_KEY \(step (\d+)")
LEGACY_TIMEOUT = re.compile(r"\[Env ([^\]]+)\] no stairs found on floor (\d+) after (\d+) steps")
STEP = re.compile(r"\bstep=(\d+)\b")
CACHE_VERSION = 5


def normalize_stamp(stamp):
    base, _, fraction = stamp[:-1].partition(".")
    return base + "." + fraction.ljust(9, "0") + "Z"


def history_run(state, stamp, *, split=False):
    """Segment by container start and counter regression, not model identity."""
    started = state.get("started")
    session = started if started and stamp >= normalize_stamp(started) else None
    runs = state["runs"]
    if (split or not runs or runs[-1]["container_id"] != state["container_id"]
            or runs[-1]["container_started"] != session):
        runs.append(dict(id=f'{state["container_id"]}:{len(runs)}',
                         container_id=state["container_id"], container_started=session,
                         first_at=stamp, last_at=stamp, points=[], outcomes=[]))
    run = runs[-1]
    run["first_at"] = min(run["first_at"], stamp)
    run["last_at"] = max(run["last_at"], stamp)
    return run


def record_metrics(state, stamp, pending):
    if not all(isinstance(pending.get(k), (int, float)) and
               pending[k] >= 0 and float(pending[k]).is_integer()
               for k in ("total_timesteps", "n_updates")):
        return
    run = history_run(state, stamp)
    points = run["points"]
    if points and pending["total_timesteps"] < points[-1]["metrics"]["total_timesteps"]:
        run = history_run(state, stamp, split=True)
        points = run["points"]
    # Same counter can be emitted more than once; retain the distinct tables,
    # but never duplicate a replayed identical sample at an identical timestamp.
    point = dict(at=stamp, metrics=dict(pending))
    if not points or point != points[-1]:
        points.append(point)
    if not state.get("started") or stamp >= normalize_stamp(state["started"]):
        state["metrics"] = dict(pending)
        state["metrics_at"] = stamp


def record_outcome(state, stamp, line, event, legacy):
    # Legacy lines and structured events may describe the same outcome.
    # Keep their provenance separate; the frontend must never add them together.
    outcome = None
    if event:
        step = STEP.search(line)
        outcome = dict(kind=event[1], worker=event[2], depth=int(event[3]),
                       step=int(step[1]) if step else None, source="structured")
    elif legacy:
        outcome = dict(kind="floor_marker", worker=legacy[1],
                       depth=int(legacy[2]), step=None, source="legacy")
    else:
        end, timeout = LEGACY_END.search(line), LEGACY_TIMEOUT.search(line)
        if end:
            outcome = dict(kind="terminal_unknown", worker=end[1], depth=None,
                           step=int(end[2]), source="legacy")
        elif timeout:
            outcome = dict(kind="stair_timeout", worker=timeout[1], depth=int(timeout[2]),
                           step=int(timeout[3]), source="legacy")
    if outcome:
        history_run(state, stamp)["outcomes"].append(dict(at=stamp, **outcome))


def new_state(container_id):
    return dict(container_id=container_id, cursor="", cursor_count=0,
                pending={}, metrics={}, metrics_at=None, events=[], runs=[], retired={}, backfilled=False,
                progression=dict(deepest=None, deaths=0, death_depth_sum=0,
                                 descents=0, wins=0, starts=0,
                                 inferred_ends=0, truncations=0))

def consume(state, records):
    """Read timestamped records in order, including partial PPO tables."""
    for stamp, line in records:
        row = ROW.match(line)
        session = bool(state.get("started") and stamp >= normalize_stamp(state["started"]))
        if state.get("pending_session") != session:
            state["pending"].clear()
            state["pending_session"] = session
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
            record_metrics(state, stamp, pending)
            pending.clear()

        prog = state["progression"]
        legacy = LEGACY_FLOOR.search(line)
        event = EVENT.search(line)
        record_outcome(state, stamp, line, event, legacy)
        if legacy or event:
            depth = int(event[3] if event else legacy[2])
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
        elif stamp > state["cursor"]:
            state["cursor"] = stamp
            state["cursor_count"] = 1

def timestamped(lines):
    for line in lines:
        m = STAMP.match(line.rstrip("\r\n"))
        if m:
            yield normalize_stamp(m[1]), m[2]


def ingest(state, output):
    """Docker --since can replay the boundary timestamp; skip its consumed rows."""
    records = sorted(timestamped(output.splitlines()), key=lambda item: item[0])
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

def replay_retained(state, container):
    """Read all retained logs once, without a large in-memory stdout buffer.

    Do not advance the cache until Docker has successfully returned the history.
    The CLI's log order is used for PPO table reconstruction.
    """
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace") as output:
        p = subprocess.run(["docker", "logs", "--timestamps", container],
                           stdout=output, stderr=subprocess.STDOUT, timeout=300)
        if p.returncode:
            output.seek(0)
            raise RuntimeError(output.read(300).strip() or "Docker history unavailable")
        output.seek(0)
        consume(state, timestamped(output))
    state["backfilled"] = True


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
            archived = state.get("runs", [])
            retired = state.get("retired", {})
            if state.get("container_id"):
                retired[state["container_id"]] = {
                    k: v for k, v in state.items() if k not in ("runs", "retired")
                }
            state = retired.pop(cid, new_state(cid))
            state["runs"] = archived
            state["retired"] = retired
        if state.get("started") != started:
            state["pending"] = {}
            state["metrics"] = {}
            state["metrics_at"] = None
            state["started"] = started
        if not state.get("backfilled"):
            # A new container or v5 migration: replay every retained line.
            replay_retained(state, cid)
        else:
            args = ["logs", "--timestamps"]
            if state["cursor"]:
                args += ["--since", state["cursor"]]
            ingest(state, docker(*args, cid))
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        error = str(exc)
    prog = dict(state.get("progression", new_state("")["progression"]))
    prog["mean_death_depth"] = (prog["death_depth_sum"] / prog["deaths"]
                               if prog["deaths"] else None)
    return state, dict(metrics=state.get("metrics", {}),
                       metrics_at=state.get("metrics_at"),
                       events=state.get("events", []), progression=prog,
                       polled=time.time(), error=error)

def write_json(path, data, mode=0o644):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    os.chmod(tmp, mode)
    tmp.replace(path)

def research_snapshot(states, registered, current):
    """Publish archived sessions, never pretend retained logs are complete."""
    return dict(version=CACHE_VERSION, generated_at=time.time(), bots={
        bot: dict(runs=state.get("runs", []),
                  registered=bot in registered,
                  backfilled=state.get("backfilled", False),
                  error=current.get(bot, {}).get("error"),
                  current_container=state.get("container_id"),
                  current_started=state.get("started"))
        for bot, state in states.items()
    })


def load_cache(path):
    try:
        saved = json.loads(path.read_text())
        if saved.get("version") != CACHE_VERSION or not isinstance(saved.get("bots"), dict):
            raise ValueError("Unrecognized research cache")
        if not all(isinstance(state, dict) and
                   isinstance(state.get("runs"), list) and
                   isinstance(state.get("pending"), dict) and
                   isinstance(state.get("cursor"), str)
                   for state in saved["bots"].values()):
            raise ValueError("Malformed research cache")
        return saved["bots"]
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, AttributeError) as exc:
        # Keep an invalid cache for recovery rather than silently overwriting it.
        backup = path.with_name(path.name + ".invalid." + str(time.time_ns()))
        path.replace(backup)
        print(f"Voyeur research cache moved to {backup}: {exc}", file=sys.stderr, flush=True)
        return {}


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    # Never overwrite the old v4 cache; it has no historical metric samples.
    saved = out / ".voyeur-state-v5.json"
    states = load_cache(saved)
    while True:
        started = time.monotonic()
        data = {}
        bots = read_bots()
        for bot, (container, _) in bots.items():
            states[bot], data[bot] = collect(bot, states.get(bot, new_state("")), container)
        write_json(saved, dict(version=CACHE_VERSION, bots=states), mode=0o600)
        write_json(out / "stats.json", data)
        write_json(out / "research.json", research_snapshot(states, bots, data))
        # Wake immediately on a registration change instead of waiting 45 seconds.
        deadline = started + 45
        while time.monotonic() < deadline:
            time.sleep(min(1, max(0, deadline - time.monotonic())))
            if read_bots() != bots:
                break

if __name__ == "__main__":
    main()

