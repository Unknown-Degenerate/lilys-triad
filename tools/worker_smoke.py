"""Short, isolated screen and control check for the actual Monster Lily binary."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import time


def visible(state):
    ui = state.get("ui") or {}
    if (
        state.get("screen_type") != "GAMEPLAY"
        or not ui.get("valid")
        or not (ui.get("hp") or 0) > 0
    ):
        return None
    grid = state.get("map") or []
    if len(grid) not in (12, 16) or any(len(row) != 27 for row in grid):
        return None
    if sum(str(c).startswith("@") for row in grid for c in row) != 1:
        return None
    if sum(c not in (" ", "?") for row in grid for c in row) < 4:
        return None
    return tuple(tuple(row) for row in grid)


def check(env, low, raw, model=None, steps=256):
    import numpy as np

    driver = getattr(getattr(raw.controller, "keys", None), "ctl", raw.controller)
    if model is not None:
        if (
            model.observation_space != env.observation_space
            or model.action_space != env.action_space
        ):
            raise ValueError("Checkpoint incompatible with this worker or tier")
        model.policy.set_training_mode(False)
    status, ends, screens = Counter(), Counter(), Counter()
    seen = set()
    readable = xtest = checks = 0
    first = True
    elapsed = 0.0
    for index in range(steps):
        if first:
            history = None
            obs, _ = env.reset()
            if visible(low.last_state) is None:
                raise RuntimeError("Initial map or HUD is unreadable")
        if model is not None:
            action, history = model.predict(
                obs, state=history, episode_start=np.array([first]), deterministic=True
            )
            action = int(np.asarray(action).item())
        else:
            # Walk short runs in each cardinal direction. Exercise the cancel guard on plain gameplay.
            action = 9 if index % 32 == 31 else (3, 1, 2, 0)[(index // 5) % 4]
        before = driver.xtest_count
        start = time.monotonic()
        obs, _, term, trunc, info = env.step(action)
        elapsed += time.monotonic() - start
        xtest += driver.xtest_count - before
        audit = info["input_audit"]
        status[audit["status"]] += 1
        screens[low.last_state.get("screen_type", "UNKNOWN")] += 1
        checks += int("dry_nurse" in info)
        grid = visible(low.last_state)
        if grid is not None:
            seen.add(grid)
            readable += 1
        first = term or trunc
        if first:
            ends[info.get("outcome", "unknown")] += 1
    passed = (
        readable >= 32
        and len(seen) >= 2
        and xtest > 0
        and status["executed"] > 0
        and sum(status.values()) == steps
        and not ends["terminal_unknown"]
    )
    return dict(
        passed=passed,
        decisions=steps,
        actions=int(env.action_space.n),
        readable=readable,
        distinct_maps=len(seen),
        xtest=xtest,
        action_status=dict(status),
        endings=dict(ends),
        screens=dict(screens),
        dry_nurse_checks=checks,
        env_ms_per_step=round(1000 * elapsed / steps, 2),
    )


def main():
    from Xlib.display import Display

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker", type=Path, help="optional trusted worker_final.zip")
    args = ap.parse_args()
    x11 = Display()
    try:
        size = (x11.screen().width_in_pixels, x11.screen().height_in_pixels)
    finally:
        x11.close()
    if size != (640, 360):
        raise RuntimeError(f"Expected an actual 640x360 X display, got {size}")
    if os.getenv("ML_DRY_NURSE") != "observe":
        raise RuntimeError("Use observe mode during a smoke check")
    from roguebot.core.torch_env import ensure_torch_works

    ensure_torch_works()
    import torch
    import numpy as np
    from train import make_env
    from roguebot.core.hierarchy import load_worker

    torch.set_num_threads(1)
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    env = make_env(0, "worker")()
    low = env.env.env
    raw = low.env
    try:
        model = load_worker(str(args.worker)) if args.worker else None
        report = check(env, low, raw, model)
        report.update(
            display=size,
            game_sha256=hashlib.sha256(Path(raw.game_path).read_bytes()).hexdigest(),
            source="worker" if model else "scripted",
            worker_sha256=hashlib.sha256(args.worker.read_bytes()).hexdigest()
            if args.worker
            else None,
        )
        print("WORKER_SMOKE " + json.dumps(report, sort_keys=True), flush=True)
        if not report["passed"]:
            raise SystemExit(
                "Gameplay check failed. Inspect action status, map, HUD and endings."
            )
    finally:
        raw._stop_game()
        env.close()


if __name__ == "__main__":
    main()
