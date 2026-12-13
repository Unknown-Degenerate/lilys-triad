"""Single-game movement validation and nine-action RecurrentPPO training."""
import math
import time
import json
import os
import shlex
import re
import tempfile
from pathlib import Path

import numpy as np

from roguebot.compat import gym, spaces
from roguebot.games.profiles import MOVES, load_profile
from roguebot.games.env import make_game_env
from roguebot.core.tiers import ExecutorEnv
from roguebot.platform import user_data_dir
from .models import models_root

KEYS = ("N", "S", "W", "E", "NW", "NE", "SW", "SE", "WAIT")


def displacement(before, after, action, old_grid=None, grid=None):
    """Accept an exact step or a matching reverse scroll for player-centred cameras."""
    if before is None or after is None or action not in MOVES:
        return False
    dx, dy = MOVES[action]
    if before != after:
        return (after[0]-before[0], after[1]-before[1]) == (dx, dy)
    if not old_grid or not grid:
        return False
    better = worse = 0
    for y, row in enumerate(grid):
        for x, cell in enumerate(row):
            if (x, y) == after or (x+dx, y+dy) == before:
                continue
            if not (0 <= y+dy < len(old_grid) and 0 <= x+dx < len(old_grid[y+dy])
                    and y < len(old_grid) and x < len(old_grid[y])):
                continue
            same, shifted = old_grid[y][x], old_grid[y+dy][x+dx]
            if same != shifted:
                better += int(cell == shifted)
                worse += int(cell == same)
    return better >= 4 and better > 2*worse


def grid_of(low):
    if hasattr(low, "frame"):
        return low.frame.grid
    return getattr(low.env, "_grid", None)


class Motion(gym.Wrapper):
    def __init__(self, low, game):
        self.low, self.game = low, game
        self.indices = [low.action_names.index(k) for k in KEYS]
        if max(self.indices) >= low.action_space.n:
            raise ValueError("Incomplete movement action space")
        super().__init__(ExecutorEnv(low))
        self.action_space = spaces.Discrete(len(KEYS))
        self.total = self.moves = self.episodes = self.stalled = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.pos = self.low.facts().player
        if self.pos is None:
            raise RuntimeError("Startup has no player")
        self.steps = self.episode_moves = 0
        self.offset = (0, 0)
        self.visited = {self.offset}
        self.episodes += 1
        return obs, info

    def step(self, action):
        key = KEYS[int(action)]
        old = grid_of(self.low)
        obs, reward, term, trunc, info = self.env.step(self.indices[int(action)])
        f = self.low.facts()
        moved = displacement(self.pos, f.player, key, old, grid_of(self.low))
        self.pos = f.player
        self.total += 1
        self.steps += 1
        self.stalled = 0 if moved else self.stalled + 1
        if moved:
            dx, dy = MOVES[key]
            self.offset = self.offset[0]+dx, self.offset[1]+dy
            self.visited.add(self.offset)
            self.moves += 1
            self.episode_moves += 1
        info.update(moved=moved, key=key, unique=len(self.visited))
        if self.total % 32 == 0 or term or trunc:
            print(f"[Motion] {self.game} total={self.total} episode={self.episodes} steps={self.steps} "
                  f"moves={self.episode_moves} unique={len(self.visited)} depth={f.depth} "
                  f"outcome={info.get('outcome')}", flush=True)
        if self.stalled >= 64:
            raise RuntimeError("64 consecutive inputs without confirmed movement")
        return obs, reward, term, trunc, info

    def verify(self):
        self.reset()
        for i in (8,0,3,2,1,5,4,7,6):
            _, _, term, trunc, info = self.step(i)
            if term or trunc:
                break
            if info["moved"]:
                print(f"[Verified] {self.game} direction={KEYS[i]} player={self.pos}", flush=True)
                return
        raise RuntimeError(f"{self.game}: no confirmed movement in bounded probe")


def rollouts(steps, hours, clock=time.monotonic):
    """Charge training and saving time only. Never interrupt an update."""
    if hours is None:
        yield from range(steps // 256)
        return
    start = clock()
    completed = 0
    while True:
        yield completed
        completed += 1
        elapsed = clock() - start
        print(f"[Budget] {elapsed:.1f}s / {hours*3600:.1f}s, {completed*256} additional steps", flush=True)
        if elapsed >= hours * 3600:
            return


def train(motion, folder, steps, legacy=None, hours=None):
    import torch
    from sb3_contrib import RecurrentPPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecCheckNan, VecNormalize
    from .trainer import build_model
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False
    folder.mkdir(exist_ok=True, parents=True)
    paths = sorted(p for p in folder.glob("step-*") if (p/"meta.json").exists())
    model_file = norm_file = None
    if paths:
        prev = paths[-1]
        meta = json.loads((prev/"meta.json").read_text())
        if meta["game"] != motion.game or tuple(meta["keys"]) != KEYS:
            raise ValueError("Checkpoint game or action order mismatch")
        model_file, norm_file = prev/"policy.zip", prev/"normalization.pkl"
    elif legacy:
        if motion.game != "brogue":
            raise ValueError("The legacy run was Brogue only")
        model_file, norm_file = legacy/"motion9.zip", legacy/"motion9-normalize.pkl"
    raw = DummyVecEnv([lambda: motion])
    norm = (VecNormalize.load(str(norm_file), raw) if norm_file else
            VecNormalize(raw, norm_obs=False, norm_reward=True))
    env = VecCheckNan(norm, raise_exception=True)
    model = (RecurrentPPO.load(str(model_file), env=env, device="cpu") if model_file else
             build_model("executor", env, None))
    model.n_epochs = 2
    model.learning_rate = 1e-4
    model.lr_schedule = lambda _: 1e-4
    if model.n_steps != 256:
        raise ValueError("Expected a 256-step rollout")
    print(f"[Motion] source={model_file or 'fresh'} start={model.num_timesteps}", flush=True)
    for _ in rollouts(steps, hours):
        before = model.policy.action_net.weight.detach().clone()
        count = motion.moves
        model.learn(total_timesteps=256, reset_num_timesteps=False)
        delta = (before-model.policy.action_net.weight.detach()).abs().max().item()
        if not (delta > 0 and all(torch.isfinite(p).all() for p in model.policy.parameters())):
            raise FloatingPointError("Update invalid. Previous checkpoint retained.")
        if motion.moves == count:
            raise RuntimeError("No verified movement in rollout")
        target = folder/f"step-{model.num_timesteps:012d}"
        with tempfile.TemporaryDirectory(dir=folder) as work:
            tmp = Path(work)
            model.save(str(tmp/"policy.zip"))
            norm.save(str(tmp/"normalization.pkl"))
            (tmp/"meta.json").write_text(json.dumps(dict(game=motion.game, keys=KEYS,
                steps=model.num_timesteps, updates=model._n_updates, delta=delta,
                moves=motion.moves-count), indent=2))
            tmp.rename(target)
        print(f"[Saved] {target} finite=True delta={delta:.6g}", flush=True)


def main(args):
    from roguebot.cli import _game_dir, _profile
    profile = _profile(args)
    game = profile["name"]
    folder = _game_dir(args, profile)
    if args.hours is not None and (not math.isfinite(args.hours * 3600) or args.hours <= 0):
        raise SystemExit("--hours must be a positive finite duration")
    if args.steps < 0 or args.steps % 256:
        raise SystemExit("--steps must be zero or a positive multiple of 256")
    if profile["kind"] != "monsterlily" and any(not profile["keys"].get(k) for k in KEYS):
        raise SystemExit("Missing movement key in profile")
    root = Path(args.models or models_root())/"motion9"/game
    data = Path(user_data_dir())/"motion9"
    variant = args.variant
    if not all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", v) for v in (game, variant)):
        raise SystemExit("Unsafe game or variant name")
    run = data/game/variant
    run.mkdir(parents=True, exist_ok=True)
    cmd = shlex.split(args.cmd, posix=os.name != "nt") if args.cmd else None
    low = make_game_env(profile, folder, data_dir=str(run), cmd=cmd)
    try:
        motion = Motion(low, game)
        motion.verify()
        motion.total = motion.moves = motion.episodes = motion.stalled = 0
        if args.steps or args.hours is not None:
            train(motion, root/variant, args.steps, Path(args.resume_from) if args.resume_from else None, hours=args.hours)
    finally:
        low.close()
