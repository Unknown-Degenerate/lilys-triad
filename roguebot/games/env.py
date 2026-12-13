"""One gymnasium env for every terminal / graphical roguelike, plus make_game_env() for all game kinds.

Observation (same shapes for every generic game, so a model trained on one game can be fine-tuned on another):
    map  float32 (N_PLANES, VIEW_H, VIEW_W) one-hot planes centred on the player
    vec  float32 (N_VEC,) normalised scalars + previous action
Actions: profiles.ACTIONS (20). A game without a key for an action ignores it (and pays the step cost).

Prompts ("--More--", y/n questions) are answered here from the profile rules, never by the policy, and a run of
non-play screens is bounded: after MAX_NONPLAY presses the episode is truncated so the supervisor restarts the game.
"""
import os
import time

import numpy as np

from roguebot.compat import gym, spaces
from roguebot.core.facts import facts_from_frame

from .base import GameStartupError, DEAD, MENU, PLAYING, PROMPT, UNKNOWN, VICTORY
from .profiles import ACTIONS

VIEW_H, VIEW_W = 21, 41
PLANES = ["unknown", "wall", "floor", "player", "monster", "item", "stairs", "door", "other", "visited"]
N_PLANES = len(PLANES)
N_SCALARS = 12
N_VEC = N_SCALARS + len(ACTIONS)


def _envf(name, default):
    return float(os.environ.get(name, default))


class RogueEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, adapter, max_steps=20000, log=print):
        super().__init__()
        self.game, self.log = adapter, log
        self.profile = adapter.profile
        self.action_names = list(ACTIONS)
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Dict({
            "map": spaces.Box(0.0, 1.0, (N_PLANES, VIEW_H, VIEW_W), np.float32),
            "vec": spaces.Box(-1.0, 1.0, (N_VEC,), np.float32)})
        self.max_steps = max_steps
        g = self.profile.get("glyphs", {})
        self.walls = set(g.get("wall", "#|-"))
        self.floors = set(g.get("floor", "."))
        self.doors = set(g.get("door", "+"))
        self.r = dict(step=_envf("R_STEP", -0.01), depth=_envf("R_DEPTH", 25), explore=_envf("R_EXPLORE", 0.02),
                      hp=_envf("R_HP_LOSS", 10), level=_envf("R_LEVEL", 10), death=_envf("R_DEATH", -100),
                      victory=_envf("R_VICTORY", 500), noop=_envf("R_NOOP", -0.05))
        self.max_nonplay = int(os.environ.get("MAX_NONPLAY", "60"))
        self._reset_trackers()

    # ------------------------------------------------------------------ bookkeeping
    def _reset_trackers(self):
        self.steps = 0
        self.frame = None
        self.prev_hp = self.prev_max = None
        self.best_depth = 1
        self.best_level = 1
        self.floor_steps = 0
        self.visited = set()
        self.seen = set()
        self.prev_action = -1
        self.nonplay = 0
        self.outcome = None

    @property
    def progress_cells(self):
        return len(self.seen)

    def facts(self):
        f = facts_from_frame(self.frame, self.profile, self.floor_steps) if self.frame else None
        if f is not None:
            f.depth = max(f.depth, self.best_depth)
        return f

    # ------------------------------------------------------------------ observation
    def _cls(self, ch):
        if ch == " ":
            return 0
        if ch == "@" or ch in self.profile.get("player_glyphs", []):
            return 3
        if ch in self.walls:
            return 1
        if ch == ">" or ch in self.profile.get("glyphs", {}).get("stairs_down", ""):
            return 6
        if ch in self.doors:
            return 7
        if ch in self.floors:
            return 2
        if ch.isalpha() or ch == "M":
            return 4
        if ch in self.profile.get("glyphs", {}).get("items", "") or ch == "*":
            return 5
        return 8

    def _obs(self):
        planes = np.zeros((N_PLANES, VIEW_H, VIEW_W), np.float32)
        planes[0] = 1.0
        fr = self.frame
        if fr is not None and fr.grid:
            px, py = fr.player if fr.player else (len(fr.grid[0]) // 2, len(fr.grid) // 2)
            ox, oy = px - VIEW_W // 2, py - VIEW_H // 2
            for vy in range(VIEW_H):
                y = oy + vy
                if not 0 <= y < len(fr.grid):
                    continue
                row = fr.grid[y]
                for vx in range(VIEW_W):
                    x = ox + vx
                    if 0 <= x < len(row):
                        c = self._cls(row[x])
                        planes[0, vy, vx] = 1.0 if c == 0 else 0.0
                        planes[c, vy, vx] = 1.0
                        if (x, y, self.best_depth) in self.visited:
                            planes[9, vy, vx] = 1.0
        f = self.facts()
        hp = f.hp_frac if f else 1.0
        near = len(f.near) if f else 0
        v = [hp, min((f.max_hp if f else 1) / 200.0, 1), min(self.best_depth / 50.0, 1), min(self.best_level / 50.0, 1),
             min(near / 8.0, 1), min(len(f.adjacent) / 8.0, 1) if f else 0, float(bool(f and f.items)),
             float(bool(f and f.stairs)), min(self.floor_steps / 2000.0, 1), float(bool(fr and fr.status == PROMPT)),
             min(len(self.seen) / 4000.0, 1), min(self.steps / self.max_steps, 1)]
        prev = np.zeros(len(ACTIONS), np.float32)
        if self.prev_action >= 0:
            prev[self.prev_action] = 1.0
        return {"map": planes, "vec": np.concatenate([np.clip(np.array(v, np.float32), -1, 1), prev])}

    # ------------------------------------------------------------------ non-play screens
    def _settle_nonplay(self, starting=False, budget=None):
        """Answer prompts / menus until the game is playable or finished. Bounded."""
        budget = budget or self.max_nonplay
        for _ in range(budget):
            fr = self.frame
            if fr.status in (PLAYING, DEAD, VICTORY):
                return fr.status
            if starting and getattr(self.game, "brogue", False) and fr.status != PROMPT:
                if self.game.steps >= 3:
                    return fr.status
                time.sleep(.5)
                self.frame = self.game.observe()
                continue
            key = self.game.prompt_key(fr.text, starting=starting or fr.player is None)
            if key is None:
                key = "Return" if fr.status == MENU and starting else "Escape" if fr.status == MENU else "space"
            self.game.press(key)
            self.nonplay += 1
            self.frame = self.game.observe()
        return self.frame.status

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        self._reset_trackers()
        try:
            self.game.start()
            self.frame = self.game.observe()
            status = self._settle_nonplay(starting=True, budget=self.max_nonplay * 2)
            if hasattr(self.game, "check_process"):
                self.game.check_process()
            if status != PLAYING or self.frame.player is None or not self.game.alive():
                raise RuntimeError(f"startup ended in {status}, player={self.frame.player}: "
                                   f"{self.frame.text.strip()[-600:]}")
        except Exception as exc:
            self.game.stop()
            hint = ""
            if isinstance(exc, FileNotFoundError) and exc.filename and os.path.isfile(exc.filename):
                hint = " File exists. Check the ELF loader or script interpreter (ADOM needs /lib/ld-linux.so.2)."
            raise GameStartupError(f"{self.profile['name']} startup failed: {exc}.{hint}") from exc
        self._note_progress()
        return self._obs(), {"status": self.frame.status}

    def _note_progress(self):
        fr = self.frame
        reward = 0.0
        if fr is None or fr.status != PLAYING:
            return reward
        d = fr.hud.get("depth")
        if d and d > self.best_depth and d - self.best_depth <= 3:
            reward += self.r["depth"] * (d - self.best_depth)
            self.best_depth, self.floor_steps = d, 0
        lv = fr.hud.get("level")
        if lv and lv > self.best_level:
            reward += self.r["level"] * (lv - self.best_level)
            self.best_level = lv
        hp, mx = fr.hud.get("hp"), fr.hud.get("max_hp")
        if hp is not None and self.prev_hp is not None and hp < self.prev_hp:
            reward -= self.r["hp"] * (self.prev_hp - hp) / max(1, mx or self.prev_max or 1)
        if hp is not None:
            self.prev_hp, self.prev_max = hp, mx
        if fr.player:
            self.visited.add((fr.player[0], fr.player[1], self.best_depth))
        new = 0
        for y, row in enumerate(fr.grid):
            for x, ch in enumerate(row):
                if ch != " " and (x, y, self.best_depth) not in self.seen:
                    self.seen.add((x, y, self.best_depth))
                    new += 1
        if self.steps > 0:
            reward += self.r["explore"] * new
        return reward

    def step(self, action):
        action = int(action)
        self.steps += 1
        self.floor_steps += 1
        name = ACTIONS[action]
        before = self.frame.signature if self.frame else None
        sent = self.game.act(name)
        self.frame = self.game.observe()
        reward = self.r["step"] + (0.0 if sent else self.r["noop"])
        if self.frame.status in (PROMPT, MENU, UNKNOWN):
            self._settle_nonplay()
        reward += self._note_progress()
        self.prev_action = action
        term = trunc = False
        info = {"action": name, "status": self.frame.status, "depth": self.best_depth,
                "changed": self.frame.signature != before}
        if self.frame.status == DEAD:
            reward += self.r["death"]
            term, self.outcome = True, "death"
        elif self.frame.status == VICTORY:
            reward += self.r["victory"]
            term, self.outcome = True, "victory"
        elif self.frame.status != PLAYING:
            trunc, self.outcome = True, "stuck_screen"
        elif self.steps >= self.max_steps:
            trunc, self.outcome = True, "time_limit"
        info["outcome"] = self.outcome
        return self._obs(), float(reward), term, trunc, info

    def close(self):
        self.game.stop()


# ---------------------------------------------------------------------- factory
class MonsterLilyLow(gym.Wrapper):
    """The Monster Lily gym wrapper with the generic interface: action_names, facts(), info['outcome']."""

    ACTION_NAMES = ["N", "S", "W", "E", "WAIT", "DESCEND", "PICKUP", "PEE", "INVENTORY", "CANCEL", "USE", "EQUIP",
                    "DROP", "NW", "NE", "SW", "SE", "THROW", "REST", "EXAMINE"]

    def close(self):
        self.env.env._stop_game()
        super().close()

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        if self.env.last_state.get("screen_type") != "GAMEPLAY" or self.facts().player is None:
            raise GameStartupError("Monster Lily did not reach gameplay")
        return obs, info

    def __init__(self, env):
        super().__init__(env)
        self.action_names = list(self.ACTION_NAMES[:env.action_space.n])

    @property
    def progress_cells(self):
        return int(getattr(self.env.env, "floor_known_best", 0))

    def facts(self):
        from roguebot.core.facts import facts_from_monsterlily
        return facts_from_monsterlily(self.env)

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        if term or trunc:
            screen = (self.env.last_state or {}).get("screen_type")
            info["outcome"] = info.get("outcome") or ("victory" if screen == "VICTORY" else
                                                      "death" if term else "time_limit")
        return obs, r, term, trunc, info


def make_game_env(profile, game_dir=None, data_dir=None, log=print, cmd=None):
    """gym env for any profile kind. data_dir: per-variant folder (learned glyphs, knowledge)."""
    kind = profile.get("kind", "terminal")
    if kind == "monsterlily":
        from gym_wrapper import MonsterLilyGymWrapper
        from roguebot.adapters.discovery import DiscoveryManager
        from roguebot.adapters.monster_lily_env import MonsterLilyEnv
        from .profiles import resolve_executable
        path = os.environ.get("GAME_PATH")
        if game_dir or not path:
            exe, _ = resolve_executable(profile, game_dir)
            path = exe[0] if isinstance(exe, list) else exe
        disc = DiscoveryManager(output_dir=os.path.join(data_dir or "logs", "discoveries"))
        return MonsterLilyLow(MonsterLilyGymWrapper(MonsterLilyEnv(disc, game_path=path)))
    if kind == "graphical":
        from .graphical import GraphicalGame
        adapter = GraphicalGame(profile, game_dir, data_dir=data_dir, log=log)
        adapter.cmd = cmd
        return RogueEnv(adapter, log=log)
    from .terminal_game import TerminalGame
    return RogueEnv(TerminalGame(profile, game_dir, cmd=cmd, cwd=game_dir if cmd else None, log=log), log=log)
