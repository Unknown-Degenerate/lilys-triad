"""Gymnasium wrapper: Monster Lily env -> {"map": planes, "vec": scalars}.

Compared with the first version:
  * the map is one binary plane per kind of thing (stairs, altar, monster, alerted monster...)
    instead of glyph codes treated as ordered numbers; the "alerted" / "lusted" colour tags are kept;
  * the scalars are normalised and include the previous action and the current goal (zeros
    when no hierarchy is used);
  * a time limit is reported as `truncated`, a death as `terminated` (PPO bootstraps correctly);
  * non-gameplay screens (inventory, dialogs) keep showing the last known map.
"""
from roguebot.compat import gym
import numpy as np
from roguebot.compat import spaces

from roguebot.core import features as F
from roguebot.adapters.worker_telemetry import WorkerTelemetry
from roguebot.adapters.dry_nurse import configured_nurse
from roguebot.core.monsters import MonsterBook

from roguebot.core.hierarchy import N_GOALS   # noqa: E402
N_SCALARS = 28


class MonsterLilyGymWrapper(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, env, n_goals=N_GOALS):
        super().__init__()
        self.env = env
        self.n_goals = n_goals
        self.n_actions = int(self.env.num_actions)
        self.action_space = spaces.Discrete(self.n_actions)
        self.vec_size = N_SCALARS + self.n_actions + self.n_goals + 1
        self.observation_space = spaces.Dict({
            "map": spaces.Box(0.0, 1.0, (F.N_PLANES, F.MAP_H, F.MAP_W), np.float32),
            "vec": spaces.Box(-1.0, 1.0, (self.vec_size,), np.float32),
        })
        self.telemetry = WorkerTelemetry()
        self.nurse_mode, self.nurse = configured_nurse()
        self.last_state = {}
        self._grid = []
        self._prev_action = -1
        self.book = getattr(env, "monsters", None) or MonsterBook()
        self.near_threat = 0.0         # worst hit of a monster within 6 cells, as a fraction of current HP
        self.goal = -1                 # -1: no goal (flat training)
        self.goal_age = 0.0            # 0..1, fraction of the goal's time budget used

    # hierarchy hooks -------------------------------------------------------------------
    def set_goal(self, goal, age=0.0):
        self.goal, self.goal_age = int(goal), float(age)

    def monster_threat(self, scan, hp, state):
        """-> (worst hit / HP over monsters within 6 cells, share of those whose stats are unknown)."""
        player, legend = scan["player"], state.get("enemy_legend") or {}
        worst, unknown, n = 0.0, 0, 0
        for x, y, _ in scan["monsters"]:
            if player is None or F.manhattan(player, (x, y)) > 6:
                continue
            glyph = F.split_glyph(self._grid[y][x])[0]
            stats = self.book.stats_for(glyph, legend.get(glyph))
            n += 1
            unknown += stats is None
            worst = max(worst, self.book.threat(stats, hp))
            if getattr(self.env, "area", "Hall") == "Hall" and self.book.impossible_here(
                    stats, getattr(self.env, "best_floor", 1)):      # strategy.txt: treat it as a Mimic
                worst = max(worst, self.book.threat(self.book.get("mimic"), hp))
        return worst, (unknown / n if n else 0.0)

    # observation -----------------------------------------------------------------------
    def _scalars(self, state):
        e = self.env
        ui = state.get("ui") or {}
        hp, mx = ui.get("hp", 30), max(1, ui.get("max_hp", 30))
        scan = F.scan(self._grid)
        n_mon = len(scan["monsters"])
        n_alert = sum(1 for m in scan["monsters"] if m[2])
        threat, unknown_near = self.monster_threat(scan, hp, state)
        self.near_threat = threat
        pending = F.offering_pending(e)
        cap = max(1, getattr(e, "inv_capacity", 26))
        v = [
            hp / mx, mx / 100.0, ui.get("level", 1) / 20.0, getattr(e, "best_floor", ui.get("floor", 1)) / 20.0,
            float(ui.get("detected", False)), float(getattr(e, "has_rash", False)), float(getattr(e, "has_purity", False)),
            ui.get("ac", 10) / 30.0,
            float(getattr(e, "_last_screen_type", "") == "INVENTORY"),
            min(getattr(e, "_inv_streak", 0), 40) / 40.0,
            getattr(e, "inv_count", 0) / cap,
            min(getattr(getattr(e, "enchants", None), "best", 0.0), 20.0) / 20.0,
            min(n_mon, 8) / 8.0, min(n_alert, 4) / 4.0,
            min(getattr(e, "floor_steps", 0), 1000) / 1000.0,
            float(bool(scan["stairs"])), float(bool(scan["items"])), float(bool(scan["altars"])),
            min(ui.get("purity", 0), 10) / 10.0, float(getattr(e, "prayers", 0) > 0), float(pending),
            threat, unknown_near,
            min(ui.get("noise", 0), 7) / 7.0, float(getattr(e, "stairs_locked", False)),
            float(getattr(e, "crystals", 0) > 0),
            float(bool(scan["zone_monsters"])), float(scan["player_on_altar"]),
        ]
        assert len(v) == N_SCALARS
        prev = np.zeros(self.n_actions, np.float32)
        if self._prev_action >= 0:
            prev[self._prev_action] = 1.0
        goal = np.zeros(self.n_goals + 1, np.float32)
        if self.goal >= 0:
            goal[self.goal] = 1.0
            goal[-1] = self.goal_age
        return np.concatenate([np.clip(np.array(v, np.float32), -1.0, 1.0), prev, goal])

    def _obs(self, state):
        if state.get("screen_type") == "GAMEPLAY" and state.get("map"):
            self._grid = state["map"]
        self.last_state = state
        return {"map": F.map_planes(self._grid), "vec": self._scalars(state)}

    # gym API ---------------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._grid, self._prev_action = [], -1
        state = self.env.reset()
        if self.nurse:
            self.nurse.reset()
        self.env._nurse_check = None
        self.telemetry.publish(self.env, state)
        return self._obs(state), {}

    def step(self, action):
        if self.telemetry.profile is None:
            return self._step(action)
        return self.telemetry.timed(self._step, action)

    def _step(self, action):
        action = int(action)
        state, reward, done, info = self.env.step(action)
        if self.nurse:
            key = getattr(self.env, "_last_action", action)
            check = self.env._nurse_check = self.nurse.step(self.last_state, key, state)
            if check:
                info["dry_nurse"] = check
                print(f"[Dry Nurse {self.nurse_mode}] {check}", flush=True)
                if not done and self.nurse_mode == "reset" and check["flags"] & 8:
                    done = self.env.truncated = True
                    self.env._terminal_record = dict(outcome="dry_nurse", truncated=True, dry_nurse=check)
                    info.update(self.env._terminal_record)
                    self.env._voyeur_event("truncated")
        self._prev_action = action
        truncated = bool(done and info.get("truncated"))
        terminated = bool(done and not truncated)
        self.telemetry.publish(self.env, state, action, float(reward), done, truncated)
        return self._obs(state), float(reward), terminated, truncated, info
