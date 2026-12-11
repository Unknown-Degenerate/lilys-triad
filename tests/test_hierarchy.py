"""Logic tests for the reward fixes, map features, goal shaping, manager and wrappers.

No game, no torch needed:   python3 -m pytest -q tests     (or run this file directly)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from gym_wrapper import MonsterLilyGymWrapper                      # noqa: E402
from roguebot.adapters.monster_lily_env import MonsterLilyEnv      # noqa: E402
from roguebot.core import features as F                            # noqa: E402
from roguebot.core.hierarchy import (GOAL_BUDGET, Facts, Goal, GoalShaper, GoalWorkerEnv,  # noqa: E402
                                     HeuristicManager, ManagerEnv, manager_obs, read_facts)

PX, PY = 13, 6


def grid(**cells):
    g = [[" "] * F.MAP_W for _ in range(F.MAP_H)]
    g[PY][PX] = "@"
    for k, v in cells.items():
        x, y = (int(t) for t in k[1:].split("_"))
        g[y][x] = v
    return g


class FakeGame:
    """Stands in for MonsterLilyEnv: stairs 8 columns to the right; RIGHT walks towards them."""
    num_actions = 13

    def __init__(self, truncate_at=None):
        self.truncate_at, self.enchants = truncate_at, type("E", (), {"best": 0.0})()
        self.inv_count, self.floor_steps, self.best_floor, self.equipped_score = 0, 0, 1, {}

    def _state(self):
        g = grid() if self.sx is None else grid(**{f"c{self.sx}_{PY}": ">"})
        return {"screen_type": "GAMEPLAY", "map": g, "ui": {"hp": 30, "max_hp": 30, "level": 1, "floor": self.best_floor}}

    def reset(self):
        self.sx, self.t, self.best_floor = PX + 8, 0, 1
        return self._state()

    def step(self, a):
        self.t += 1
        self.floor_steps += 1
        if a == 3 and self.sx is not None:
            self.sx -= 1
            if self.sx == PX:
                self.best_floor, self.sx, self.floor_steps = 2, None, 0
        info = {}
        done = bool(self.truncate_at and self.t >= self.truncate_at)
        if done:
            info["truncated"] = True
        return self._state(), -0.05, done, info


# ---------------------------------------------------------------- features
def test_planes_keep_alert_colour_and_scroll_ambiguity():
    g = grid(a3_3="a_alerted", b4_3="b", c5_3="?", d6_3="f")
    p = F.map_planes(g)
    assert p.shape == (F.N_PLANES, F.MAP_H, F.MAP_W)
    assert p[F.PLANES.index("monster_alerted"), 3, 3] == 1 and p[F.PLANES.index("monster"), 4 - 1, 4] == 1
    assert p[F.PLANES.index("item_symbol"), 3, 5] == 1 and p[F.PLANES.index("unknown"), 3, 5] == 1
    assert p[F.PLANES.index("fountain"), 3, 6] == 1          # 'f' is terrain, not a monster
    assert p.sum(axis=0).min() >= 1                          # every cell is in some plane


# ---------------------------------------------------------------- reward fixes (env logic, no game)
def bare_env():
    e = object.__new__(MonsterLilyEnv)
    e.r_depth, e.r_explore, e.r_stairs_seen, e.max_floor_jump = 25.0, 0.02, 1.0, 2
    e.best_floor, e._floor_pending, e.under_tile = 1, None, " "
    e._new_floor_trackers()
    return e


def test_tile_under_player_is_tracked():
    e = bare_env()
    e._track_under("RIGHT", grid(c14_6="f"))
    assert e.under_tile == "f"
    e._track_under("RIGHT", grid(c14_6="#"))                  # wall: no move
    assert e.under_tile == "f"
    e._track_under("RIGHT", grid(c14_6="a"))                  # monster: attack, no move
    assert e.under_tile == "f"
    e._track_under("LEFT", grid(c12_6="_"))
    assert e.under_tile == "_"
    e._track_under("WAIT", grid(c12_6="."))                   # not a move
    assert e.under_tile == "_"


def test_depth_reward_pays_once_and_ignores_ocr_slips():
    e = bare_env()
    ui = lambda f: {"floor": f}
    assert e._floor_progress(ui(1), grid()) == 0
    assert e._floor_progress(ui(7), grid()) == 0              # misread: too big a jump
    assert e._floor_progress(ui(2), grid()) == 0              # first sighting: wait for confirmation
    assert abs(e._floor_progress(ui(2), grid()) - 25.0) < 1e-9
    assert e._floor_progress(ui(2), grid()) == 0              # already paid
    assert e._floor_progress(ui(1), grid()) == 0              # going back up pays nothing
    assert e.best_floor == 2


def test_exploration_is_a_high_water_mark_and_stairs_pay_once():
    e = bare_env()
    ui = {"floor": 1}
    e._floor_progress(ui, grid())                             # baseline
    r1 = e._floor_progress(ui, grid(c1_1=".", c2_1=".", c3_1=".")) # 3 new cells
    assert abs(r1 - 0.06) < 1e-9
    assert e._floor_progress(ui, grid()) == 0                 # fewer known cells: nothing
    assert e._floor_progress(ui, grid(c1_1=".", c2_1=".", c3_1=".")) == 0   # back to the same count: nothing
    r2 = e._floor_progress(ui, grid(c1_1=".", c2_1=".", c3_1=".", c9_9=">"))
    assert abs(r2 - (0.02 + 1.0)) < 1e-9
    assert e._floor_progress(ui, grid(c1_1=".", c2_1=".", c3_1=".", c9_9=">")) == 0


# ---------------------------------------------------------------- shaping and manager
def facts(**kw):
    g = kw.pop("grid", grid())
    return Facts(scan=F.scan(g), **kw)


def test_distance_shaping_cannot_be_farmed():
    s = GoalShaper()
    s.begin(Goal.DESCEND, facts(grid=grid(c20_6=">")))
    closer, _ = s.step(facts(grid=grid(c19_6=">")))
    back, _ = s.step(facts(grid=grid(c20_6=">")))
    assert closer > 0 > back and abs(closer + back) < 1e-9
    _, reached = s.step(facts(grid=grid(), floor=2))
    assert reached


def test_manager_priorities():
    m = HeuristicManager()
    assert m.choose(facts(hp=5)) == Goal.RECOVER
    assert m.choose(facts(inv_count=3)) == Goal.GEAR           # new bag contents, calm
    assert m.choose(facts(inv_count=3, grid=grid(c20_6="%"))) == Goal.LOOT
    assert m.choose(facts(inv_count=3, grid=grid(c20_6=">"), floor_steps=10)) == Goal.EXPLORE   # too early to leave
    assert m.choose(facts(inv_count=3, grid=grid(c20_6=">"), floor_steps=500)) == Goal.DESCEND
    hurt = facts(hp=8, grid=grid(c14_6="s_alerted"))
    assert m.interrupt(hurt, Goal.LOOT) and not m.interrupt(hurt, Goal.RECOVER)


# ---------------------------------------------------------------- wrappers
def test_gym_wrapper_obs_and_truncation():
    w = MonsterLilyGymWrapper(FakeGame(truncate_at=3))
    obs, _ = w.reset()
    assert w.observation_space["map"].contains(obs["map"]) and w.observation_space["vec"].contains(obs["vec"])
    for i in range(3):
        obs, r, term, trunc, _ = w.step(4)
    assert trunc and not term                                   # time limit is truncation, not death
    w.set_goal(Goal.DESCEND, 0.5)
    assert w._obs(w.last_state)["vec"][-(len(Goal) + 1) + Goal.DESCEND] == 1.0


def test_goal_worker_reaches_goal_and_switches():
    w = GoalWorkerEnv(MonsterLilyGymWrapper(FakeGame()), p_random=0.0,
                      manager=HeuristicManager(min_floor_steps=0))
    w.reset()
    assert w.goal == Goal.DESCEND                                # stairs in view, nothing else to do
    total, reached = 0.0, False
    for _ in range(12):
        _, r, term, trunc, info = w.step(3)
        total += r
        reached |= info["goal_reached"]
    assert reached and total > 5.0                               # bonus + distance shaping
    assert info["goal"] != Goal.DESCEND or w.age < GOAL_BUDGET[Goal.DESCEND]


class DummyWorker:
    def predict(self, obs, state=None, episode_start=None, deterministic=False):
        return 3, state


def test_manager_env_runs_worker_for_one_goal():
    m = ManagerEnv(MonsterLilyGymWrapper(FakeGame()), DummyWorker())
    obs, _ = m.reset()
    assert obs.shape == m.observation_space.shape
    obs, r, term, trunc, info = m.step(Goal.DESCEND)
    assert info["goal_reached"] and info["low_steps"] == 8 and r < 0 and m.observation_space.contains(obs)
    assert manager_obs(read_facts(m.low), Goal.DESCEND, True, 8).shape == (m.observation_space.shape[0],)
    np.testing.assert_allclose(obs[14 + Goal.DESCEND], 1.0)


if __name__ == "__main__":
    fails = 0
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            try:
                f()
                print("PASS", n)
            except AssertionError:
                fails += 1
                import traceback; traceback.print_exc()
                print("FAIL", n)
    sys.exit(1 if fails else 0)


# ---------------------------------------------------------------- altar zone (3x3 around the altar tile)
RING = "\ue000"


def altar_grid(centre=(10, 5), occupied=None, extra=None):
    """A ring of ornaments around a hidden altar tile; `occupied` replaces some cells (monsters / player)."""
    g = grid()
    g[PY][PX] = " "                                            # no player at the usual cell unless asked for
    cx, cy = centre
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if (dx, dy) != (0, 0):
                g[cy + dy][cx + dx] = RING
    for (x, y), glyph in (occupied or {}).items():
        g[y][x] = glyph
    for (x, y), glyph in (extra or {}).items():
        g[y][x] = glyph
    return g


def test_altar_zone_is_deduced_even_when_the_tile_is_hidden():
    s = F.scan(altar_grid(occupied={(10, 5): "b_alerted"}))                       # monster on the altar tile
    assert s["altars"] == [(10, 5)] and len(s["zone_monsters"]) == 1
    s = F.scan(altar_grid(occupied={(9, 4): "k", (11, 6): "s_alerted", (10, 6): "@"}))   # 3 ring cells taken
    assert s["altars"] == [(10, 5)] and len(s["zone_monsters"]) == 2 and s["player_in_zone"]
    s = F.scan(altar_grid(extra={(14, 5): "k"}))                                     # a monster outside the zone
    assert s["zone_monsters"] == [] and not s["player_in_zone"]
    assert F.scan(grid(c3_3=RING, c4_3=RING))["altars"] == []                        # two ornaments are not an altar


def test_death_demand_shaping_leads_to_monsters_in_the_zone():
    near = F.scan(altar_grid(occupied={(11, 6): "k_alerted", (10, 8): "@"}))
    far = F.scan(altar_grid(occupied={(11, 6): "k_alerted", (10, 11): "@"}))
    s = GoalShaper()
    s.begin(Goal.ALTAR, Facts(scan=far, prayers=1, death_pending=True))
    r, _ = s.step(Facts(scan=near, prayers=1, death_pending=True))
    assert r > 0                                                      # closer to the monster standing in the zone
    s = GoalShaper()
    s.begin(Goal.ALTAR, Facts(scan=far, prayers=0, death_pending=False))
    assert s._potential(Facts(scan=near, prayers=0)) == -float(F.nearest((10, 8), [(10, 5)]))   # not prayed: the altar
