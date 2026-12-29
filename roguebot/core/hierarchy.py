"""Two levels of control: a slow *manager* picks a goal, a fast *worker* plays the turns.

  manager (long-term strategy)   chooses one of six goals every few dozen steps:
                                 EXPLORE, DESCEND, LOOT, GEAR, RECOVER, ALTAR
  worker  (moment to moment)     one recurrent policy over the primitive actions, told the
                                 current goal in its observation and rewarded for progress on it

Why: a flat policy has to discover "find the stairs, but heal first, and equip what you picked up"
from a -200 death and a +50 level-up. Here the goal tells the worker what to do now, the
shaping reward gives it dense feedback for that goal, and the manager only has to learn *which goal
when*, a much shorter decision problem (one choice per ~50 steps).

Pieces
  Goal, Facts, read_facts()   what the manager looks at (all from the parsed screen)
  GoalShaper                  per-goal intrinsic reward + "goal reached" detection
  HeuristicManager            readable rules; the default manager and the teacher
  GoalWorkerEnv               stage 1: trains the worker. Goals come from the heuristic manager,
                              mixed with random ones so the worker learns every skill
  ManagerEnv                  stage 2: trains a learned manager (PPO) on goal-level steps with the
                              worker frozen; its reward is the plain game reward
"""
import json
from collections import Counter
import os
import random
import re
from dataclasses import dataclass, field
from enum import IntEnum

from roguebot.compat import gym
import numpy as np
from roguebot.compat import spaces

from roguebot.core import features as F


class Goal(IntEnum):
    EXPLORE = 0     # uncover the map
    DESCEND = 1     # reach the stairs and take them
    LOOT = 2        # walk to items and pick them up
    GEAR = 3        # equip / use / drop things in the inventory
    RECOVER = 4     # get HP back (rest, stay out of reach)
    ALTAR = 5       # go to an altar


N_GOALS = len(Goal)

# steps a goal may run before the manager is asked again
GOAL_BUDGET = {Goal.EXPLORE: 96, Goal.DESCEND: 64, Goal.LOOT: 48, Goal.GEAR: 12, Goal.RECOVER: 64, Goal.ALTAR: 48}


@dataclass
class Facts:
    hp: int = 30
    max_hp: int = 30
    level: int = 1
    floor: int = 1
    inv_count: int = 0
    inv_capacity: int = 26
    enchant: float = 0.0
    gear_score: float = 0.0
    prayers: int = 0                 # times we knelt at an altar on this floor
    death_pending: bool = False      # an altar demanded a death and has not accepted one yet
    altar_done: bool = False
    pee_ready: bool = False          # the altar wants urine and the bladder is ready
    locked: bool = False             # the descent needs a crystal
    crystals: int = 0
    threat: float = 0.0              # worst hit of a nearby monster / current HP
    floor_steps: int = 0
    scan: dict = field(default_factory=lambda: F.scan([]))

    @property
    def hp_frac(self):
        return self.hp / max(1, self.max_hp)

    @property
    def player(self):
        return self.scan["player"]

    def dist(self, key):
        return F.nearest(self.player, self.scan[key])

    @property
    def threatened(self):
        """An alerted monster is next to the player."""
        p = self.player
        return p is not None and any(m[2] and F.chebyshev(p, m[:2]) <= 1 for m in self.scan["monsters"])

    @property
    def monsters_near(self):
        p = self.player
        return p is not None and any(F.manhattan(p, m[:2]) <= 6 for m in self.scan["monsters"])


def read_facts(wrapper):
    """Facts from a MonsterLilyGymWrapper (works with the real env and with test doubles)."""
    e, st = wrapper.env, wrapper.last_state
    ui = st.get("ui") or {}
    gs = getattr(e, "equipped_score", {}) or {}
    return Facts(
        hp=ui.get("hp", 30), max_hp=ui.get("max_hp", 30), level=ui.get("level", 1),
        floor=getattr(e, "best_floor", ui.get("floor", 1)),
        inv_count=getattr(e, "inv_count", 0), inv_capacity=getattr(e, "inv_capacity", 26),
        enchant=float(getattr(getattr(e, "enchants", None), "best", 0.0)),
        gear_score=float(sum(gs.values())) if gs else 0.0,
        prayers=getattr(e, "prayers", 0), altar_done=getattr(e, "altar_done", False),
        death_pending=getattr(e, "altar_requirement", None) == "death" and not getattr(e, "altar_done", False),
        pee_ready=F.offering_pending(e) and getattr(e, "altar_requirement", None) == "urine",
        locked=getattr(e, "stairs_locked", False), crystals=getattr(e, "crystals", 0),
        threat=getattr(wrapper, "near_threat", 0.0),
        floor_steps=getattr(e, "floor_steps", 0), scan=F.scan(wrapper._grid))


# ------------------------------------------------------------------------------------------
class GoalShaper:
    """Dense reward for the active goal, plus a 'goal reached' signal that ends it early.

    Distance terms are potential differences (reward = scale * (phi_now - phi_before)), so walking
    towards the target and away again nets zero: the worker cannot farm them.
    """

    def __init__(self, scale=0.1, bonus=5.0):
        self.scale, self.bonus = scale, bonus
        self.goal, self.start, self.prev = None, None, None

    def begin(self, goal, facts):
        self.goal, self.start, self.prev = Goal(goal), facts, facts

    def _potential(self, f):
        if self.goal == Goal.ALTAR and f.death_pending and f.prayers > 0:
            # a death demand counts a kill on the altar tile or any of its 8 neighbours: go for a monster that
            # is already in that zone, else stay near the altar so that monsters come into it
            d = F.nearest(f.player, f.scan["zone_monsters"] or f.scan["altars"])
            return None if d is None else -float(d)
        key = {Goal.DESCEND: "stairs", Goal.LOOT: "items", Goal.ALTAR: "altars"}.get(self.goal)
        d = f.dist(key) if key else None
        return None if d is None else -float(d)

    def step(self, f):
        """-> (reward, reached). Call once per low-level step with the new Facts."""
        g, r, reached = self.goal, 0.0, False
        p0, p1 = self._potential(self.prev), self._potential(f)
        if p0 is not None and p1 is not None:
            r += self.scale * (p1 - p0)
        if g == Goal.DESCEND and f.floor > self.start.floor:
            r, reached = r + self.bonus, True
        elif g == Goal.DESCEND and f.locked and f.crystals < self.start.crystals:
            r += 3.0                                 # a crystal was used on the locked descent
        elif g == Goal.LOOT and f.inv_count > self.start.inv_count:
            r, reached = r + self.bonus, True
        elif g == Goal.RECOVER:
            r += 5.0 * max(0.0, f.hp_frac - self.prev.hp_frac)
            if f.hp_frac >= 0.9:
                r, reached = r + 2.0, True
        elif g == Goal.GEAR and (f.gear_score != self.start.gear_score or f.enchant > self.start.enchant
                                 or f.inv_count < self.start.inv_count):
            r, reached = r + 3.0, True
        elif g == Goal.ALTAR:
            # Real flow: stand on the altar and press space ("You kneel to pray"), read the demand
            # ("She yearns for death"), then kill a monster on the altar ("The goddess accepts ...").
            if f.prayers > self.start.prayers:
                r, reached = r + 3.0, True
            elif f.altar_done and not self.start.altar_done:
                r, reached = r + 5.0, True
        self.prev = f
        return r, reached


# ------------------------------------------------------------------------------------------
class HeuristicManager:
    """Readable priority rules. Replace or fine-tune with ManagerEnv once the worker is good."""

    def __init__(self, low_hp=0.4, items_while_monsters=False, min_floor_steps=150, descend_hp=0.6):
        self.low_hp, self.items_while_monsters = low_hp, items_while_monsters
        self.min_floor_steps, self.descend_hp = min_floor_steps, descend_hp
        self.gear_checked_at = -1               # inventory size at the last GEAR goal
        self.last_floor = 1

    def reset(self):
        self.gear_checked_at, self.last_floor = -1, 1

    def choose(self, f: Facts):
        if f.floor != self.last_floor:                         # new floor: look at the bag again
            self.last_floor, self.gear_checked_at = f.floor, -1
        if f.hp_frac < self.low_hp:
            return Goal.RECOVER
        calm = not f.monsters_near
        if calm and f.inv_count != self.gear_checked_at and f.inv_count > 0:
            self.gear_checked_at = f.inv_count                 # one GEAR pass per bag change
            return Goal.GEAR
        if f.scan["items"] and f.inv_count < f.inv_capacity and (calm or self.items_while_monsters):
            return Goal.LOOT
        d_altar = f.dist("altars")
        if d_altar is not None and d_altar <= 8 and (
                (f.prayers == 0 and calm) or (f.death_pending and not f.altar_done) or f.pee_ready):
            return Goal.ALTAR                # pray; fight next to it for a death demand; pee on it for urine
        if f.scan["stairs"] and f.hp_frac >= self.descend_hp and f.floor_steps >= self.min_floor_steps \
                and (not f.locked or f.crystals > 0):            # a locked descent needs a crystal first
            return Goal.DESCEND
        return Goal.EXPLORE

    def interrupt(self, f: Facts, goal):
        """True when the running goal must be dropped now (cheap check every step)."""
        return goal != Goal.RECOVER and f.hp_frac < self.low_hp * 0.75 and f.threatened


# ------------------------------------------------------------------------------------------
class GoalWorkerEnv(gym.Wrapper):
    """Stage 1: the worker's training env. Goals are re-chosen on completion, timeout or interrupt."""

    def __init__(self, env, manager=None, p_random=0.3, shaper=None):
        super().__init__(env)
        self.manager = manager or HeuristicManager()
        self.p_random = float(os.environ.get("P_RANDOM_GOAL", p_random))
        self.shaper = shaper or GoalShaper()
        self.goal, self.age = Goal.EXPLORE, 0

    def _pick(self, facts):
        if random.random() < self.p_random:
            return Goal(random.randrange(N_GOALS))
        return Goal(self.manager.choose(facts))

    def _set(self, goal, facts):
        self.goal, self.age = goal, 0
        self.shaper.begin(goal, facts)
        self.env.set_goal(goal, 0.0)

    def reset(self, **kw):
        self.manager.reset()
        obs, info = self.env.reset(**kw)
        f = read_facts(self.env)
        self._set(self._pick(f), f)
        return self.env._obs(self.env.last_state), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        f = read_facts(self.env)
        ir, reached = self.shaper.step(f)
        self.age += 1
        info.update(goal=int(self.goal), goal_reached=reached, intrinsic=ir)
        if term or trunc:
            return obs, r + ir, term, trunc, info
        if reached or self.age >= GOAL_BUDGET[self.goal] or self.manager.interrupt(f, self.goal):
            self._set(self._pick(f), f)
        else:
            self.env.set_goal(self.goal, self.age / GOAL_BUDGET[self.goal])
        return self.env._obs(self.env.last_state), r + ir, term, trunc, info


# ------------------------------------------------------------------------------------------
MANAGER_OBS = 14 + N_GOALS + 3


def manager_obs(f: Facts, last_goal, last_reached, last_len):
    p = f.scan
    known = p["known"] / float(F.MAP_H * F.MAP_W)
    v = [f.hp_frac, f.level / 20.0, f.floor / 20.0, f.inv_count / max(1, f.inv_capacity),
         min(f.enchant, 20.0) / 20.0, min(f.floor_steps, 1000) / 1000.0,
         min(len(p["monsters"]), 8) / 8.0, min(sum(1 for m in p["monsters"] if m[2]), 4) / 4.0,
         float(bool(p["stairs"])), float(bool(p["items"])), float(bool(p["altars"])), known,
         f.threat, float(f.death_pending)]
    g = np.zeros(N_GOALS, np.float32)
    if last_goal is not None:
        g[int(last_goal)] = 1.0
    tail = [float(last_reached), min(last_len / 96.0, 1.0), float(f.threatened)]
    return np.clip(np.array(v + list(g) + tail, np.float32), 0.0, 1.0)


def load_worker(path):
    """Load a trained worker. models/<name>.json records which algorithm saved it."""
    algo = "RecurrentPPO"
    stem = os.path.splitext(path)[0]
    # checkpoints (worker_30000_steps.zip) share the metadata of their run (worker_final.json)
    meta = next((m for m in (stem + ".json", re.sub(r"_\d+_steps$", "_final", stem) + ".json") if os.path.exists(m)), None)
    if meta:
        algo = json.load(open(meta)).get("algo", algo)
    if algo == "RecurrentPPO":
        from sb3_contrib import RecurrentPPO
        return RecurrentPPO.load(path, device="cpu")
    from stable_baselines3 import PPO
    return PPO.load(path, device="cpu")


class ManagerEnv(gym.Env):
    """Stage 2: one step = one goal. The frozen worker plays up to GOAL_BUDGET low-level steps.

    Reward is the plain game reward summed over those steps (no goal shaping), so the manager is
    optimised for what the game pays, not for what the worker was taught to like.
    """
    metadata = {"render_modes": []}

    def __init__(self, low_env, worker, shaper=None):
        super().__init__()
        self.low, self.worker = low_env, worker
        if hasattr(worker, "action_space") and (worker.action_space != low_env.action_space
                                                or worker.observation_space != low_env.observation_space):
            raise ValueError("Frozen worker spaces mismatch. Check action count and observation size.")
        self.shaper = shaper or GoalShaper()
        self.observation_space = spaces.Box(0.0, 1.0, (MANAGER_OBS,), np.float32)
        self.action_space = spaces.Discrete(N_GOALS)
        self._obs, self._lstm, self._first = None, None, True
        self.last_goal, self.last_reached, self.last_len = None, False, 0
        self.helper = HeuristicManager()          # only for its interrupt rule

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._obs, _ = self.low.reset()
        self._lstm, self._first = None, True
        self.last_goal, self.last_reached, self.last_len = None, False, 0
        return manager_obs(read_facts(self.low), None, False, 0), {}

    def _act(self):
        action, self._lstm = self.worker.predict(self._obs, state=self._lstm,
                                                 episode_start=np.array([self._first]), deterministic=False)
        self._first = False
        return int(action)

    def step(self, goal):
        goal = Goal(int(goal))
        f = read_facts(self.low)
        self.shaper.begin(goal, f)
        total, reached, n, term, trunc, info = 0.0, False, 0, False, False, {}
        counts = Counter()
        budget = GOAL_BUDGET[goal]
        while n < budget:
            self.low.set_goal(goal, n / budget)
            self._obs = self.low._obs(self.low.last_state)
            self._obs, r, term, trunc, info = self.low.step(self._act())
            counts.update(info.get("input_counts", {}))
            total += r
            n += 1
            f = read_facts(self.low)
            _, reached = self.shaper.step(f)
            if term or trunc or reached or self.helper.interrupt(f, goal):
                break
        self.last_goal, self.last_reached, self.last_len = goal, reached, n
        info = dict(info, goal=int(goal), goal_reached=reached, low_steps=n, input_counts=dict(counts))
        return manager_obs(f, goal, reached, n), float(total), term, trunc, info
