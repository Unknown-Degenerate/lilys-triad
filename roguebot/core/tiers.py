"""Three tiers: a PPO strategist on top of two recurrent PPO workers.

    Tier 1  STRATEGIST   PPO, MLP          what to do on this floor: EXPLORE, DESCEND, LOOT, FIGHT, RECOVER, FLEE,
                                           SPECIAL. Decides every ~60-200 game steps, or at once on an interrupt.
    Tier 2  TACTICIAN    RecurrentPPO      how to do it right now: one of 12 tactics (go to the frontier / stairs /
            (worker 1)   (LSTM)            item / special, take the stairs, pick up, attack, retreat, rest,
                                           interact, examine, use an item) + the target that tactic implies.
                                           Decides every few steps; its LSTM remembers the floor beyond the view.
    Tier 3  EXECUTOR     RecurrentPPO      the key presses: 8 moves, wait, rest, descend, pick up ... (the game's
            (worker 2)   (LSTM)            action set), told the tactic and the direction / distance to its target.

Each tier has a rule-based twin (Heuristic*) used (a) as the teacher while the tier below is trained, (b) as the
fallback in play when that tier has no trained model yet, so the bot plays from the first minute and gets better
as tiers are trained. Training goes bottom-up (executor -> tactician -> strategist), then rounds of fine-tuning:

    ExecutorEnv     gym env of primitive steps; tactics come from the heuristic tiers (+ random tactics);
                    reward = game reward + potential-based tactic shaping (cannot be farmed)
    TacticianEnv    one step = one tactic, run by the frozen executor for up to its budget
    StrategistEnv   one step = one strategy, run by the frozen tactician + executor
    HierarchicalAgent   play time: any mix of trained models and heuristics, plus the loop-guard instructions
"""
import os
import random
from enum import IntEnum

import numpy as np

from roguebot.compat import gym, spaces

from .facts import DIRS, Facts, bfs_step, cheb, flee_step


class Strategy(IntEnum):
    EXPLORE = 0
    DESCEND = 1
    LOOT = 2
    FIGHT = 3
    RECOVER = 4
    FLEE = 5
    SPECIAL = 6


class Tactic(IntEnum):
    EXPLORE_FRONTIER = 0
    GOTO_STAIRS = 1
    TAKE_STAIRS = 2
    GOTO_ITEM = 3
    PICK_UP = 4
    ATTACK = 5
    RETREAT = 6
    REST = 7
    GOTO_SPECIAL = 8
    INTERACT = 9
    EXAMINE = 10
    USE_ITEM = 11


N_STRAT, N_TACT = len(Strategy), len(Tactic)
STRAT_BUDGET = {Strategy.EXPLORE: 200, Strategy.DESCEND: 120, Strategy.LOOT: 80, Strategy.FIGHT: 60,
                Strategy.RECOVER: 120, Strategy.FLEE: 40, Strategy.SPECIAL: 80}
TACT_BUDGET = {Tactic.EXPLORE_FRONTIER: 24, Tactic.GOTO_STAIRS: 40, Tactic.TAKE_STAIRS: 3, Tactic.GOTO_ITEM: 24,
               Tactic.PICK_UP: 3, Tactic.ATTACK: 12, Tactic.RETREAT: 8, Tactic.REST: 20, Tactic.GOTO_SPECIAL: 30,
               Tactic.INTERACT: 4, Tactic.EXAMINE: 2, Tactic.USE_ITEM: 2}
N_CTX = N_STRAT + N_TACT + 4          # strategy, tactic, target dx, dy, has target, tactic age


# ============================================================================== memory shared by the tiers
class FloorMemory:
    """What the tiers remember about the current floor: where stairs / items / specials were last seen (the
    player glyph hides the tile it stands on)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.depth, self.stairs, self.items, self.specials = None, set(), set(), set()

    def update(self, f: Facts):
        if f is None:
            return
        if f.depth != self.depth:
            self.depth, self.stairs, self.items, self.specials = f.depth, set(), set(), set()
        self.stairs |= {tuple(p[:2]) for p in f.stairs}
        self.specials |= {tuple(p[:2]) for p in f.specials}
        vis = {tuple(p[:2]) for p in f.items}
        # items disappear from memory once their cell is seen empty (picked up / not there)
        self.items = {p for p in self.items if p in vis or p == f.player or p not in f.passable} | vis

    def forget(self, kind, pos):
        if pos is not None:
            getattr(self, kind).discard(tuple(pos))

    def on(self, f, kind):
        return f.player is not None and tuple(f.player) in getattr(self, kind)


def target_for(tactic, f: Facts, mem: FloorMemory):
    """The cell a tactic is about (None when it has no target)."""
    t = Tactic(tactic)
    if t == Tactic.EXPLORE_FRONTIER:
        return f.nearest(f.frontier())
    if t in (Tactic.GOTO_STAIRS, Tactic.TAKE_STAIRS):
        return f.nearest(list(mem.stairs) or f.stairs)
    if t in (Tactic.GOTO_ITEM, Tactic.PICK_UP):
        return f.nearest(list(mem.items) or f.items)
    if t in (Tactic.ATTACK, Tactic.RETREAT, Tactic.EXAMINE):
        return f.nearest(f.monsters)
    if t in (Tactic.GOTO_SPECIAL, Tactic.INTERACT):
        return f.nearest(list(mem.specials) or f.specials)
    return None


def context_vec(strategy, tactic, target, age, player):
    v = np.zeros(N_CTX, np.float32)
    if strategy is not None:
        v[int(strategy)] = 1.0
    if tactic is not None:
        v[N_STRAT + int(tactic)] = 1.0
    if target is not None and player is not None:
        v[N_STRAT + N_TACT] = np.clip((target[0] - player[0]) / 20.0, -1, 1)
        v[N_STRAT + N_TACT + 1] = np.clip((target[1] - player[1]) / 20.0, -1, 1)
        v[N_STRAT + N_TACT + 2] = 1.0
    v[N_STRAT + N_TACT + 3] = min(float(age), 1.0)
    return v


def with_context(obs, ctx):
    out = dict(obs)
    out["vec"] = np.concatenate([obs["vec"], ctx]).astype(np.float32)
    return out


def context_space(base_space):
    vec = base_space["vec"]
    return spaces.Dict({"map": base_space["map"],
                        "vec": spaces.Box(-1.0, 1.0, (vec.shape[0] + N_CTX,), np.float32)})


STRATEGIST_OBS = 16 + N_STRAT + 2


def strategist_vec(f: Facts, mem: FloorMemory, last, last_ok, danger):
    if f is None:
        f = Facts()
    v = [f.hp_frac, min(f.depth / 50.0, 1), min(f.level / 50.0, 1), min(len(f.near) / 8.0, 1),
         min(len(f.adjacent) / 8.0, 1), float(bool(mem.stairs or f.stairs)), float(bool(mem.items or f.items)),
         float(bool(mem.specials or f.specials)), float(bool(f.frontier())), min(f.floor_steps / 1500.0, 1),
         min(f.threat, 1.0), min(danger, 1.0), float(f.special_pending), float(f.locked), float(f.threatened),
         min(f.inv_count / 26.0, 1)]
    g = [0.0] * N_STRAT
    if last is not None:
        g[int(last)] = 1.0
    return np.clip(np.array(v + g + [float(last_ok), 1.0], np.float32), 0, 1)


# ============================================================================== heuristic tiers
class HeuristicStrategist:
    def __init__(self, descend_after=300):
        self.descend_after = int(os.environ.get("DESCEND_AFTER", descend_after))

    def choose(self, f: Facts, mem: FloorMemory, danger=0.0, banned=()):
        order = self._ranked(f, mem, danger)
        for s in order:
            if s not in banned:
                return s
        return Strategy.EXPLORE

    def _ranked(self, f, mem, danger):
        if f is None or f.player is None:
            return [Strategy.EXPLORE]
        out = []
        stairs = bool(mem.stairs or f.stairs)
        if danger >= 0.9 and f.near:                                    # learned: this monster kills us
            out += [Strategy.DESCEND, Strategy.FLEE] if stairs else [Strategy.FLEE]
        if f.hp_frac < 0.35 and f.near:
            out.append(Strategy.FLEE)
        if f.hp_frac < 0.5 and not f.near:
            out.append(Strategy.RECOVER)
        if f.adjacent:
            out.append(Strategy.FIGHT)
        if f.special_pending or (mem.specials and f.floor_steps < 50):
            out.append(Strategy.SPECIAL)
        if (mem.items or f.items) and not f.near:
            out.append(Strategy.LOOT)
        if stairs and f.hp_frac >= 0.6 and not f.locked and (f.floor_steps >= self.descend_after or not f.frontier()):
            out.append(Strategy.DESCEND)
        out += [Strategy.EXPLORE, Strategy.DESCEND if stairs else Strategy.LOOT, Strategy.RECOVER]
        return out

    def done(self, f: Facts, strategy, mem: FloorMemory):
        """The strategy has nothing left to do: choose again now instead of waiting for its budget."""
        if f is None:
            return False
        S = Strategy
        if strategy == S.FIGHT:
            return not f.near
        if strategy == S.LOOT:
            return not (mem.items or f.items)
        if strategy == S.RECOVER:
            return f.hp_frac >= 0.95
        if strategy == S.FLEE:
            return not f.near
        if strategy == S.SPECIAL:
            return not f.special_pending and not (mem.specials or f.specials)
        if strategy == S.EXPLORE:
            return not f.frontier()
        return False

    def interrupt(self, f: Facts, strategy, danger=0.0):
        if f is None:
            return False
        if strategy not in (Strategy.FLEE, Strategy.RECOVER) and f.hp_frac < 0.3 and f.near:
            return True
        if strategy not in (Strategy.FIGHT, Strategy.FLEE) and f.adjacent and any(m[3] for m in f.adjacent):
            return True
        return danger >= 0.9 and strategy not in (Strategy.FLEE, Strategy.DESCEND) and bool(f.near)


class HeuristicTactician:
    def choose(self, strategy, f: Facts, mem: FloorMemory):
        S, T = Strategy, Tactic
        s = Strategy(strategy)
        if f is None or f.player is None:
            return T.EXPLORE_FRONTIER
        on_stairs, on_item, on_special = mem.on(f, "stairs"), mem.on(f, "items"), mem.on(f, "specials")
        if s == S.DESCEND:
            return T.TAKE_STAIRS if on_stairs else T.GOTO_STAIRS if (mem.stairs or f.stairs) else T.EXPLORE_FRONTIER
        if s == S.LOOT:
            return T.PICK_UP if on_item else T.GOTO_ITEM if (mem.items or f.items) else T.EXPLORE_FRONTIER
        if s == S.FIGHT:
            return T.ATTACK if f.monsters else T.EXPLORE_FRONTIER
        if s == S.RECOVER:
            return T.RETREAT if f.near else T.REST
        if s == S.FLEE:
            if on_stairs:
                return T.TAKE_STAIRS
            st = f.nearest(list(mem.stairs) or f.stairs)
            m = f.nearest(f.monsters)
            if st is not None and (m is None or f.dist(st) < f.dist(m)):
                return T.GOTO_STAIRS
            return T.RETREAT
        if s == S.SPECIAL:
            return T.INTERACT if on_special else T.GOTO_SPECIAL if (mem.specials or f.specials) else T.EXPLORE_FRONTIER
        if f.frontier():
            return T.EXPLORE_FRONTIER
        return T.GOTO_STAIRS if (mem.stairs or f.stairs) else T.REST


class HeuristicExecutor:
    """Greedy path following: BFS on the known map."""

    def act(self, tactic, target, f: Facts, names):
        T = Tactic
        t = Tactic(tactic)
        idx = {n: i for i, n in enumerate(names)}

        def a(name, fallback="WAIT"):
            return idx.get(name, idx.get(fallback, 0))

        if f is None or f.player is None:
            return a("CANCEL", "WAIT") if random.random() < 0.3 else a(random.choice(list(DIRS)))
        if t == T.TAKE_STAIRS:
            return a("DESCEND")
        if t == T.PICK_UP:
            return a("PICKUP")
        if t == T.INTERACT:
            return a("WAIT")
        if t == T.EXAMINE:
            return a("EXAMINE", "WAIT")
        if t == T.USE_ITEM:
            return a("USE", "WAIT")
        if t == T.REST:
            return a("REST", "WAIT")
        if t == T.RETREAT:
            d = flee_step(f)
            return a(d) if d else a("WAIT")
        if t == T.ATTACK and target is not None and cheb(f.player, target) == 1:
            return a(next(k for k, v in DIRS.items() if v == (target[0] - f.player[0], target[1] - f.player[1])))
        if target is None:
            return a(random.choice(list(DIRS)))
        d = bfs_step(f, [target])
        return a(d) if d else a(random.choice(list(DIRS)))


# ============================================================================== shaping
class TacticShaper:
    """Intrinsic reward for the active tactic (potential differences: walking to the target and back nets zero)
    and the 'reached' test that ends a tactic early."""

    def __init__(self, scale=0.1, bonus=2.0):
        self.scale, self.bonus = scale, bonus
        self.t = self.start = self.prev = self.target = None

    def begin(self, tactic, f, target):
        self.t, self.start, self.prev, self.target = Tactic(tactic), f, f, target

    def _phi(self, f):
        T = Tactic
        if f is None or f.player is None:
            return None
        if self.t == T.RETREAT:
            m = f.nearest(f.monsters)
            return None if m is None else float(min(cheb(f.player, m), 8))
        if self.target is None or self.t in (T.REST, T.EXAMINE, T.USE_ITEM):
            return None
        return -float(cheb(f.player, self.target))

    def step(self, f):
        T = Tactic
        r, reached = 0.0, False
        p0, p1 = self._phi(self.prev), self._phi(f)
        if p0 is not None and p1 is not None:
            r += self.scale * (p1 - p0)
        s, t = self.start, self.t
        if f is not None and s is not None:
            if f.depth > s.depth:
                reached = t in (T.TAKE_STAIRS, T.GOTO_STAIRS)
                r += self.bonus if reached else 0.0
            elif t in (T.GOTO_STAIRS, T.GOTO_ITEM, T.GOTO_SPECIAL, T.EXPLORE_FRONTIER) and self.target is not None \
                    and f.player is not None and cheb(f.player, self.target) == 0:
                r, reached = r + self.bonus * 0.5, True
            elif t == T.PICK_UP and f.inv_count > s.inv_count:
                r, reached = r + self.bonus, True
            elif t == T.ATTACK and self.target is not None and not any(tuple(m[:2]) == tuple(self.target) for m in f.monsters) \
                    and not f.adjacent:
                r, reached = r + self.bonus, True
            elif t == T.REST:
                r += 2.0 * max(0.0, f.hp_frac - self.prev.hp_frac)
                reached = f.hp_frac >= 0.95
        self.prev = f
        return r, reached


# ============================================================================== model slots
class PolicySlot:
    """A trained SB3 model (recurrent or not) with its own LSTM state, or None (heuristic)."""

    def __init__(self, model=None, recurrent=False):
        self.model, self.recurrent = model, recurrent
        self.state, self.first = None, True

    @property
    def trained(self):
        return self.model is not None

    def reset(self):
        self.state, self.first = None, True

    def predict(self, obs, deterministic=False):
        if self.recurrent:
            a, self.state = self.model.predict(obs, state=self.state, episode_start=np.array([self.first]),
                                               deterministic=deterministic)
        else:
            a, _ = self.model.predict(obs, deterministic=deterministic)
        self.first = False
        return int(a)


def load_slot(path, recurrent):
    if not path or not os.path.exists(path):
        return PolicySlot(None, recurrent)
    if recurrent:
        from sb3_contrib import RecurrentPPO
        return PolicySlot(RecurrentPPO.load(path, device="cpu"), True)
    from stable_baselines3 import PPO
    return PolicySlot(PPO.load(path, device="cpu"), False)


# ============================================================================== play-time agent
class HierarchicalAgent:
    """Runs the three tiers on any env that has .facts() and .action_names. Models are optional per tier."""

    def __init__(self, strategist=None, tactician=None, executor=None, encounters=None, log=print):
        self.slots = {"strategist": strategist or PolicySlot(), "tactician": tactician or PolicySlot(None, True),
                      "executor": executor or PolicySlot(None, True)}
        self.h_strat, self.h_tact, self.h_exec = HeuristicStrategist(), HeuristicTactician(), HeuristicExecutor()
        self.enc, self.log = encounters, log
        self.mem = FloorMemory()
        self.reset()

    def reset(self):
        for s in self.slots.values():
            s.reset()
        self.mem.reset()
        self.strategy = self.tactic = self.target = None
        self.s_age = self.t_age = 0
        self.banned, self.ban_left = set(), 0
        self.perturb, self.queue = 0, []
        self.last_ok = False
        self.shaper = TacticShaper()

    def describe(self):
        return {k: ("model" if v.trained else "rules") for k, v in self.slots.items()}

    def _danger(self, f):
        if not self.enc or f is None or not f.near:
            return 0.0
        return max(self.enc.danger(m[2], f.depth, f.level) for m in f.near)

    def instruct(self, instr):
        """Loop-guard instructions."""
        if not instr:
            return
        kind = instr[0]
        if kind == "perturb":
            self.perturb = instr[1]
        elif kind == "replan":
            if self.strategy is not None:
                self.banned, self.ban_left = {self.strategy}, 150
            self.strategy = self.tactic = None
        elif kind == "escape":
            self.queue = ["CANCEL", "CANCEL", "CONFIRM", "CANCEL"]
            self.strategy = self.tactic = None

    def act(self, obs, env):
        names = env.action_names
        f = env.facts()
        self.mem.update(f)
        if self.ban_left > 0:
            self.ban_left -= 1
            if self.ban_left == 0:
                self.banned = set()
        if self.queue:
            n = self.queue.pop(0)
            return names.index(n) if n in names else 0
        if self.perturb > 0:
            self.perturb -= 1
            moves = [i for i, n in enumerate(names) if n in DIRS]
            return random.choice(moves or list(range(len(names))))
        danger = self._danger(f)
        if f is not None and danger > 0:
            f.danger = danger
        # tier 1
        if (self.strategy is None or self.s_age >= STRAT_BUDGET[self.strategy]
                or self.h_strat.interrupt(f, self.strategy, danger) or self.h_strat.done(f, self.strategy, self.mem)):
            if self.slots["strategist"].trained:
                s = Strategy(self.slots["strategist"].predict(strategist_vec(f, self.mem, self.strategy, self.last_ok, danger)))
                if s in self.banned:
                    s = self.h_strat.choose(f, self.mem, danger, self.banned)
            else:
                s = self.h_strat.choose(f, self.mem, danger, self.banned)
            self.strategy, self.s_age, self.tactic = s, 0, None
        # tier 2
        reached = False
        if self.tactic is not None:
            _, reached = self.shaper.step(f)
        if self.tactic is None or reached or self.t_age >= TACT_BUDGET[self.tactic]:
            self.last_ok = reached
            if self.tactic in (Tactic.PICK_UP,) and f is not None:
                self.mem.forget("items", f.player)          # tried: do not pick up the same spot forever
            if self.tactic in (Tactic.INTERACT,) and f is not None and not f.special_pending:
                self.mem.forget("specials", f.player)
            if self.slots["tactician"].trained:
                ctx = context_vec(self.strategy, self.tactic, self.target, 0.0, f.player if f else None)
                t = Tactic(self.slots["tactician"].predict(with_context(obs, ctx)))
            else:
                t = self.h_tact.choose(self.strategy, f, self.mem)
            self.tactic, self.t_age = t, 0
            self.target = target_for(t, f, self.mem) if f else None
            self.shaper = TacticShaper()
            self.shaper.begin(t, f, self.target)
        # tier 3
        if self.slots["executor"].trained:
            ctx = context_vec(self.strategy, self.tactic, self.target, self.t_age / TACT_BUDGET[self.tactic],
                              f.player if f else None)
            a = self.slots["executor"].predict(with_context(obs, ctx))
        else:
            a = self.h_exec.act(self.tactic, self.target, f, names)
        self.s_age += 1
        self.t_age += 1
        return a


# ============================================================================== training envs
def _set_evaluation_labels(env, strategy, tactic):
    """Forward tier labels through Monitor/Wrapper to the low-level evaluation probe."""
    setter = getattr(env, "set_evaluation_labels", None)
    if setter is not None:
        setter(strategy, tactic)


class ExecutorEnv(gym.Wrapper):
    """Tier 3 training: primitive steps. Strategy / tactic come from the heuristics (p_random random tactics so
    every tactic is practised). Reward = game reward + tactic shaping."""

    def __init__(self, env, p_random=None, focus=None):
        super().__init__(env)
        self.observation_space = context_space(env.observation_space)
        self.p_random = float(os.environ.get("P_RANDOM_TACTIC", 0.25 if p_random is None else p_random))
        self.h_strat, self.h_tact = HeuristicStrategist(), HeuristicTactician()
        self.mem, self.shaper = FloorMemory(), TacticShaper()
        self.focus = focus                     # retrain curriculum: name of the monster to practise against

    def _pick(self, f):
        self.strategy = self.h_strat.choose(f, self.mem)
        t = Tactic(random.randrange(N_TACT)) if random.random() < self.p_random else self.h_tact.choose(self.strategy, f, self.mem)
        self.tactic, self.age = t, 0
        self.target = target_for(t, f, self.mem) if f else None
        self.shaper.begin(t, f, self.target)

    def _obs(self, obs, f):
        return with_context(obs, context_vec(self.strategy, self.tactic, self.target, self.age / TACT_BUDGET[self.tactic],
                                             f.player if f else None))

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self.mem.reset()
        f = self.env.facts()
        self.mem.update(f)
        self._pick(f)
        _set_evaluation_labels(self.env, self.strategy, self.tactic)
        return self._obs(obs, f), info

    def step(self, action):
        _set_evaluation_labels(self.env, self.strategy, self.tactic)
        obs, r, term, trunc, info = self.env.step(action)
        f = self.env.facts()
        self.mem.update(f)
        ir, reached = self.shaper.step(f)
        if self.focus and f is not None and any(m[2] == self.focus for m in f.near):
            # curriculum for a monster that keeps killing us: surviving near it pays, losing HP to it costs more
            ir += 0.05 + (-0.5 if f.hp_frac < 0.3 else 0.0)
        self.age += 1
        replan = info.get("loop_instruction", (None,))[0] == "replan"
        info.update(tactic=int(self.tactic), tactic_reached=reached, intrinsic=ir)
        if not (term or trunc) and (replan or reached or self.age >= TACT_BUDGET[self.tactic]):
            if self.tactic == Tactic.PICK_UP and f is not None:
                self.mem.forget("items", f.player)
            self._pick(f)
        _set_evaluation_labels(self.env, self.strategy, self.tactic)
        info.update(strategy=int(self.strategy), tactic=int(self.tactic))
        return self._obs(obs, f), r + ir, term, trunc, info


class _Runner:
    """Runs the frozen lower tiers inside the upper-tier training envs."""

    def __init__(self, low, executor: PolicySlot, tactician: PolicySlot = None):
        self.low, self.exe, self.tac = low, executor, tactician or PolicySlot(None, True)
        self.h_exec, self.h_tact = HeuristicExecutor(), HeuristicTactician()
        self.mem = FloorMemory()
        self.obs = None

    def reset(self):
        self.obs, info = self.low.reset()
        self.exe.reset()
        self.tac.reset()
        self.mem.reset()
        self.mem.update(self.low.facts())
        return info

    def run_tactic(self, strategy, tactic, budget=None):
        """-> (game reward sum, reached, steps, term, trunc, info)."""
        f = self.low.facts()
        target = target_for(tactic, f, self.mem) if f else None
        sh = TacticShaper()
        sh.begin(tactic, f, target)
        total, n, reached, term, trunc, info = 0.0, 0, False, False, False, {}
        budget = budget or TACT_BUDGET[Tactic(tactic)]
        while n < budget:
            if self.exe.trained:
                ctx = context_vec(strategy, tactic, target, n / budget, f.player if f else None)
                a = self.exe.predict(with_context(self.obs, ctx))
            else:
                a = self.h_exec.act(tactic, target, f, self.low.action_names)
            _set_evaluation_labels(self.low, strategy, tactic)
            self.obs, r, term, trunc, info = self.low.step(a)
            total += r
            n += 1
            f = self.low.facts()
            self.mem.update(f)
            _, reached = sh.step(f)
            if term or trunc or reached:
                break
        if Tactic(tactic) == Tactic.PICK_UP and f is not None:
            self.mem.forget("items", f.player)
        return total, reached, n, term, trunc, info

    def tactic_for(self, strategy, prev_tactic):
        f = self.low.facts()
        if self.tac.trained:
            ctx = context_vec(strategy, prev_tactic, None, 0.0, f.player if f else None)
            return Tactic(self.tac.predict(with_context(self.obs, ctx)))
        return self.h_tact.choose(strategy, f, self.mem)


class TacticianEnv(gym.Env):
    """Tier 2 training: one step = one tactic executed by the frozen executor."""
    metadata = {"render_modes": []}

    def __init__(self, low_env, executor: PolicySlot, p_random=None):
        super().__init__()
        self.run = _Runner(low_env, executor)
        self.observation_space = context_space(low_env.observation_space)
        self.action_space = spaces.Discrete(N_TACT)
        self.h_strat = HeuristicStrategist()
        self.p_random = float(os.environ.get("P_RANDOM_STRATEGY", 0.2 if p_random is None else p_random))
        self.strategy, self.s_age, self.last = Strategy.EXPLORE, 0, None

    def _obs(self):
        f = self.run.low.facts()
        return with_context(self.run.obs, context_vec(self.strategy, self.last, None, 0.0, f.player if f else None))

    def _new_strategy(self):
        f = self.run.low.facts()
        self.strategy = Strategy(random.randrange(N_STRAT)) if random.random() < self.p_random \
            else self.h_strat.choose(f, self.run.mem)
        self.s_age = 0

    def reset(self, seed=None, options=None):
        info = self.run.reset()
        self.last = None
        self._new_strategy()
        return self._obs(), info

    def step(self, tactic):
        tactic = Tactic(int(tactic))
        r, reached, n, term, trunc, info = self.run.run_tactic(self.strategy, tactic)
        self.last = tactic
        self.s_age += n
        # strategy shaping: did this tactic serve the strategy? (small; the game reward dominates)
        fit = self.run.h_tact.choose(self.strategy, self.run.low.facts(), self.run.mem)
        r += 0.5 * float(reached) + (0.1 if fit == tactic else 0.0)
        f = self.run.low.facts()
        if not (term or trunc) and (self.s_age >= STRAT_BUDGET[self.strategy] or self.h_strat.interrupt(f, self.strategy)
                                    or self.h_strat.done(f, self.strategy, self.run.mem)):
            self._new_strategy()
        info = dict(info, tactic=int(tactic), tactic_reached=reached, low_steps=n)
        return self._obs(), float(r), term, trunc, info


class StrategistEnv(gym.Env):
    """Tier 1 training: one step = one strategy, run by the frozen tactician + executor; plain game reward."""
    metadata = {"render_modes": []}

    def __init__(self, low_env, executor: PolicySlot, tactician: PolicySlot, encounters=None):
        super().__init__()
        self.run = _Runner(low_env, executor, tactician)
        self.observation_space = spaces.Box(0.0, 1.0, (STRATEGIST_OBS,), np.float32)
        self.action_space = spaces.Discrete(N_STRAT)
        self.h = HeuristicStrategist()
        self.enc = encounters
        self.last, self.last_ok = None, False

    def _danger(self, f):
        if not self.enc or f is None or not f.near:
            return 0.0
        return max(self.enc.danger(m[2], f.depth, f.level) for m in f.near)

    def _obs(self):
        f = self.run.low.facts()
        return strategist_vec(f, self.run.mem, self.last, self.last_ok, self._danger(f))

    def reset(self, seed=None, options=None):
        info = self.run.reset()
        self.last, self.last_ok = None, False
        return self._obs(), info

    def step(self, strategy):
        s = Strategy(int(strategy))
        total, steps, term, trunc, info, tactic, ok = 0.0, 0, False, False, {}, None, False
        while steps < STRAT_BUDGET[s]:
            tactic = self.run.tactic_for(s, tactic)
            r, ok, n, term, trunc, info = self.run.run_tactic(s, tactic)
            total += r
            steps += n
            f = self.run.low.facts()
            if term or trunc or self.h.interrupt(f, s, self._danger(f)) or self.h.done(f, s, self.run.mem):
                break
        self.last, self.last_ok = s, ok
        return self._obs(), float(total), term, trunc, dict(info, strategy=int(s), low_steps=steps)
