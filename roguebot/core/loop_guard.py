"""Never get stuck: detects loops and escalates until the bot is moving again.

Signals (checked every step, O(1) amortised):
    cycle        the screen keeps coming back to the same few states (e.g. walking back and forth, a menu that
                 re-opens itself): over the last WINDOW steps at most MAX_DISTINCT distinct screens
    frozen       the screen did not change at all for FROZEN steps (keys are being ignored)
    stagnation   no progress (new map cells, deeper floor, level, HP change, items) for STAGNATION steps
    action_loop  the last 2*P actions are a repetition of a pattern of period P <= 4 while nothing improves
    hang         one step took longer than HANG_S seconds (reported by the supervisor's watchdog)

Escalation ladder (one rung per new detection while no progress is made; progress resets it):
    1 perturb    take PERTURB_STEPS random legal moves (breaks deterministic ping-pong)
    2 replan     the strategist must pick a different strategy; the current one is banned for a while
    3 escape     press the cancel / escape key sequence (leaves menus, dialogs, targeting modes)
    4 restart    truncate the episode; the supervisor restarts the game
Every loop in the bot is also bounded on its own; this guard handles the ones a policy creates.
"""
import os
from collections import Counter, deque


def _envi(name, default):
    return int(os.environ.get(name, default))


class LoopGuard:
    RUNGS = ["perturb", "replan", "escape", "restart"]

    def __init__(self, window=None, max_distinct=None, frozen=None, stagnation=None, cooldown=None, log=print):
        self.window = window or _envi("LOOP_WINDOW", 60)
        self.max_distinct = max_distinct or _envi("LOOP_MAX_DISTINCT", 4)
        self.frozen_n = frozen or _envi("LOOP_FROZEN", 25)
        self.stagnation_n = stagnation or _envi("LOOP_STAGNATION", 500)
        self.cooldown = cooldown or _envi("LOOP_COOLDOWN", 30)
        self.perturb_steps = _envi("LOOP_PERTURB_STEPS", 6)
        self.log = log
        self.reset()

    def reset(self):
        self.sigs = deque(maxlen=self.window)
        self.counts = Counter()
        self.actions = deque(maxlen=16)
        self.same = 0
        self.last_sig = None
        self.since_progress = 0
        self.rung = 0
        self.wait = 0
        self.events = []
        self.hang = False

    def progress(self):
        """Call when something improved (the env's progress metrics). Resets the ladder."""
        self.since_progress = 0
        if self.rung:
            self.log(f"[LoopGuard] progress again; ladder reset from {self.RUNGS[self.rung - 1]}")
        self.rung = 0

    def report_hang(self):
        self.hang = True

    def _push(self, sig):
        if len(self.sigs) == self.sigs.maxlen:
            old = self.sigs[0]
            self.counts[old] -= 1
            if self.counts[old] <= 0:
                del self.counts[old]
        self.sigs.append(sig)
        self.counts[sig] += 1

    def _action_loop(self):
        """Same short action pattern repeated AND the states repeat too (a straight walk repeats its action but
        visits new states, so it is not a loop)."""
        a, sg = list(self.actions), list(self.sigs)
        for p in (1, 2, 3, 4):
            if len(a) >= 4 * p and len(sg) >= 4 * p and all(a[-i - 1] == a[-i - 1 - p] for i in range(3 * p)) \
                    and len(set(sg[-4 * p:])) <= 2 * p:
                return True
        return False

    def detect(self):
        if self.hang:
            self.hang = False
            return "hang"
        if self.same >= self.frozen_n:
            return "frozen"
        if len(self.sigs) == self.window and len(self.counts) <= self.max_distinct:
            return "cycle"
        if self.since_progress >= self.stagnation_n:
            return "stagnation"
        if self.since_progress >= 40 and self._action_loop():
            return "action_loop"
        return None

    def step(self, signature, action, improved):
        """Record one step. -> instruction or None: ("perturb", n) | ("replan",) | ("escape",) | ("restart",)."""
        self._push(signature)
        self.actions.append(action)
        self.same = self.same + 1 if signature == self.last_sig else 0
        self.last_sig = signature
        if improved:
            self.progress()
        else:
            self.since_progress += 1
        if self.wait > 0:
            self.wait -= 1
            return None
        why = self.detect()
        if not why:
            return None
        self.rung = min(self.rung + 1, len(self.RUNGS))
        rung = self.RUNGS[self.rung - 1]
        self.events.append((why, rung))
        self.log(f"[LoopGuard] {why} -> {rung}")
        self.wait = self.cooldown
        # forget the evidence so the next rung needs fresh evidence
        self.sigs.clear()
        self.counts.clear()
        self.same = 0
        if why in ("stagnation", "action_loop"):
            self.since_progress = max(0, self.stagnation_n - 120)
        return ("perturb", self.perturb_steps) if rung == "perturb" else (rung,)
