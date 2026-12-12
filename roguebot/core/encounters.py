"""Encounter statistics per monster, and the 'this cannot be beaten with what we know' rule.

An *encounter* starts when a monster gets within ENGAGE (2) cells and ends when it has been out of sight range for
LOST (8) steps (survived: killed or escaped), or when the player dies while it is engaged or was engaged in the
last 5 steps (death, attributed to that monster). Two encounters are *identical* when they share the game variant
(install fingerprint: a mod is a different variant), the monster, the depth band and the character-level band.

Retrain rule (defaults: the requirement's 590 deaths in 600 identical encounters):
    a window of the last WINDOW outcomes per key; when it is full and holds >= DEATHS deaths:
        1st time  -> "adapt"    fine-tune the current models with a curriculum focused on that monster
        2nd time  -> "scratch"  train new models for this variant from scratch (the old ones are kept)
        3rd time  -> "avoid"    no more retraining for this key (that would itself be an endless loop): the
                                strategist treats the monster as lethal and flees / descends on sight
    the window is cleared after each decision so the next one is judged on fresh evidence.

danger(name) (smoothed death rate) feeds Facts.danger so the strategist is careful long before a retrain.
State is a JSON file; several processes merge their counts through the coordinator (distributed) or by
re-reading the file before each write (local).
"""
import json
import os
import time
from collections import deque

from .facts import cheb

ENGAGE, LOST = 2, 8


def _envi(name, default):
    return int(os.environ.get(name, default))


class EncounterTracker:
    def __init__(self, path=None, variant="default", window=None, deaths=None, log=print, sink=None):
        self.path, self.variant, self.log, self.sink = path, variant, log, sink
        self.window = window or _envi("RETRAIN_WINDOW", 600)
        self.deaths = deaths or _envi("RETRAIN_DEATHS", 590)
        self.stats = {}            # key -> {"out": [0/1 ...], "stage": 0..3, "total": n, "died": n}
        self.active = {}           # monster name -> {"key", "last_near", "start_step"}
        self.requests = []
        self.step_no = 0
        self.load()

    # ------------------------------------------------------------------ persistence
    def load(self):
        if self.path and os.path.exists(self.path):
            try:
                with open(self.path, encoding="utf-8") as f:
                    self.stats = json.load(f).get("stats", {})
            except (OSError, ValueError):
                self.stats = {}

    def save(self):
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + f".{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"stats": self.stats, "saved": time.time(), "window": self.window, "deaths": self.deaths}, f)
        os.replace(tmp, self.path)

    # ------------------------------------------------------------------ keys
    def key(self, name, depth, level):
        return f"{self.variant}|{name}|d{max(1, depth) // 3}|l{max(1, level) // 3}"

    def danger(self, name, depth=1, level=1):
        s = self.stats.get(self.key(name, depth, level))
        if not s:
            return 0.0
        died, total = s.get("died", 0), s.get("total", 0)
        rate = (died + 1) / (total + 2)                     # Laplace: unknown monsters start at 0.5 ...
        if s.get("stage", 0) >= 3:
            return 1.0
        return rate if total >= 5 else 0.0                  # ... but only count after 5 encounters

    def lethal(self, name, depth=1, level=1):
        return self.stats.get(self.key(name, depth, level), {}).get("stage", 0) >= 3

    # ------------------------------------------------------------------ per step
    def update(self, facts):
        """Call every step with the current Facts."""
        self.step_no += 1
        if facts is None or facts.player is None:
            return
        seen = {}
        for x, y, name, _ in facts.monsters:
            d = cheb(facts.player, (x, y))
            seen[name] = min(d, seen.get(name, 99))
        for name, d in seen.items():
            if d <= ENGAGE:
                a = self.active.get(name)
                if a is None:
                    self.active[name] = {"key": self.key(name, facts.depth, facts.level), "last_near": self.step_no,
                                         "last_engaged": self.step_no}
                else:
                    a["last_near"] = a["last_engaged"] = self.step_no
            elif name in self.active and d <= LOST:
                self.active[name]["last_near"] = self.step_no
        for name in list(self.active):
            if self.step_no - self.active[name]["last_near"] > LOST:
                self._record(self.active.pop(name)["key"], died=False)

    def on_episode_end(self, outcome):
        """outcome: 'death' attributes the death to the most recently engaged monster(s); anything else closes all."""
        if outcome == "death" and self.active:
            recent = [n for n, a in self.active.items() if self.step_no - a["last_engaged"] <= 5]
            for n in recent or [max(self.active, key=lambda k: self.active[k]["last_engaged"])]:
                self._record(self.active.pop(n)["key"], died=True)
        for name in list(self.active):
            self._record(self.active.pop(name)["key"], died=False)
        self.step_no = 0
        self.save()

    # ------------------------------------------------------------------ statistics + decision
    def _record(self, key, died):
        s = self.stats.setdefault(key, {"out": [], "stage": 0, "total": 0, "died": 0})
        out = deque(s["out"], maxlen=self.window)
        out.append(1 if died else 0)
        s["out"], s["total"], s["died"] = list(out), s["total"] + 1, s["died"] + int(died)
        if self.sink:
            self.sink({"key": key, "died": bool(died), "t": time.time()})
        if len(out) >= self.window and sum(out) >= self.deaths and s["stage"] < 3:
            s["stage"] += 1
            mode = {1: "adapt", 2: "scratch", 3: "avoid"}[s["stage"]]
            s["out"] = []
            req = {"key": key, "variant": self.variant, "monster": key.split("|")[1], "mode": mode,
                   "deaths": int(sum(out)), "window": len(out), "t": time.time()}
            self.requests.append(req)
            self.log(f"[Encounters] {key}: {req['deaths']}/{req['window']} deaths -> {mode}")

    def pop_requests(self):
        r, self.requests = self.requests, []
        return r
