"""Reward for enchanted gear that cannot be farmed by dropping and re-picking items.

Item names in the inventory carry their enchantment as a prefix ("+2 Holy Lance").
Every enchanted item is worth  level ** EXPONENT  (default 1.25), and the value of
everything the player owns (Items tab + Equip tab) is summed. That makes the value
slightly super-additive, as requested:

    one +2  (2.38)  >  two +1  (2.00)
    one +3  (3.95)  >  +1 and +2  (3.38)  >  three +1  (3.00)

The reward is paid only when this total sets a NEW HIGH for the episode:
    reward = (new_total - best_total) * SCALE
so dropping an item costs nothing and picking it up again pays nothing; the total has to
climb above its previous best (a better item, one more item, or an enchant scroll).

Environment variables:  ENCHANT_REWARD_SCALE (5.0)   ENCHANT_EXPONENT (1.25)
"""
import os
import re

_LEVEL_RE = re.compile(r"^\+(\d+)\s")
_ARROW_RE = re.compile(r"\+\d+\s[^+]{2,40}?[-\u2013\u2014=]+\s*>\s*\+\d+\s")   # "+1 Holy Lance -> +2 Holy Lance"
TABS = ("Items", "Equip")                                                      # tabs that hold gear
MAX_LEVEL = 20


class EnchantTracker:
    def __init__(self, scale=None, exponent=None):
        self.scale = float(os.environ.get("ENCHANT_REWARD_SCALE", "5.0")) if scale is None else scale
        self.exponent = float(os.environ.get("ENCHANT_EXPONENT", "1.25")) if exponent is None else exponent
        self.reset()

    def reset(self):
        self.best = 0.0
        self.tabs = {}

    @staticmethod
    def level(name):
        m = _LEVEL_RE.match((name or "").strip())
        return min(int(m.group(1)), MAX_LEVEL) if m else 0

    @staticmethod
    def is_enchant_message(line):
        return bool(_ARROW_RE.search(line or ""))

    def value(self, level):
        return float(level) ** self.exponent if level > 0 else 0.0

    def holdings(self):
        return sum(self.value(self.level(it["name"])) * max(1, it.get("qty", 1))
                   for items in self.tabs.values() for it in items)

    def ready(self):
        """True once both the Items and the Equip tab have been read since the last invalidate()."""
        return all(t in self.tabs for t in TABS)

    def invalidate(self):
        """Forget the tab contents (items moved or changed); the best value is kept."""
        self.tabs.clear()

    def observe(self, tab, items):
        """Record the items seen on a tab. Returns the reward earned by this reading (>= 0)."""
        if tab not in TABS:
            return 0.0
        self.tabs[tab] = list(items)
        if not self.ready():
            return 0.0            # never judge from half the picture: a stale tab could double count
        total = self.holdings()
        if total <= self.best + 1e-9:
            return 0.0
        gain = (total - self.best) * self.scale
        self.best = total
        return gain
