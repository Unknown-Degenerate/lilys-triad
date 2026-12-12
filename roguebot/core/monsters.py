"""What is known about each monster: shipped stats (monster_stats.json) plus what the bot learns
from Examine cards at run time (data/monster_stats_learned.json, a mounted volume).

Fields per monster: glyph, hp, atk [lo, hi], ac, hit, description, attacks [{name, special}].
The map glyph is not unique to one monster, so by_glyph() returns a list; callers prefer the name from
the on-screen legend when they have it.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
STATS = os.path.join(ROOT, "monster_stats.json")


def _load(path):
    try:
        return json.load(open(path, encoding="utf-8")).get("monsters", {})
    except (OSError, ValueError):
        return {}


class MonsterBook:
    def __init__(self, path=STATS, learned_path=None):
        self.learned_path = learned_path or os.environ.get(
            "MONSTER_STATS_LEARNED", os.path.join(os.environ.get("DATA_DIR", "data"), "monster_stats_learned.json"))
        self.monsters = _load(path)
        for k, v in _load(self.learned_path).items():
            self.monsters.setdefault(k, {}).update(v)

    @staticmethod
    def key(name):
        return " ".join((name or "").lower().split())

    def get(self, name):
        return self.monsters.get(self.key(name))

    def by_glyph(self, glyph):
        return [dict(v, name=k) for k, v in self.monsters.items() if v.get("glyph") == glyph and "hp" in v]

    def stats_for(self, glyph, legend_name=None):
        """Best guess for what stands on a glyph: the legend name if known, else the glyph if it is unambiguous."""
        if legend_name and self.get(legend_name):
            return self.get(legend_name)
        if glyph == "X":                       # strategy.txt: the Mimic uses a capital X
            return self.get("mimic")
        found = self.by_glyph(glyph)
        return found[0] if len(found) == 1 else None

    @staticmethod
    def impossible_here(entry, floor):
        """A non-unique monster outside its floor range (a Mimic in disguise)."""
        if not entry or entry.get("unique") or not entry.get("min_depth"):
            return False
        return not entry["min_depth"] <= floor <= entry["max_depth"]

    @staticmethod
    def threat(entry, hp):
        """Worst-case hit as a fraction of the player's current HP (1.0 = one hit can kill)."""
        if not entry or "atk" not in entry:
            return 0.0
        return min(1.0, entry["atk"][1] / max(1, hp))

    def record(self, card, glyph=None):
        """Remember an Examine card. True when it taught us something new."""
        if not card or "hp" not in card:
            return False
        entry = {k: card[k] for k in ("hp", "atk", "ac", "hit", "description", "attacks") if k in card}
        if glyph and glyph not in "?":
            entry["glyph"] = glyph
        old = self.monsters.get(self.key(card["name"]), {})
        if all(old.get(k) == v for k, v in entry.items()):
            return False
        self.monsters.setdefault(self.key(card["name"]), {}).update(entry)
        self._save(self.key(card["name"]), entry)
        return True

    def _save(self, key, entry):
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.learned_path)), exist_ok=True)
            lock = open(self.learned_path + ".lock", "w")
            try:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX)
            except ImportError:
                pass
            on_disk = _load(self.learned_path)
            on_disk.setdefault(key, {}).update(entry)
            tmp = f"{self.learned_path}.{os.getpid()}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"monsters": on_disk}, f, ensure_ascii=False, indent=1)
            os.replace(tmp, self.learned_path)
            lock.close()
        except OSError as exc:
            print(f"[Monsters] could not save {self.learned_path}: {exc}", flush=True)


