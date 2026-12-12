"""Learns what the workers actually meet in the dungeon.

Every GAMEPLAY frame the parser already reads the left-hand legend (glyph + name of
whatever is in view) into state["enemy_legend"]. This module matches each new legend
name against game_knowledge.json (extracted from the game binary) and records it:

  * certain  - the name matches a known monster / item name
  * fuzzy    - close OCR-style match (e.g. "Slime Gir1"), kept but flagged
  * unknown  - no match; the legend row is saved as a PNG for you to label

Each worker writes its own file (learned_<display>.json), so there are no write races.
tools/merge_learned.py merges them and flags observed monsters whose description
pairing in game_knowledge.json is still uncertain.
"""
import difflib
import json
import os
import re

from .log_images import save_image, log_dir

LEGEND_ROI = (100, 30, 400, 400)   # top, left, height, width - same as ROI_LEFT_HUD


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _split_camel(s):
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s)


class KnowledgeLearner:
    def __init__(self, worker_id="99", out_dir=None, knowledge_path=None):
        self.worker_id = str(worker_id).replace(":", "")
        self.out_dir = out_dir or os.environ.get("LEARNED_DIR") or os.path.join(log_dir(), "learned")
        self.path = os.path.join(self.out_dir, f"learned_{self.worker_id}.json")
        self.entries = {}
        self._dirty = False
        self._since_flush = 0
        self.vocab = {}
        try:
            os.makedirs(self.out_dir, exist_ok=True)
            if os.path.exists(self.path):
                self.entries = json.load(open(self.path, encoding="utf-8")).get("entries", {})
        except Exception as exc:
            print(f"[Learner] could not load previous file: {exc}")
        self._load_vocab(knowledge_path or os.environ.get("GAME_KNOWLEDGE", "game_knowledge.json"))

    # ---- vocabulary from game_knowledge.json ---------------------------------
    def _add(self, name, category, key=None):
        n = _norm(name)
        if len(n) >= 3:
            self.vocab.setdefault(n, (category, key or name, name))

    def _load_vocab(self, path):
        try:
            K = json.load(open(path, encoding="utf-8"))
        except Exception as exc:
            print(f"[Learner] {path} not loaded ({exc}); every legend name will be 'unknown'")
            return
        for key, m in K.get("monsters", {}).items():
            self._add(m.get("name", key), "monster", key)
            self._add(_split_camel(key), "monster", key)
        for sect, cat in (("fluids", "fluid"), ("toys", "toy"), ("weapons", "weapon"),
                          ("throw_weapons", "throw_weapon"), ("staffs_and_charms", "staff_or_charm"),
                          ("key_items", "key_item"), ("seeds", "seed")):
            for k in K.get(sect, {}):
                if not k.startswith("_") and k != "note":
                    self._add(_split_camel(k), cat, k)
        for n in K.get("staffs_and_charms", {}).get("_names_in_game", []):
            self._add(n, "staff_or_charm")
        for n in K.get("gemstones", []):
            self._add(n + " Gem", "gemstone", n)
        self._add("Item Pile", "item_pile", "ItemPile")

    # ---- matching -----------------------------------------------------------
    @staticmethod
    def _clean(raw):
        name = re.sub(r"\s+", " ", re.sub(r"[^A-Za-z0-9' \-]", " ", raw or "")).strip()
        letters = sum(c.isalpha() for c in name)
        return name if len(name) >= 3 and letters >= 0.7 * len(name) else ""

    def _match(self, name):
        n = _norm(name)
        if n in self.vocab:
            return (*self.vocab[n][:2], "certain")
        close = difflib.get_close_matches(n, list(self.vocab), n=1, cutoff=0.8)
        if close:
            cat, key, _ = self.vocab[close[0]]
            return cat, key, "fuzzy"
        return "unknown", None, "unknown"

    def matches_for(self, legend):
        """glyph -> {category, key, confidence} for the current legend (for reward code)."""
        out = {}
        for glyph, raw in (legend or {}).items():
            name = self._clean(raw)
            e = self.entries.get(f"{glyph}|{name.lower()}") if name else None
            if e:
                out[glyph] = {"name": e["legend_name"], "category": e["category"],
                              "key": e["key"], "confidence": e["confidence"]}
        return out

    # ---- observation --------------------------------------------------------
    def observe(self, state, frame=None, step=0):
        for glyph, raw in (state.get("enemy_legend") or {}).items():
            name = self._clean(raw)
            if not name:
                continue
            k = f"{glyph}|{name.lower()}"
            e = self.entries.get(k)
            if e:
                e["count"] += 1
                e["last_step"] = step
                self._since_flush += 1
                continue
            cat, key, conf = self._match(name)
            self.entries[k] = {"glyph": glyph, "legend_name": name, "category": cat, "key": key,
                               "confidence": conf, "count": 1, "first_step": step, "last_step": step}
            self._dirty = True
            print(f"[Learner {self.worker_id}] new legend entry '{glyph}' {name!r} -> "
                  f"{cat}:{key} ({conf})", flush=True)
            if conf == "unknown" and frame is not None:
                t, l, h, w = LEGEND_ROI
                fn = os.path.join(self.out_dir, f"unknown_{self.worker_id}_{_norm(name)[:24]}.png")
                try:
                    save_image(fn, frame[t:t + h, l:l + w])
                except Exception:
                    pass
        if self._dirty or self._since_flush >= 100:
            self.flush()

    def flush(self):
        try:
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"worker": self.worker_id, "entries": self.entries}, f,
                          indent=2, ensure_ascii=False)
            os.replace(tmp, self.path)
            self._dirty, self._since_flush = False, 0
        except Exception as exc:
            print(f"[Learner] flush failed: {exc}")
