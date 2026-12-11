"""Export everything the project knows about the game into one portable, hash-stamped bundle.

  python3 tools/export_knowledge.py OUTDIR [--images] [--zip]

OUTDIR gets:
  MANIFEST.json   schema version, content hash, sha256 + size of every file, counts, scrub result
  knowledge.json  the unified knowledge base (rules, monsters, items, vocabulary, legacy data with conflicts, bot spec)
  glyphs.json     the glyph dictionary (120-bit mask -> character), seed + anything learned at run time
  briefing.md     the same knowledge as text, to paste into another language model's context
  evidence/       (--images) the screenshots the facts come from, with their ground-truth files

The output is deterministic: the same sources give the same content_hash (timestamps live only in MANIFEST.json and
are not hashed). tools/import_knowledge.py reads a bundle back into another project.
"""
import hashlib
import json
import os
import re
import shutil
import sys
import zipfile
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)

SCHEMA = "monster-lily-knowledge/1"
FORBIDDEN = ["/home/", "/mnt/", "/tmp/", "\\Users\\", "unk@"]      # nothing machine- or person-specific may leak


def load(rel, default=None):
    path = os.path.join(ROOT, rel)
    if not os.path.exists(path):
        return default
    return json.load(open(path, encoding="utf-8"))


def norm(name):
    return "".join(c for c in (name or "").lower() if c.isalnum())


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------------------ sections
def build_monsters():
    game = load("game_knowledge.json", {}).get("monsters", {})
    stats = dict(load("monster_stats.json", {}).get("monsters", {}))
    learned = (load("data/monster_stats_learned.json", {}) or {}).get("monsters", {})
    for k, v in learned.items():
        stats.setdefault(k, {}).update(v)
    by_norm = {norm(k): k for k in stats}
    out, used = [], set()
    for cls, m in sorted(game.items()):
        key = by_norm.get(norm(m.get("name", cls))) or by_norm.get(norm(cls))
        entry = {"class": cls, "name": m.get("name", cls), "hostile": m.get("hostile"),
                 "description": m.get("description"), "description_match": m.get("match_confidence"),
                 "evidence": ["binary"]}
        if key:
            used.add(key)
            s = {k: v for k, v in stats[key].items() if k not in ("description",)}
            entry["stats"] = s
            entry["evidence"].append("capture" if key not in learned else "run")
            if stats[key].get("description"):
                entry["card_description"] = stats[key]["description"]
        out.append(entry)
    for key in sorted(set(stats) - used):                        # seen on a card but not in the binary list
        out.append({"class": None, "name": key.title(), "hostile": None, "description": None, "evidence": ["capture"], "stats": stats[key]})
    return out


def build_items():
    g = load("game_knowledge.json", {})
    keys = ["seeds", "key_items", "weapons", "throw_weapons", "staffs_and_charms", "fluids", "toys", "gemstones",
            "eggs_thrown_or_used", "weapon_brands_ink"]
    return {k: g[k] for k in keys if k in g}


def build_vocabulary():
    g = load("game_knowledge.json", {})
    keys = ["monster_actions", "monster_action_effect_strings", "monster_action_examples_reliable", "ai_and_behavior_classes",
            "status_effect_classes", "monster_property_phrases", "inventory_ui", "monster_descriptions_unmatched"]
    return {k: g[k] for k in keys if k in g}


def build_glyphs():
    seed = (load("roguebot/adapters/glyph_seed.json", {}) or {}).get("glyphs", {})
    learned = (load("data/glyphs_learned.json", {}) or {}).get("glyphs", {})
    merged = dict(learned)
    merged.update(seed)                                          # the seed wins: it was checked against screenshots
    return {"format": "key = 120-bit glyph mask as 30 hex digits (10x12 logical pixels, ink = differs from the cell background)",
            "special_characters": {"\ue000": "ring ornament drawn on the 8 tiles around an altar (private-use code point)",
                                   "\u0126": "hash-shaped monster glyph (Shamir, Healer); stored apart from the wall character '#'",
                                   "\u25cf": "purity bullet in the top bar and in 'Purity obtained'"},
            "counts": {"seed": len(seed), "learned_only": len(set(learned) - set(seed)), "total": len(merged)},
            "glyphs": dict(sorted(merged.items()))}


def build_legacy(monsters):
    legacy = load("knowledge.json")
    if not legacy:
        return None
    glyph_of = {norm(m["name"]): m["stats"].get("glyph") for m in monsters if m.get("stats", {}).get("glyph")}
    conflicts = []
    for key, name in (legacy.get("entities") or {}).items():
        base = key.split("_")[0]
        known = glyph_of.get(norm(name.replace("_", " ")))
        if known and known != base:
            conflicts.append({"legacy_entry": f"{key} = {name}", "verified_glyph": known,
                              "message": f"examine cards show {name.replace('_', ' ').title()} is drawn as {known!r}, not {base!r}"})
    return {"warning": "Legacy data from the old tileset parser. Not verified; where it disagrees with the screenshots the screenshots win.",
            "data": legacy, "conflicts": conflicts}


def build_bot():
    from roguebot.core import hierarchy as H
    src = open(os.path.join(ROOT, "roguebot", "adapters", "monster_lily_env.py"), encoding="utf-8").read()
    knobs = {m.group(1): float(m.group(2)) for m in re.finditer(r'_envf\("([A-Z_]+)",\s*"([-0-9.]+)"\)', src)}
    return {"actions": load("game_rules.json")["bot_actions"],
            "goals": {g.name: H.GOAL_BUDGET[g] for g in H.Goal},
            "reward_weights_default": dict(sorted(knobs.items())),
            "reward_notes": "depth, exploration and enchantment rewards are high-water marks; an unreadable HUD never changes a reward; death -200",
            "policy": "RecurrentPPO (LSTM 128) with a CNN over 15 map planes + 28 scalars; PPO manager on top (optional)",
            "answers_to_prompts": {"collect_items": "No", "altar_offer": "Yes", "altar_noise": "Yes if HP >= 60%", "other": "No"}}


def build_evidence():
    truth = load("tools/glyph_truth.json", {}) or {}
    cells = load("tools/cell_truth.json", {}) or {}
    return {"text_truth": truth.get("images", {}), "cell_truth": cells.get("cells", []),
            "screenshots": sorted(f for f in os.listdir(os.path.join(ROOT, "tests", "frames", "shots")))
            if os.path.isdir(os.path.join(ROOT, "tests", "frames", "shots")) else []}


def build_knowledge():
    rules = load("game_rules.json")
    monsters = build_monsters()
    return {"schema": SCHEMA,
            "meta": {"game": rules["game"]["name"], "game_version": rules["game"]["version"],
                     "provenance_tags": {"capture": "seen in a screenshot or frame", "user": "told by the player",
                                         "binary": "extracted from the game executable", "run": "observed in a real bot run",
                                         "code": "how the bot implements it", "unverified": "a guess or a gap"}},
            "rules": rules, "monsters": monsters, "items": build_items(), "vocabulary": build_vocabulary(),
            "legacy": build_legacy(monsters), "bot": build_bot(), "evidence": build_evidence()}


# ------------------------------------------------------------------------------------------ briefing
def briefing(k, glyphs, content_hash):
    r, mech = k["rules"], k["rules"]["mechanics"]
    L = [f"# {r['game']['name']} knowledge briefing", "",
         f"Schema `{SCHEMA}`, content hash `{content_hash[:16]}`. Tags: **capture** = seen in a screenshot, **user** = told by the player, "
         "**binary** = from the game executable, **run** = seen in a bot run, **unverified** = guess or gap.", "",
         "## What the game is", "",
         f"{r['game']['name']} {r['game']['version']}: a {r['game']['genre']}. Floors are Halls; you start with 30 HP at level 1. "
         "Everything below was learned from screenshots and runs; nothing here is invented.", "",
         "## Screen and interface", "",
         f"- The picture is a {r['display']['grid_cells'][0]}x{r['display']['grid_cells'][1]} grid of {r['display']['cell_logical_px'][0]}x{r['display']['cell_logical_px'][1]} "
         f"pixel glyphs; at 1920x1080 a cell is {r['display']['cell_px_at_1920x1080'][0]}x{r['display']['cell_px_at_1920x1080'][1]} px.",
         f"- Screenshots can be letterboxed or have a taskbar: {r['display']['capture_rule']}",
         "- The map window the bot reads is 27x12 cells around the player (the player is the fixed cell at window index (13, 6)).",
         "- Left column: legend of visible things, `<glyph> <name>`; monsters have a green box around the glyph.",
         "- Right column: " + "; ".join(r["hud_right"]["fields"]) + ".",
         "- Top bar: HP bar, then `\u25cf N` = purity count, then status icons.", "",
         "### Screen types", ""]
    for s in r["screens"]:
        L.append(f"- **{s['type']}**: {s['how']}" + (f" Kinds: {', '.join(f'{a} ({b})' for a, b in s['kinds'].items())}." if "kinds" in s else ""))
    L += ["", "## Controls", ""]
    L += [f"- {a}: {b}" for a, b in r["input"]["keys"].items()]
    L += [f"- **Danger:** {r['input']['danger']}", "", "## Mechanics", "",
          f"- **Descents:** {mech['floors']['descent']}. Locked descents: {mech['floors']['locked_descents']['rule']} "
          f"Detect them by: {mech['floors']['locked_descents']['bot_detection']}.",
          f"- **Altars:** {mech['altars']['look']} To pray: {mech['altars']['pray']} {mech['altars']['reward']}.", ""]
    L += ["| Demand | Text | What to do | Messages |", "|---|---|---|---|"]
    for name, d in mech["altars"]["demands"].items():
        msgs = "; ".join(f"{k}: {d[k]}" for k in ("accepted", "rejected", "warning") if k in d)
        L.append(f"| {name} | {d['text']} | {d['action']} | {msgs} |")
    L += ["", f"- **Noise and stealth:** {mech['noise_and_stealth']}", f"- **Purity:** {mech['purity']}.",
          "- **Examine card:** " + " / ".join(mech["examine"]["card_layout"]) + f". Glyph: {mech['examine']['glyph']}.",
          f"- **Picture Book:** {mech['picture_book']['fact']}.", f"- **Player:** {mech['player']['seen']}", "",
          "## Entities and glyphs", "", r["entities"]["monsters"], "", f"Alerted: {r['entities']['alerted']}.", ""]
    L += [f"- `{a}`: {b}" for a, b in r["entities"]["terrain"].items()]
    L += ["", "## Monsters", "", "Stats are from the in-game Examine card (HP, ATK damage range, AC, HIT). "
          "Monsters without stats are listed in the data file with their description only.", "",
          "| Monster | Glyph | HP | ATK | AC | HIT | Notes |", "|---|---|---|---|---|---|---|"]
    for m in k["monsters"]:
        s = m.get("stats", {})
        if "hp" in s:
            L.append(f"| {m['name']} | `{s.get('glyph', '?')}` | {s['hp']} | {s['atk'][0]}-{s['atk'][1]} | {s.get('ac', '')} | {s.get('hit', '')} | {s.get('notes', '')} |")
    n_known = sum(1 for m in k["monsters"] if "hp" in m.get("stats", {}))
    L += ["", f"{n_known} of {len(k['monsters'])} monsters have card stats. Descriptions of all of them come from the game binary.", "",
          "## Items (from the game binary)", ""]
    for key, val in k["items"].items():
        L.append(f"- **{key}**: {len(val)} entries" + (f" ({', '.join(list(val)[:8])}{'...' if len(val) > 8 else ''})" if isinstance(val, dict) else ""))
    L += ["", "## Glyph dictionary", "",
          f"{glyphs['counts']['total']} glyph masks map to characters (file `glyphs.json`). Special characters: " +
          "; ".join(f"U+{ord(c):04X} = {d}" for c, d in glyphs["special_characters"].items()) + ".", ""]
    if k["legacy"] and k["legacy"]["conflicts"]:
        L += ["## Known conflicts in legacy data", ""] + [f"- {c['legacy_entry']}: {c['message']}" for c in k["legacy"]["conflicts"]] + [""]
    L += ["## The bot that produced this knowledge", "",
          f"Actions: {', '.join(k['bot']['actions'])}. Goals (step budgets): " + ", ".join(f"{a} {b}" for a, b in k["bot"]["goals"].items()) + ". "
          f"Prompt answers: {k['bot']['answers_to_prompts']}. Reward weights (defaults): " + ", ".join(f"{a}={b:g}" for a, b in k["bot"]["reward_weights_default"].items()) + ".", "",
          "## Open questions", ""] + [f"- {q}" for q in r["open_questions"]]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------ export
def export(outdir, with_images=False, make_zip=False):
    os.makedirs(outdir, exist_ok=True)
    knowledge, glyphs = build_knowledge(), build_glyphs()
    content_hash = sha256(canonical({"knowledge": knowledge, "glyphs": glyphs}))
    files = {"knowledge.json": json.dumps(knowledge, ensure_ascii=False, indent=1, sort_keys=True),
             "glyphs.json": json.dumps(glyphs, ensure_ascii=False, indent=1, sort_keys=True),
             "briefing.md": briefing(knowledge, glyphs, content_hash)}
    leaks = sorted({bad for text in files.values() for bad in FORBIDDEN if bad in text})
    if leaks:
        raise SystemExit(f"refusing to export: machine- or person-specific strings found: {leaks}")
    for name, text in files.items():
        open(os.path.join(outdir, name), "w", encoding="utf-8").write(text)
    if with_images:
        src = os.path.join(ROOT, "tests", "frames", "shots")
        dst = os.path.join(outdir, "evidence")
        os.makedirs(dst, exist_ok=True)
        for f in sorted(os.listdir(src)):
            shutil.copy(os.path.join(src, f), os.path.join(dst, f))
        for f in ("tools/glyph_truth.json", "tools/cell_truth.json"):
            shutil.copy(os.path.join(ROOT, f), os.path.join(dst, os.path.basename(f)))
    listing = {}
    for dirpath, _, names in os.walk(outdir):
        for n in sorted(names):
            if n == "MANIFEST.json":
                continue
            p = os.path.join(dirpath, n)
            rel = os.path.relpath(p, outdir).replace(os.sep, "/")
            data = open(p, "rb").read()
            listing[rel] = {"sha256": sha256(data), "bytes": len(data)}
    known = sum(1 for m in knowledge["monsters"] if "hp" in m.get("stats", {}))
    manifest = {"schema": SCHEMA, "content_hash": content_hash, "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "counts": {"monsters": len(knowledge["monsters"]), "monsters_with_stats": known, "glyphs": glyphs["counts"]["total"],
                           "item_groups": len(knowledge["items"]), "open_questions": len(knowledge["rules"]["open_questions"]),
                           "legacy_conflicts": len((knowledge["legacy"] or {}).get("conflicts", []))},
                "scrub": {"patterns_checked": len(FORBIDDEN), "found": []}, "files": dict(sorted(listing.items()))}
    open(os.path.join(outdir, "MANIFEST.json"), "w", encoding="utf-8").write(json.dumps(manifest, ensure_ascii=False, indent=1))
    if make_zip:
        zpath = outdir.rstrip("/\\") + f"_{content_hash[:8]}.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            for dirpath, _, names in os.walk(outdir):
                for n in sorted(names):
                    p = os.path.join(dirpath, n)
                    z.write(p, os.path.relpath(p, os.path.dirname(outdir)))
        manifest["zip"] = zpath
    return manifest


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit(__doc__)
    m = export(args[0], with_images="--images" in sys.argv, make_zip="--zip" in sys.argv)
    print(f"exported {m['counts']} -> {args[0]}  content_hash {m['content_hash'][:16]}")
