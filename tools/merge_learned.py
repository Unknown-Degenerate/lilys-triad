#!/usr/bin/env python3
"""Merge the per-worker learned_*.json files and update game_knowledge.json.

Usage:  python3 merge_learned.py [logs/learned] [game_knowledge.json]

Writes  <learned dir>/learned_knowledge.json  and, in game_knowledge.json, marks every
monster the workers have actually met (observed, observed_glyphs) and lists the
ones whose description pairing is still uncertain under "needs_description_pairing".
"""
import glob
import json
import os
import sys

learned_dir = sys.argv[1] if len(sys.argv) > 1 else "logs/learned"
kpath = sys.argv[2] if len(sys.argv) > 2 else "game_knowledge.json"

merged = {}
for f in sorted(glob.glob(os.path.join(learned_dir, "learned_[0-9]*.json"))):
    for k, e in json.load(open(f, encoding="utf-8")).get("entries", {}).items():
        m = merged.setdefault(k, dict(e, count=0))
        m["count"] += e["count"]
        m["first_step"] = min(m["first_step"], e["first_step"])
        m["last_step"] = max(m["last_step"], e["last_step"])
        if e["confidence"] == "certain":
            m["confidence"] = "certain"

out = os.path.join(learned_dir, "learned_knowledge.json")
json.dump({"entries": merged}, open(out, "w"), indent=2, ensure_ascii=False)
print(f"{len(merged)} distinct legend entries -> {out}")

unknown = [e["legend_name"] for e in merged.values() if e["category"] == "unknown"]
if os.path.exists(kpath):
    K = json.load(open(kpath, encoding="utf-8"))
    need = []
    for e in merged.values():
        if e["category"] != "monster":
            continue
        m = K["monsters"].get(e["key"])
        if not m:
            continue
        m["observed"] = True
        m.setdefault("observed_glyphs", [])
        if e["glyph"] not in m["observed_glyphs"]:
            m["observed_glyphs"].append(e["glyph"])
        if m.get("match_confidence") in (None, "low", "medium"):
            need.append({"monster": e["key"], "name": m["name"],
                         "current_description": m.get("description"),
                         "current_confidence": m.get("match_confidence")})
    K["needs_description_pairing"] = need
    K["observed_but_unrecognised_names"] = sorted(set(unknown))
    json.dump(K, open(kpath, "w"), indent=2, ensure_ascii=False)
    print(f"updated {kpath}: {sum(1 for m in K['monsters'].values() if m.get('observed'))} monsters "
          f"observed, {len(need)} need description pairing, {len(set(unknown))} unrecognised names")
