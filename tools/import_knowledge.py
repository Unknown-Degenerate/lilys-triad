"""Read a knowledge bundle (tools/export_knowledge.py) into another project / bot.

  python3 tools/import_knowledge.py BUNDLE_DIR_OR_ZIP [--into PROJECT_DIR] [--apply]

Always verifies the bundle first (every file's sha256, the content hash, the schema). Without --apply it only reports
what would change. With --apply it merges, never overwriting what the target already knows:
  glyphs.json   -> PROJECT/data/glyphs_learned.json            (new masks only; masks that map to another character are reported)
  knowledge.json monsters with card stats -> PROJECT/data/monster_stats_learned.json  (fields the target lacks only)
The files briefing.md and knowledge.json are meant for a language model or a different kind of agent: load them as they are.
"""
import hashlib
import json
import os
import sys
import tempfile
import zipfile

SCHEMA = "monster-lily-knowledge/1"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def open_bundle(path):
    if path.lower().endswith(".zip"):
        tmp = tempfile.mkdtemp()
        zipfile.ZipFile(path).extractall(tmp)
        entries = [e for e in os.listdir(tmp) if os.path.isdir(os.path.join(tmp, e))]
        return os.path.join(tmp, entries[0]) if len(entries) == 1 and not os.path.exists(os.path.join(tmp, "MANIFEST.json")) else tmp
    return path


def verify(bundle):
    """-> (manifest, knowledge, glyphs). Raises ValueError with every problem found."""
    problems = []
    manifest = json.load(open(os.path.join(bundle, "MANIFEST.json"), encoding="utf-8"))
    if manifest.get("schema") != SCHEMA:
        problems.append(f"unknown schema {manifest.get('schema')!r} (this importer reads {SCHEMA})")
    for rel, info in manifest["files"].items():
        p = os.path.join(bundle, rel)
        if not os.path.exists(p):
            problems.append(f"missing file {rel}")
        elif sha256(open(p, "rb").read()) != info["sha256"]:
            problems.append(f"{rel} was modified (sha256 differs)")
    knowledge = json.load(open(os.path.join(bundle, "knowledge.json"), encoding="utf-8"))
    glyphs = json.load(open(os.path.join(bundle, "glyphs.json"), encoding="utf-8"))
    if sha256(canonical({"knowledge": knowledge, "glyphs": glyphs}).encode("utf-8")) != manifest["content_hash"]:
        problems.append("content hash does not match knowledge.json + glyphs.json")
    if problems:
        raise ValueError("; ".join(problems))
    return manifest, knowledge, glyphs


def merge(bundle, project, apply):
    manifest, knowledge, glyphs = verify(bundle)
    report = {"content_hash": manifest["content_hash"], "glyphs_new": 0, "glyph_conflicts": [], "monsters_new": [], "monsters_extended": []}
    gpath = os.path.join(project, "data", "glyphs_learned.json")
    mpath = os.path.join(project, "data", "monster_stats_learned.json")
    have_g = json.load(open(gpath, encoding="utf-8")).get("glyphs", {}) if os.path.exists(gpath) else {}
    seed_path = os.path.join(project, "roguebot", "adapters", "glyph_seed.json")
    seed = json.load(open(seed_path, encoding="utf-8")).get("glyphs", {}) if os.path.exists(seed_path) else {}
    known_g = {**have_g, **seed}
    for key, ch in glyphs["glyphs"].items():
        if key not in known_g:
            have_g[key] = ch
            report["glyphs_new"] += 1
        elif known_g[key] != ch:
            report["glyph_conflicts"].append({"mask": key, "target_has": known_g[key], "bundle_has": ch})
    have_m = json.load(open(mpath, encoding="utf-8")).get("monsters", {}) if os.path.exists(mpath) else {}
    shipped_path = os.path.join(project, "monster_stats.json")
    shipped = json.load(open(shipped_path, encoding="utf-8")).get("monsters", {}) if os.path.exists(shipped_path) else {}
    for m in knowledge["monsters"]:
        s = m.get("stats") or {}
        if "hp" not in s:
            continue
        key = " ".join(m["name"].lower().split())
        target = {**shipped.get(key, {}), **have_m.get(key, {})}
        missing = {k: v for k, v in s.items() if k not in target}
        if not target:
            report["monsters_new"].append(m["name"])
        elif missing:
            report["monsters_extended"].append(m["name"])
        if missing or not target:
            have_m.setdefault(key, {}).update(missing or s)
    if apply:
        os.makedirs(os.path.dirname(gpath), exist_ok=True)
        json.dump({"glyphs": have_g}, open(gpath, "w", encoding="utf-8"), indent=0)
        json.dump({"monsters": have_m}, open(mpath, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return report


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit(__doc__)
    project = sys.argv[sys.argv.index("--into") + 1] if "--into" in sys.argv else os.getcwd()
    args = [a for a in args if a != project]
    try:
        rep = merge(open_bundle(args[0]), project, "--apply" in sys.argv)
    except ValueError as exc:
        sys.exit(f"bundle rejected: {exc}")
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    print("applied" if "--apply" in sys.argv else "dry run: nothing written (use --apply)")
