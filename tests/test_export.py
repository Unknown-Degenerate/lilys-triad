"""The knowledge export: complete, deterministic, tamper-evident, free of machine-specific strings, round-trips."""
import json
import os
import shutil
import sys
import zipfile

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, ROOT)

import export_knowledge as X  # noqa: E402
import import_knowledge as I  # noqa: E402


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("kx") / "knowledge_export")
    manifest = X.export(out, with_images=True, make_zip=True)
    return out, manifest


def test_bundle_contents_and_counts(bundle):
    out, m = bundle
    for f in ("MANIFEST.json", "knowledge.json", "glyphs.json", "briefing.md"):
        assert os.path.exists(os.path.join(out, f))
    assert os.path.isdir(os.path.join(out, "evidence")) and len(os.listdir(os.path.join(out, "evidence"))) >= 30
    k = json.load(open(os.path.join(out, "knowledge.json"), encoding="utf-8"))
    assert m["counts"]["monsters_with_stats"] == 16 and len(k["monsters"]) >= 56
    assert m["counts"]["glyphs"] >= 90 and m["counts"]["legacy_conflicts"] >= 1
    amos = next(x for x in k["monsters"] if x["name"] == "Amos King")
    assert amos["stats"]["hp"] == 100 and "Picture Book" in amos["stats"]["drops"] and amos["description"]   # card + binary joined
    assert k["rules"]["mechanics"]["altars"]["demands"].keys() == {"death", "underpants", "noise"}
    assert "Crystal" in k["rules"]["mechanics"]["floors"]["locked_descents"]["items"]
    assert any("slime_girl" in c["legacy_entry"] for c in k["legacy"]["conflicts"])           # old data flagged, not trusted


def test_bot_section_matches_the_code(bundle):
    out, _ = bundle
    k = json.load(open(os.path.join(out, "knowledge.json"), encoding="utf-8"))
    src = open(os.path.join(ROOT, "roguebot", "adapters", "monster_lily_env.py"), encoding="utf-8").read()
    for action in k["bot"]["actions"]:
        assert f'"{action}"' in src, action                      # the exported action set is the real one
    assert k["bot"]["reward_weights_default"]["R_DEPTH"] == 25.0 and set(k["bot"]["goals"]) >= {"EXPLORE", "ALTAR"}


def test_deterministic_and_clean(bundle, tmp_path):
    out, m = bundle
    again = X.export(str(tmp_path / "again"), with_images=False)
    assert again["content_hash"] == m["content_hash"]
    for name in ("knowledge.json", "glyphs.json", "briefing.md", "MANIFEST.json"):
        text = open(os.path.join(out, name), encoding="utf-8").read()
        assert not any(bad in text for bad in X.FORBIDDEN), name


def test_zip_and_verify_round_trip(bundle, tmp_path):
    out, m = bundle
    assert zipfile.ZipFile(m["zip"]).testzip() is None
    I.verify(out)                                               # untouched bundle passes
    bad = str(tmp_path / "tampered")
    shutil.copytree(out, bad)
    with open(os.path.join(bad, "knowledge.json"), "a", encoding="utf-8") as f:
        f.write(" ")
    with pytest.raises(ValueError, match="modified"):
        I.verify(bad)


def test_import_merges_without_overwriting(bundle, tmp_path):
    out, _ = bundle
    target = tmp_path / "other_project"
    (target / "data").mkdir(parents=True)
    mine = {"1" * 30: "Z"}                                      # a glyph the target learned itself
    json.dump({"glyphs": mine}, open(target / "data" / "glyphs_learned.json", "w"))
    json.dump({"monsters": {"kobold": {"hp": 99, "glyph": "k"}}}, open(target / "data" / "monster_stats_learned.json", "w"))
    dry = I.merge(out, str(target), apply=False)
    assert dry["glyphs_new"] > 80 and "Amos King" in dry["monsters_new"] and not os.path.exists(target / "roguebot")
    rep = I.merge(out, str(target), apply=True)
    g = json.load(open(target / "data" / "glyphs_learned.json"))["glyphs"]
    m = json.load(open(target / "data" / "monster_stats_learned.json", encoding="utf-8"))["monsters"]
    assert g["1" * 30] == "Z" and len(g) == rep["glyphs_new"] + 1
    assert m["kobold"]["hp"] == 99 and m["kobold"]["atk"] == [3, 5]      # the target's own value kept, missing fields added
    assert m["amos king"]["hp"] == 100
