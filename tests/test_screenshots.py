"""Regression tests on real game screenshots (tests/frames/shots, normalised to 1920x1080).

Covers: examine cards -> numbers, dialogs / prompts -> screen types, altar flows, and the false SETTINGS
classification of a crowd of orange (alerted) monsters.
"""
import glob
import os
import sys
import tempfile

import cv2
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
SHOTS = os.path.join(ROOT, "tests", "frames", "shots")
os.environ.setdefault("GLYPHS_LEARNED", os.path.join(tempfile.mkdtemp(), "glyphs.json"))

import mss  # noqa: E402

mss.mss = lambda *a, **k: type("S", (), {"monitors": [None, {"top": 0, "left": 0, "width": 1920, "height": 1080}]})()

from roguebot.adapters.discovery import DiscoveryManager  # noqa: E402
from roguebot.adapters.glyph_reader import GlyphReader, game_rect  # noqa: E402
from roguebot.adapters.screen_parser import MonsterLilyScreenParser  # noqa: E402
from roguebot.core.monsters import MonsterBook  # noqa: E402
from tests.test_hierarchy import bare_env  # noqa: E402

CARDS = {   # file: name, glyph, hp, atk, ac, hit
    "examine_moon": ("Moon", "p", 6, [2, 3], 1, 3),
    "examine_qarinah": ("Qarinah", "4", 21, [1, 4], 3, 4),
    "examine_shamir": ("Shamir", "Ħ", 60, [4, 7], 6, 9),
    "examine_slime_girl": ("Slime Girl", "3", 16, [1, 4], 3, 2),
    "examine_snake": ("Snake", "s", 7, [1, 4], 1, 1),
    "examine_strong_fat": ("Strong Fat", "F", 50, [8, 12], 2, 3),
    "examine_goodboye": ("Goodboye", "j", 15, [3, 5], 3, 1),
    "examine_kobold": ("Kobold", "k", 15, [3, 5], 2, 1),
    "examine_ahegao": ("Ahegao", "A", 60, [5, 8], 7, 6),
    "examine_amos_king": ("Amos King", "@", 100, [5, 8], 9, 7),
    "examine_cordella": ("Cordella", "ç", 10, [1, 2], 3, 1),
    "examine_doll": ("Doll", "δ", 1, [1, 1], 0, 12),
    "examine_healer": ("Healer", "Ħ", 10, [1, 2], 3, 0),
    "examine_mimic": ("Mimic", "?", 50, [2, 6], 8, 4),
    "examine_protein_golem": ("Protein Golem", "8", 330, [5, 9], 10, 10),
    "examine_ur-vine": ("Ur-Vine", "V", 50, [2, 4], 15, 4),
}


@pytest.fixture(scope="module")
def parse():
    parser = MonsterLilyScreenParser(DiscoveryManager(output_dir=tempfile.mkdtemp()))

    def run(name):
        frame = cv2.imread(os.path.join(SHOTS, name + ".png"))
        parser.capture = lambda: frame
        parser.last_frame_hash = parser.last_state = None
        state, _ = parser.process_frame()
        return state, parser
    return run


@pytest.mark.parametrize("name", sorted(CARDS))
def test_examine_card_numbers(parse, name):
    state, _ = parse(name)
    card = state.get("examine")
    assert card, f"{name}: not recognised as an examine card ({state['screen_type']})"
    want = CARDS[name]
    assert (card["name"], card["glyph"], card["hp"], card["atk"], card["ac"], card["hit"]) == want


def test_card_attacks_and_types(parse):
    assert parse("examine_cordella")[0]["examine"]["attacks"] == [
        {"name": "Dolls", "special": "Companion dolls.", "type": "Ranged"}]
    assert parse("examine_amos_king")[0]["examine"]["attacks"][0]["name"] == "Uterus Warp"
    assert parse("examine_strong_fat")[0]["examine"]["attacks"] == [{"name": "Belly Suplex", "special": "Throw."}]


def test_crowd_of_alerted_monsters_is_gameplay_not_settings(parse):
    state, _ = parse("cordella_after")
    assert state["screen_type"] == "GAMEPLAY"
    assert state["enemy_legend"] == {"δ": "Doll", "ç": "Cordella"}


def test_altar_dialogs_even_at_full_hp(parse):
    for name, words in (("altar_death_demand", "yearns for"), ("noise_offer", "demands noise"),
                        ("pantsu_demand", "desires"), ("pantsu_accepted", "pleased by your")):
        state, _ = parse(name)
        assert state["screen_type"] == "MODAL", name
        assert words in " ".join(state["modal_text"].split()).replace("| ", ""), name


def test_prompt_kinds(parse):
    s, p = parse("noise_pray")
    assert s["screen_type"] == "YES_NO_PROMPT" and p.last_extra["prompt_kind"] == "altar_noise"
    s, p = parse("pantsu_offering")
    assert s["screen_type"] == "YES_NO_PROMPT" and p.last_extra["prompt_kind"] == "altar_offer"


def test_messages_and_purity(parse):
    state, _ = parse("noise_result")
    assert any("rumbles" in m for m in state["message_log"]) and state["ui"]["purity"] == 1
    state, _ = parse("pantsu_rejected")
    assert any("god rejects" in m for m in state["message_log"])


def test_noise_bar():
    reader = GlyphReader()
    frame = cv2.imread(os.path.join(SHOTS, "altar_death_after.png"))
    assert [reader.row_text(r).count("=") for r in reader.read_rows(frame, 1500, 396, 420, 36)] == [3]
    frame = cv2.imread(os.path.join(SHOTS, "altar_death_demand.png"))
    assert [reader.row_text(r).count("=") for r in reader.read_rows(frame, 1500, 396, 420, 36)] == [0]


def test_game_rect_ignores_black_bars_and_taskbars():
    import numpy as np
    big = np.zeros((1800, 2880, 3), np.uint8)
    big[180:1620, 160:2720] = (8, 6, 6)
    assert game_rect(big) == (160, 180, 2720, 1620)
    big[1700:1800, :] = (200, 200, 200)                  # a lit taskbar below the picture
    assert game_rect(big) == (160, 180, 2720, 1620)


# ---------------------------------------------------------------- altar logic in the environment
def altar_env(tmp):
    e = bare_env()
    from roguebot.adapters.monster_lily_env import MonsterLilyEnv
    e.prayers, e.altar_done, e.altar_requirement, e.altar_visited = 0, False, None, False
    e.r_pray, e.r_altar_death, e.r_altar_visit = 1.0, 30.0, 1.0
    e._last_modal, e._last_msgs = "", []
    e.monsters = MonsterBook(learned_path=os.path.join(tmp, "m.json"))
    e.prev_hp, e.prev_max_hp, e.altar_offer, e.altar_noise = 40, 40, "yes", "yes"
    e.stairs_locked, e.crystals = False, 0
    assert MonsterLilyEnv.EVENT_RULES
    return e


def test_altar_death_flow_pays_once(parse, tmp_path):
    e = altar_env(str(tmp_path))
    demand, _ = parse("altar_death_demand")
    assert e._note_modal(demand) == 1.0                    # kneeling
    assert e.altar_requirement == "death" and not e.altar_done
    assert e._note_modal(demand) == 0.0                    # the same dialog on the next frame pays nothing
    accepted = {"modal_text": "|The goddess accepts the |\n|death of Bat. |\n|[space]: Return |"}
    assert e._note_modal(accepted) == 30.0 and e.altar_done


def test_other_demands_are_named_and_offerings_pay(parse, tmp_path):
    e = altar_env(str(tmp_path))
    e._note_modal(parse("noise_offer")[0])
    assert e.altar_requirement == "noise"
    e._note_modal(parse("pantsu_demand")[0])
    assert e.altar_requirement == "underpants"
    assert e._note_modal(parse("pantsu_accepted")[0]) == 5.0     # "The god is pleased by your offering."


def test_prompt_answers():
    e = altar_env(tempfile.mkdtemp())
    assert e._prompt_yes({"prompt_kind": "altar_offer"})
    assert e._prompt_yes({"prompt_kind": "altar_noise"})
    e.prev_hp = 10                                         # too hurt to wake the whole floor
    assert not e._prompt_yes({"prompt_kind": "altar_noise"})
    assert not e._prompt_yes({"prompt_kind": "collect_items"})


def test_examine_card_teaches_the_monster_book(parse, tmp_path):
    e = altar_env(str(tmp_path))
    state, _ = parse("examine_amos_king")
    e._note_modal(state)
    assert e.monsters.get("Amos King")["hp"] == 100
    book = MonsterBook(learned_path=str(tmp_path / "m.json"))         # persisted for the next run
    assert book.get("amos king")["atk"] == [5, 8] and book.stats_for("δ", "Doll")["hit"] == 12


def lock_env():
    from types import SimpleNamespace
    e = altar_env(tempfile.mkdtemp())
    e.parser = SimpleNamespace(last_frame_hash="A")
    e.enchants = SimpleNamespace(observe=lambda tab, items: 0.0, best=0.0)
    e._pending_enchant_reward = e._pending_bonus = 0.0
    e.descend_noops, e.crystal_rewarded, e.r_unlock, e.r_crystal = 0, False, 5.0, 3.0
    e.under_tile = ">"
    return e


def test_locked_stairs_are_detected_by_nothing_happening():
    e = lock_env()
    e._note_descend("DESCEND", "A")                  # screen identical after the key
    assert not e.stairs_locked                       # one press is not enough (a monster may have been idle)
    e._note_descend("DESCEND", "A")
    assert e.stairs_locked


def test_a_screen_change_or_other_tile_is_not_a_lock():
    e = lock_env()
    e._note_descend("DESCEND", "A")
    e.parser.last_frame_hash = "B"                   # something changed: the descent worked / monsters moved
    e._note_descend("DESCEND", "A")
    e.parser.last_frame_hash = "A"
    e._note_descend("DESCEND", "A")
    assert not e.stairs_locked and e.descend_noops == 1
    e.under_tile = "."                               # not standing on stairs: pressing descend proves nothing
    e._note_descend("DESCEND", "A")
    e._note_descend("DESCEND", "A")
    assert not e.stairs_locked


def test_crystal_collected_and_used():
    e = lock_env()
    e.stairs_locked = True
    e._note_tab("Items", [{"name": "Crystal", "qty": 1}])
    assert e.crystals == 1 and e._take_enchant_reward() == 3.0       # picked up while locked: once per floor
    e._note_tab("Items", [])
    assert not e.stairs_locked and e._take_enchant_reward() == 5.0   # used: the stairs open
    e.stairs_locked = True
    e._note_tab("Items", [{"name": "Crystal", "qty": 1}])
    assert e._take_enchant_reward() == 0.0                           # re-picking pays nothing on this floor


def test_monster_stats_file_matches_the_cards(parse):
    """monster_stats.json was typed from the screenshots once; it must never drift from what the cards say."""
    import json
    stats = json.load(open(os.path.join(ROOT, "monster_stats.json"), encoding="utf-8"))["monsters"]
    for name in CARDS:
        card = parse(name)[0]["examine"]
        entry = stats[card["name"].lower()]
        for field in ("hp", "atk", "ac", "hit", "description", "attacks"):
            assert entry[field] == card[field], (card["name"], field)
        assert entry["glyph"] == card["glyph"], card["name"]


def test_altar_zone_on_real_frames():
    from roguebot.core import features as F
    reader = GlyphReader()

    def scan(name):
        return F.scan(reader.read_map(cv2.imread(os.path.join(SHOTS, name + ".png"))))
    s = scan("altar_")                                     # empty altar, player outside the ring
    assert s["altars"] == [(13, 4)] and not s["zone_monsters"] and not s["player_in_zone"]
    s = scan("altar_ontop")                                # the player hides the altar tile
    assert s["altars"] == [(13, 6)] and s["player_on_altar"]
    s = scan("altar_death_before")                         # a bat stands ON the altar, the player on the ring
    assert s["altars"] == [(14, 6)] and len(s["zone_monsters"]) == 1
    assert s["player_in_zone"] and not s["player_on_altar"]
    s = scan("altar_death_after")                          # the bat is dead
    assert s["altars"] == [(14, 6)] and not s["zone_monsters"]
