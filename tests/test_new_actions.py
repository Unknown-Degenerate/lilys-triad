"""Diagonals, throwing, the crystal / portal flow, Labs depth and the HUD OCR filter."""
import os

import cv2
import pytest

from test_hierarchy import grid, bare_env
from test_screenshots import parse, SHOTS                    # noqa: F401  (fixture)
from roguebot.adapters.screen_parser import MonsterLilyScreenParser as P
from roguebot.adapters.monster_lily_env import MonsterLilyEnv
from roguebot.core import features as F


def test_diagonal_moves_track_the_tile_stepped_on():
    e = bare_env()
    e._track_under("UP_LEFT", grid(c12_5="_"))
    assert e.under_tile == "_"
    assert F.nearest((13, 6), [(10, 3)]) == 3


def test_map_tiles_in_the_hud_are_not_sent_to_ocr():
    assert not P._looks_like_text({"chars": list("?? |? ?-?"), "unknown": 5})
    assert P._looks_like_text({"chars": list("p Mo?n"), "unknown": 1})
    assert P._legend_part({"col0": 8, "chars": list("??"), "keys": [], "unknown": 2, "fg": []}) is None
    chars = list("p Moon    ??")
    row = P._legend_part({"col0": 1, "chars": chars, "keys": [], "unknown": 2, "fg": chars})
    assert "".join(row["chars"]) == "p Moon" and row["unknown"] == 0


def test_labs_floors_continue_after_the_halls():
    e = bare_env()
    e.best_floor = 8
    for _ in range(2):
        e._floor_progress({"valid": True, "area": "Labs", "floor": 1}, grid())
    assert e.best_floor == 9


def test_throw_does_nothing_without_a_target():
    e = bare_env()
    e.prev_map = grid()
    assert MonsterLilyEnv._throw(e) is False          # no controller on this object: nothing was pressed


def test_throw_item_rows():
    m = MonsterLilyEnv.THROW_ITEM_RX.match("|a ÷ Steel Egg x6         |")
    assert m.group(1) == "a" and m.group(3).startswith("Steel Egg")


def shot(name):
    return cv2.imread(os.path.join(SHOTS, name + ".png"))


def test_throw_walks_through_list_item_confirm(parse):
    _, parser = parse("throw_before")
    screens, pressed = {"now": "throw_before"}, []

    class Keys:
        def send_key(self, key, delay=None):
            pressed.append(key)
            screens["now"] = {"t": "throw_list", "a": "throw_aim"}.get(key, "throw_before")

    parser.capture = lambda: shot(screens["now"])
    e = bare_env()
    e.parser, e.controller = parser, Keys()
    e.prev_map = grid(c13_9="p")
    e.enchants = type("E", (), {"invalidate": lambda self: None})()
    assert e._throw() is True
    assert pressed == ["t", "a", "Return"]            # Steel Egg first, Enter only on the aim dialog


def test_new_dialogs_are_recognised(parse):
    state, _ = parse("crystal_prompt")
    assert state["screen_type"] == "YES_NO_PROMPT" and state["prompt_kind"] == "use_crystal"
    state, _ = parse("portal_splits")
    assert "portal splits" in state["modal_text"].lower()
    state, _ = parse("barrier_fades")
    assert "barrier fades" in state["modal_text"].lower()
    state, _ = parse("labs_1")
    assert state["ui"]["area"] == "Labs" and state["ui"]["floor"] == 1
    state, _ = parse("portal_hint")
    assert state["ui"]["crystal"] and any("[space]: Descend" in l for l in state["message_log"])
