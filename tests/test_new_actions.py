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


def test_items_the_bot_used_to_ignore():
    s = F.scan(grid(c10_3="\u25cf", c11_3="\u00f6"))
    assert s["items"] == [(10, 3), (11, 3)] and not s["monsters"]


def test_urine_altar_flow():
    e = bare_env()
    e.altar_requirement, e.altar_done, e.prayers, e._last_modal = None, False, 0, ""
    e.r_pray, e.r_altar_death = 1.0, 30.0
    e._note_altar_text("| ::You kneel to pray:: |\n| *whisper* A god demands fresh |\n| urine. |")
    assert e.altar_requirement == "urine"
    ask = {"prompt_kind": "pee"}
    assert not e._prompt_yes(ask)                      # not on the altar
    e.under_tile = "_"
    assert e._prompt_yes(ask)
    e.bladder_ready = False
    assert not F.offering_pending(e)
    e.bladder_ready = True
    assert F.offering_pending(e)
    e.monsters = None
    assert e._note_modal({"modal_text": "| The god is pleased with your |\n| offering. |"}) == 5.0
    assert e.altar_done and not e._prompt_yes(ask)


def test_p_is_pressed_on_the_altar_when_the_bladder_is_full():
    e = bare_env()
    e.altar_requirement, e.altar_done = "urine", False
    pressed = []
    e.controller = type("C", (), {"send_key": lambda self, k, delay=None: pressed.append(k)})()
    e.parser = type("P", (), {"process_frame": lambda self: ({"screen_type": "MODAL"}, None)})()
    ring = {f"c{x}_{y}": "\ue000" for x in (12, 13, 14) for y in (7, 8, 9) if (x, y) != (13, 8)}
    on_altar = {"screen_type": "GAMEPLAY", "map": grid(c13_8="@", **ring), "ui": {"bladder": True}}
    e._offer_if_ready(dict(on_altar, ui={"bladder": False}), None)
    e._offer_if_ready(dict(on_altar, map=grid(c13_8="@")), None)
    assert pressed == []
    e._offer_if_ready(on_altar, None)
    assert pressed == ["p"] and e.under_tile == "_"


def test_unchanged_inventory_does_not_retry_same_consumable():
    e = object.__new__(MonsterLilyEnv)
    items = [
        {"key": "a", "name": "Identify", "kind": "consumable", "qty": 1},
        {"key": "b", "name": "Potion", "kind": "consumable", "qty": 1},
    ]
    lst = {"items": items}
    signature = e._inventory_signature(lst)
    e._use_attempt = {"name": "Identify", "signature": signature}

    cons, _ = e._consumables_after_attempt(lst, items)
    assert [item["name"] for item in cons] == ["Potion"]

    changed = {"items": [dict(items[0], qty=2), items[1]]}
    cons, _ = e._consumables_after_attempt(changed, changed["items"])
    assert "Identify" in [item["name"] for item in cons]


def test_identify_selects_a_listed_target(monkeypatch):
    e = object.__new__(MonsterLilyEnv)
    pressed = []
    e.controller = type("C", (), {"send_key": lambda self, k, delay=None: pressed.append(k)})()
    reader = type("R", (), {"read_target_list": lambda self, frame: {"items": [
        {"key": "e", "name": "Identify"}, {"key": "c", "name": "Thick Silver"}]}})()
    e._inv_reader = lambda: reader
    e.parser = type("P", (), {"process_frame": lambda self: ({"screen_type": "GAMEPLAY"}, "after")})()
    monkeypatch.setattr("roguebot.adapters.monster_lily_env.time.sleep", lambda _: None)

    state, frame = e._identify_target(
        {"screen_type": "MODAL", "modal_text": "|Identify which item? |"}, "before")
    assert pressed == ["c"]                         # never target the reusable Identify toy
    assert state["screen_type"] == "GAMEPLAY" and frame == "after"


def test_identify_cancels_an_unchanged_target_menu(monkeypatch):
    e = object.__new__(MonsterLilyEnv)
    pressed = []
    e.controller = type("C", (), {"send_key": lambda self, k, delay=None: pressed.append(k)})()
    reader = type("R", (), {"read_target_list": lambda self, frame: {"items": [
        {"key": "c", "name": "Thick Silver"}]}})()
    e._inv_reader = lambda: reader
    states = iter([
        ({"screen_type": "MODAL", "modal_text": "|Identify which item? |"}, "still-open"),
        ({"screen_type": "GAMEPLAY"}, "closed"),
    ])
    e.parser = type("P", (), {"process_frame": lambda self: next(states)})()
    monkeypatch.setattr("roguebot.adapters.monster_lily_env.time.sleep", lambda _: None)

    state, frame = e._identify_target(
        {"screen_type": "MODAL", "modal_text": "|Identify which item? |"}, "before")
    assert pressed == ["c", "Escape"]
    assert state["screen_type"] == "GAMEPLAY" and frame == "closed"
