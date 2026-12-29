"""Fast paths must leave observations and input ordering intact."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from roguebot.adapters import glyph_reader as glyphs
from roguebot.adapters.enchant_tracker import EnchantTracker
from roguebot.adapters.monster_lily_env import MonsterLilyEnv
from roguebot.adapters.ocr_backend import CachedOCR
from roguebot.adapters.worker_telemetry import WorkerTelemetry
from roguebot.adapters.controller import Controller
from roguebot.adapters.screen_parser import MonsterLilyScreenParser


def env():
    e = MonsterLilyEnv.__new__(MonsterLilyEnv)
    e.steps, e.enchant_scan_gap, e._enchant_scan_step = 10, 5, 9
    e._enchant_dirty, e._inventory_changed_at = False, -999
    e.enchants, e._item_cache = EnchantTracker(), {"old": {}}
    e._last_screen_type, e._inventory_snapshot = "GAMEPLAY", None
    e.crystals, e.stairs_locked, e._pending_enchant_reward = 0, False, 0.
    return e


def test_mutation_survives_cooldown_and_incomplete_scans():
    e = env()
    calls = []
    def scan():
        calls.append(e.steps)
        e._note_tab("Items", [])
        if len(calls) > 1:
            e._note_tab("Equip", [])
    e._open_inventory, e._finish_inventory = scan, lambda: None
    state = {"screen_type": "GAMEPLAY"}
    e._enchant_check(state, "PICKUP", ["Nothing here"])
    assert not e._enchant_dirty
    e._enchant_check(state, "PICKUP", [])
    assert not e._item_cache and e._enchant_dirty
    for step in range(11, 30):
        e.steps = step
        e._enchant_check(state, "UP", [])
    assert calls == [14, 19] and not e._enchant_dirty
    assert not e._equip_best() and not e._drop_worst_armor()
    assert calls == [14, 19]
    e._enchant_check(state, "USE_ITEM", ["+1 Axe -> +2 Axe"])
    assert e._enchant_dirty and not e.enchants.ready()


@pytest.mark.parametrize("macro", ["_equip_best", "_drop_worst_armor"])
def test_one_menu_scan_for_requested_macro(macro):
    e = env()
    e._inventory_changed()
    e.steps += 1
    keys = []
    tabs = iter(["Items", "Equip", "Brands", "Items"])
    e.controller = SimpleNamespace(send_key=lambda k, **kw: keys.append(k) or True)
    e._inv_reader = lambda: SimpleNamespace(read_list=lambda _: {"tab": next(tabs), "items": []})
    e._wait_frame = lambda predicate, **kw: predicate(None, None)
    e._finish_inventory = lambda: None
    assert not getattr(e, macro)()
    e.steps += 10
    e._enchant_check({"screen_type": "GAMEPLAY"}, "WAIT", [])
    assert keys.count("i") == 1 and not e._enchant_dirty and e.enchants.ready()


def test_ocr_content_shape_and_mode_lru():
    backend = SimpleNamespace(name="test", read=lambda *args: "")
    c = CachedOCR(backend, max_entries=2)
    x = np.zeros((8, 4), np.uint8)
    c.read(x)
    c.read(x.copy())
    c.read(x, psm=7)
    c.read(x.T)
    c.read(x)
    x[0, 0] = 1
    c.read(x)
    assert c.hits == 1 and c.calls == 5


def test_target_change_forgets_persistent_display():
    c = Controller()
    closed = []
    c._x = SimpleNamespace(close=lambda: closed.append(True))
    c._connection = (10, ":99", 123)
    c._window = object()
    c.set_target_pid(456)
    assert closed and c._connection is None and c._window is None and c.target_pid == 456


def test_native_cells_match_numpy(monkeypatch):
    native = glyphs._native_cells
    if native is None:
        pytest.skip("native cell reader disabled or unbuilt")
    rng = np.random.default_rng(125)
    for h, w, offset in [(72, 90, 0), (181, 250, -1), (179, 233, 1), (360, 600, 0)]:
        for colors in (2, 256):
            frame = rng.integers(0, colors, (h, w, 3), dtype=np.uint8)
            monkeypatch.setattr(glyphs, "_native_cells", native)
            got = glyphs.cell_masks(frame, 0, 0, 8, 5, dx=offset)
            monkeypatch.setattr(glyphs, "_native_cells", None)
            ref = glyphs.cell_masks(frame, 0, 0, 8, 5, dx=offset)
            for both in zip(got, ref):
                np.testing.assert_array_equal(*both)


def test_feed_and_profile_without_display(tmp_path, monkeypatch):
    monkeypatch.setenv("ML_FEED_DIR", str(tmp_path))
    monkeypatch.setenv("ML_STATE_FEED", "1")
    monkeypatch.setenv("ML_CPU_PROFILE", "1")
    e, t = env(), WorkerTelemetry()
    state = {"screen_type": "GAMEPLAY", "map": [["@"]]}
    t.publish(e, state)
    first = json.loads(t.path("json").read_text())
    assert first["state"]["inventory"] is None and first["seq"] == 1
    e._note_tab("Items", [{"name": "+2 Ring", "qty": np.int32(1), "kind": "armor"}])
    e._note_tab("Equip", [])
    t.publish(e, state, 1, 0.0)
    assert json.loads(t.path("json").read_text())["state"]["inventory"]["Items"][0]["qty"] == 1
    t.feed = "record"
    for i in range(2):
        t.publish(e, state, i, 0.0)
    assert [json.loads(l)["seq"] for l in t.path("jsonl").read_text().splitlines()] == [3, 4]
    result = (state, 0., True, False, {})
    assert t.timed(lambda action: result, 2) is result
    assert t.path("prof").stat().st_size


def test_settled_frame_consumed_once():
    p = MonsterLilyScreenParser.__new__(MonsterLilyScreenParser)
    p.last_state, p.last_frame_hash, p.last_extra = {"screen_type": "MODAL"}, "A", {}
    p._signature = lambda f: "A"
    first = np.zeros((1, 1, 3), np.uint8)
    second = first.copy()
    p._settled_frame, p.capture = first, lambda: second
    assert p.process_frame()[1] is first
    assert p.process_frame()[1] is second


@pytest.mark.parametrize(("macro", "expected"), [("_equip_best", "u"), ("_drop_worst_armor", "d")])
def test_mutating_macro_reuses_menu_then_invalidates(monkeypatch, macro, expected):
    e = env()
    monkeypatch.setattr("roguebot.adapters.monster_lily_env.time.sleep", lambda _: None)
    e.equipped_score = {"armor": 1.0}
    e._inventory_changed()
    e.steps += 1
    keys = []
    item = dict(name="+2 Armor", kind="armor", key="a", qty=1)
    tabs = iter(["Items", "Equip", "Brands", "Items"])
    def read(_):
        tab = next(tabs)
        return {"tab": tab, "items": [item] if tab == "Items" else []}
    e.controller = SimpleNamespace(send_key=lambda k, **kw: keys.append(k) or True)
    e._inv_reader = lambda: SimpleNamespace(read_list=read)
    e._item_detail = lambda it: dict(hotkeys=["u", "d"], ac=4, level_too_low=False)
    e._wait_frame = lambda predicate, **kw: predicate(None, None)
    e._finish_inventory = lambda: None
    assert getattr(e, macro)()
    e._enchant_check({"screen_type": "GAMEPLAY"}, macro, [])
    assert keys == ["i", "Tab", "Tab", "Tab", "a", expected]
    assert e._enchant_dirty and not e.enchants.ready() and e._inventory_snapshot is None
    assert e._pending_enchant_reward > 0


def test_telemetry_preserves_step_and_episode(tmp_path, monkeypatch):
    from gym_wrapper import MonsterLilyGymWrapper
    monkeypatch.setenv("ML_FEED_DIR", str(tmp_path))
    monkeypatch.setenv("ML_STATE_FEED", "record")
    monkeypatch.setenv("ML_CPU_PROFILE", "1")
    state = {"screen_type": "GAMEPLAY", "map": [], "ui": {"floor": 1}}
    e = SimpleNamespace(num_actions=15, reset=lambda: state,
                        step=lambda a: (state, 0.25, True, {"truncated": True}),
                        _last_action="UP")
    wrapper = MonsterLilyGymWrapper(e)
    wrapper.reset()
    obs, reward, terminated, truncated, info = wrapper.step(0)
    assert reward == 0.25 and not terminated and truncated and info["truncated"]
    records = list(map(json.loads, wrapper.telemetry.path("jsonl").read_text().splitlines()))
    assert [(r["action"], r["episode"], r["done"]) for r in records] == [(None, 1, False), (0, 1, True)]
    assert obs["map"].shape == wrapper.observation_space["map"].shape
