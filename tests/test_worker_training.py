"""Training regressions without a running game, display, or user checkpoints."""

from pathlib import Path
from unittest.mock import Mock

import cv2
import pytest
from test_hierarchy import FakeGame, MonsterLilyGymWrapper, bare_env
from roguebot.adapters import dry_nurse
from roguebot.adapters.glyph_reader import normalise


def test_first_floor_stairs_deadline():
    e = bare_env()
    e.stairs_deadline = 4000
    e._reset_progress_trackers()
    e.steps = 3999
    assert not e._stairs_timeout({})
    e.steps = 4000
    assert e._stairs_timeout({})
    assert not e._stairs_timeout({"enemy_legend": {">": "Descent"}})
    assert not e._stairs_timeout({})
    e._reset_progress_trackers()
    assert e._stairs_timeout({})
    assert not e._stairs_timeout({"map": [[">"]]})
    e._reset_progress_trackers()
    e._note_stairs({"map": [[">"]]}, initial=True)
    assert not e._stairs_timeout({})
    e._reset_progress_trackers()
    e.best_floor = 2
    assert not e._stairs_timeout({})
    e.best_floor, e.stairs_deadline = 1, 0
    assert not e._stairs_timeout({})


@pytest.mark.skipif(
    not (dry_nurse.KIT / "_pbps.so").is_file(),
    reason="requires Docker/native PBPS build",
)
@pytest.mark.parametrize("mode,intervene", [("observe", False), ("reset", True)])
def test_nurse_uses_low_decisions_and_never_masks_death(monkeypatch, mode, intervene):
    monkeypatch.setenv("ML_DRY_NURSE", mode)
    game = FakeGame()
    game._voyeur_event = Mock()
    env = MonsterLilyGymWrapper(game)
    env.reset()
    checks = []
    for i in range(1, 271):
        _, reward, term, trunc, info = env.step(4)
        if "dry_nurse" in info:
            checks.append(info["dry_nurse"])
        assert not term and trunc == (intervene and i == 270) and reward == -0.05
    assert [x["step"] for x in checks] == [90, 180, 270]
    assert checks[-1]["progress_window"] == [1, 250]
    assert checks[-1]["flags"] & 8
    assert game._voyeur_event.call_count == int(intervene)
    if intervene:
        assert info["outcome"] == "dry_nurse"
    env.reset()
    assert env.nurse.steps == 0
    for _ in range(269):
        env.step(4)
    game.step = lambda _: (game._state(), -200.0, True, {"outcome": "death"})
    _, reward, term, trunc, info = env.step(4)
    assert term and not trunc and reward == -200.0 and info["outcome"] == "death"


def test_640_replay_hud_and_player(tmp_path, monkeypatch):
    from roguebot.adapters.discovery import DiscoveryManager
    from roguebot.adapters.screen_parser import MonsterLilyScreenParser
    from roguebot.core.features import scan

    monkeypatch.setenv("GLYPHS_LEARNED", str(tmp_path / "glyphs.json"))
    parser = MonsterLilyScreenParser(DiscoveryManager(output_dir=str(tmp_path)))
    image = cv2.imread(str(Path(__file__).parent / "frames/shots/throw_before.png"))
    small = cv2.resize(normalise(image), (640, 360), interpolation=cv2.INTER_AREA)
    parser.capture = lambda: normalise(small)
    state, _ = parser.process_frame()
    assert state["screen_type"] == "GAMEPLAY"
    ui = state["ui"]
    assert ui["valid"] and (ui["hp"], ui["max_hp"], ui["floor"]) == (30, 30, 1)
    assert scan(state["map"])["player"] == (13, 8)


def test_smoke_requires_valid_map_and_real_input():
    import json
    from types import SimpleNamespace

    from gymnasium.spaces import Discrete
    from tools.worker_smoke import check

    raw = SimpleNamespace(controller=SimpleNamespace(xtest_count=0))
    low = SimpleNamespace()

    class Simulated:
        action_space = Discrete(20)

        def reset(self):
            self.i = 0
            low.last_state = dict(screen_type="GAMEPLAY", ui=dict(valid=True, hp=1))
            return self.observe(), {}

        def observe(self):
            low.last_state["map"] = [["@"] + ["."] * 26] + [
                ["." if self.i % 2 else "#"] * 27
            ] * 11
            return {}

        def step(self, action):
            self.i += 1
            raw.controller.xtest_count += self.send
            return (
                self.observe(),
                0,
                False,
                False,
                {"input_audit": {"status": "executed"}},
            )

    game = Simulated()
    game.send = 0
    assert not check(game, low, raw, steps=32)["passed"]
    game.send = 1
    report = json.loads(json.dumps(check(game, low, raw, steps=32)))
    assert report["passed"]
    assert type(report["actions"]) is int
    assert report["actions"] == 20
