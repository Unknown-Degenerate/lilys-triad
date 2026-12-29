from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from roguebot.adapters.episode_end import resolve


def hp(value, valid=True):
    return {"screen_type": "GAMEPLAY", "ui": {"valid": valid, "hp": value, "max_hp": 30}}


def run(monkeypatch, states, ocr=""):
    monkeypatch.setattr("roguebot.adapters.episode_end.time.sleep", lambda _: None)
    stream = iter(states[1:])
    frame = object() if ocr else None
    parser = SimpleNamespace(
        process_frame=lambda: (next(stream, states[-1]), frame), _extract_text=lambda *a, **kw: ocr
    )
    env = SimpleNamespace(
        TERMINAL_SCREENS=("PRESS_ANY_KEY", "MAIN_MENU"),
        parser=parser,
        best_floor=1,
        steps=148,
        _voyeur_event=Mock(),
    )
    result = resolve(env, states[0], frame)[2]
    assert env._voyeur_event.call_count == int(result is not None)
    return result


def test_zero_not_a_death(monkeypatch):
    assert run(monkeypatch, [hp(0), hp(4), hp(4)]) is None
    assert run(monkeypatch, [hp(0, False)]) is None


def test_unknown_delayed_death(monkeypatch):
    out = run(monkeypatch, [hp(0), {"screen_type": "UNKNOWN"}, {"screen_type": "DEATH"}])
    assert out[1:3] == (-200.0, True) and out[3]["outcome"] == "death"
    assert not out[3]["truncated"]


@pytest.mark.parametrize("screen", ["PRESS_ANY_KEY", "UNKNOWN", "MAIN_MENU"])
def test_ambiguous_truncation(monkeypatch, screen):
    out = run(monkeypatch, [{"screen_type": screen}])
    assert out[1:3] == (0.0, True) and out[3]["truncated"] and out[3]["outcome"] == "terminal_unknown"


def test_zero_timeout(monkeypatch):
    out = run(monkeypatch, [hp(0)])
    assert out[1] == 0 and out[3]["truncated"]


def test_no_input_on_transition(monkeypatch):
    out = run(
        monkeypatch, [hp(0)] * 10 + [{"screen_type": "UNKNOWN"}] * 53 + [{"screen_type": "PRESS_ANY_KEY"}]
    )
    assert out[3]["first_signal"] == "zero_hp" and out[3]["outcome"] == "terminal_unknown"


def test_victory_precedence(monkeypatch):
    assert run(monkeypatch, [{"screen_type": "PRESS_ANY_KEY"}], "YOU WON!")[3]["outcome"] == "victory"
    assert run(monkeypatch, [{"screen_type": "VICTORY"}])[3]["outcome"] == "victory"


def test_transient_noise(monkeypatch):
    assert run(monkeypatch, [{"screen_type": "UNKNOWN"}, hp(1), hp(1)]) is None


def test_alternating_hud_needs_two_consistent_positive_readings(monkeypatch):
    out = run(monkeypatch, [hp(0), hp(20), hp(0), hp(2), {"screen_type": "DEATH"}])
    assert out[3]["outcome"] == "death"


def test_normal_frame_no_poll(monkeypatch):
    assert run(monkeypatch, [hp(10)]) is None


def test_ocr_ambiguous_line(monkeypatch):
    out = run(monkeypatch, [{"screen_type": "PRESS_ANY_KEY"}], "Pending choice. The enemy escaped.")
    assert out[3]["outcome"] == "terminal_unknown"


def test_repeated_death_line(monkeypatch):
    out = run(monkeypatch, [{"screen_type": "UNKNOWN"}], "You died!\nPress any key")
    assert out[3]["outcome"] == "death" and out[3]["passive_rechecks"] == 1


def test_single_ocr_read_does_not_override_recovery(monkeypatch):
    assert run(monkeypatch, [{"screen_type": "UNKNOWN"}, hp(8), hp(8)], "You died!") is None
