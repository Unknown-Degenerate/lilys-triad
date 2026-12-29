from types import SimpleNamespace as NS
from unittest.mock import Mock
import pytest
from roguebot.adapters.action_audit import audit_step


@pytest.mark.parametrize(
    "answers,expect",
    [
        ([], "skipped"),
        ([True], "executed"),
        ([False], "failed"),
        ([True, False], "partial"),
        ([False, True], "partial"),
        ([True, True], "executed"),
    ],
)
def test_status(answers, expect):
    driver = NS(send_key=Mock(side_effect=[True] + answers + [True]))
    e = NS(controller=driver, _last_screen_type="GAMEPLAY", _last_action="THROW")

    @audit_step
    def step(env, action):
        env.controller.send_key("a")
        env.controller._requested = True
        for _ in answers:
            env.controller.send_key("t")
        env.controller._requested = False
        env.controller.send_key("Escape")
        return {}, 0.0, False, {}

    rec = step(e, 13)[3]["input_audit"]
    assert rec["status"] == expect and rec["accepted_keys"] == sum(answers)
    assert len(rec["events"]) == len(answers) + 2 and e.controller is driver


def test_controller_restored_after_error():
    original = NS()
    e = NS(controller=original)

    @audit_step
    def step(env, action):
        raise ValueError("test")

    with pytest.raises(ValueError):
        step(e, 0)
    assert e.controller is original
