from roguebot.core.facts import Facts
from roguebot.distributed.actor import _Probe


class LowEnv:
    observation_space = action_space = None
    action_names = ["N", "S", "WAIT"]
    progress_cells = 0

    def __init__(self):
        self.current = Facts(player=(0, 0), depth=1, passable={(0, 0)}, hp=1)
        self.actions = []

    def reset(self, seed=None, options=None):
        return {}, {}

    def facts(self):
        return self.current

    def step(self, action):
        self.actions.append(action)
        return {}, 0.0, False, False, {"changed": False}

    def close(self):
        pass


class ScriptedGuard:
    def __init__(self, instructions):
        self.instructions = iter(instructions)

    def reset(self):
        pass

    def step(self, *args):
        return next(self.instructions, None)


def test_training_probe_restarts_a_loop():
    low = LowEnv()
    probe = _Probe(low, "fake", "base", None)
    probe.reset()
    probe.guard = ScriptedGuard([("restart",)])

    _, _, term, trunc, info = probe.step(0)

    assert not term and trunc
    assert info["outcome"] == "loop_restart"
    assert probe.evaluation.last_record["outcome"] == "loop_restart"


def test_training_probe_perturbs_repeated_actions(monkeypatch):
    low = LowEnv()
    probe = _Probe(low, "fake", "base", None)
    probe.reset()
    probe.guard = ScriptedGuard([("perturb", 2)])
    probe.step(0)
    monkeypatch.setattr("roguebot.distributed.actor.random.choice", lambda choices: "S")

    probe.step(0)

    assert low.actions == [0, 1]
    assert probe.perturb == 1


def test_known_prompt_classification():
    from roguebot.adapters.monster_lily_env import MonsterLilyEnv

    assert MonsterLilyEnv._known_prompt({"screen_type": "OVERWRITE_SAVE"})
    for kind in ("collect_items", "use_crystal", "pee", "altar_offer", "altar_noise"):
        assert MonsterLilyEnv._known_prompt({"screen_type": "YES_NO_PROMPT", "prompt_kind": kind})
    assert not MonsterLilyEnv._known_prompt({"screen_type": "YES_NO_PROMPT", "prompt_kind": "mystery"})


def test_prompt_perturbation_uses_menu_safe_action(monkeypatch):
    low = LowEnv()
    low.action_names = ["N", "S", "WAIT", "CANCEL"]
    low.current.prompt = True
    probe = _Probe(low, "fake", "base", None)
    probe.reset()
    probe.guard = ScriptedGuard([("perturb", 2)])
    probe.step(0)
    monkeypatch.setattr("roguebot.distributed.actor.random.choice", lambda choices: "CANCEL")

    probe.step(0)

    assert low.actions == [0, 3]
    assert probe.perturb == 1


def test_screen_hash_is_part_of_loop_signature():
    class CaptureGuard:
        def __init__(self):
            self.signatures = []

        def reset(self):
            pass

        def step(self, signature, *args):
            self.signatures.append(signature)
            return None

    low = LowEnv()
    probe = _Probe(low, "fake", "base", None)
    probe.reset()
    guard = CaptureGuard()
    probe.guard = guard
    low.current.screen_type = "INVENTORY"
    low.current.screen_hash = "a"
    probe.step(0)
    low.current.screen_hash = "b"
    probe.step(0)

    assert [signature[:2] for signature in guard.signatures] == [("INVENTORY", "a"), ("INVENTORY", "b")]


def test_probe_forwards_replan_and_outer_labels():
    low = LowEnv()
    probe = _Probe(low, "fake", "base", None)
    probe.reset()
    probe.set_evaluation_labels("DESCEND", "PICK_UP")
    probe.guard = ScriptedGuard([("replan",)])

    _, _, term, trunc, info = probe.step(0)
    record = probe.evaluation.finish("death")

    assert not term and not trunc
    assert info["loop_instruction"] == ("replan",)
    assert probe.perturb == 0
    assert record["strategies"] == ["DESCEND"]
    assert record["tactics"] == ["PICK_UP"]


def test_supervisor_preserves_terminal_death_over_restart_instruction():
    from roguebot.core.supervisor import Supervisor

    class TerminalEnv:
        action_names = ["WAIT"]
        progress_cells = 0

        def __init__(self):
            self.current = Facts(player=(0, 0), depth=1, passable={(0, 0)}, hp=1)

        def reset(self):
            return {}, {"status": "PLAYING"}

        def facts(self):
            return self.current

        def step(self, action):
            return {}, 0.0, True, False, {"outcome": "death"}

        def close(self):
            pass

    class Agent:
        strategy = "DESCEND"
        tactic = "GOTO_STAIRS"

        def reset(self):
            pass

        def act(self, obs, env):
            return 0

        def instruct(self, instruction):
            raise AssertionError("terminal steps must not be replanned")

    supervisor = Supervisor(lambda: TerminalEnv(), Agent(), log=lambda message: None,
                            max_steps=5, victory_pause=0)
    supervisor.guard = ScriptedGuard([("restart",)])
    stats = supervisor.run(episodes=1)

    assert supervisor.last_evaluation["outcome"] == "death"
    assert stats["deaths"] == 1 and stats["truncated"] == 0


def test_executor_forwards_labels_and_replan():
    import pytest
    pytest.importorskip("numpy")
    pytest.importorskip("gymnasium")
    import numpy as np
    from roguebot.compat import spaces
    from roguebot.core.tiers import ExecutorEnv, Strategy, Tactic

    class ObsLowEnv(LowEnv):
        observation_space = spaces.Dict({
            "map": spaces.Box(0, 1, (1, 1, 1), dtype=np.float32),
            "vec": spaces.Box(-1, 1, (2,), dtype=np.float32),
        })
        action_space = spaces.Discrete(3)

        def obs(self):
            return {"map": np.zeros((1, 1, 1), np.float32), "vec": np.zeros(2, np.float32)}

        def reset(self, seed=None, options=None):
            self.current = Facts(player=(0, 0), depth=1, passable={(0, 0)}, hp=1)
            return self.obs(), {}

        def step(self, action):
            super().step(action)
            return self.obs(), 0.0, False, False, {"changed": False}

    probe = _Probe(ObsLowEnv(), "fake", "base", None)
    env = ExecutorEnv(probe, p_random=0.0)
    env.reset()
    env.strategy, env.tactic, env.age, env.target = Strategy.DESCEND, Tactic.PICK_UP, 0, None
    env.shaper.begin(env.tactic, probe.facts(), None)
    probe.guard = ScriptedGuard([("replan",)])
    original_pick = env._pick
    picks = []

    def pick(facts):
        picks.append((env.strategy, env.tactic))
        original_pick(facts)

    env._pick = pick
    _, _, term, trunc, info = env.step(0)
    record = probe.evaluation.finish("death")

    assert not term and not trunc
    assert len(picks) == 1                         # replan reached the owning tier
    assert info["loop_instruction"] == ("replan",)
    assert record["strategies"] == ["DESCEND"]
    assert record["tactics"] == ["PICK_UP"]
    env.close()
