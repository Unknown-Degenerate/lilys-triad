import json

import pytest

from roguebot.core.evaluation import EvaluationTracker
from roguebot.core.facts import Facts
from roguebot.core.supervisor import Supervisor


BASE_GEAR = {"weapon": 0.0, "armor": 10.0}
UPGRADED_GEAR = {"weapon": 3.0, "armor": 10.0}


def make_facts(depth=1, stairs=(), inventory=0, equipment=BASE_GEAR):
    return Facts(depth=depth, stairs=list(stairs), inv_count=inventory, equipment=equipment)


def test_tracks_stairs_floor_completion_boss_and_gear(tmp_path):
    path = tmp_path / "evaluation.jsonl"
    tracker = EvaluationTracker(boss_floor=3, path=str(path), context={"game": "monsterlily", "worker": ":99"})
    tracker.start(make_facts())
    tracker.update(make_facts(stairs=[(2, 2)], inventory=1, equipment=UPGRADED_GEAR))
    tracker.update(make_facts(depth=2, inventory=1, equipment=UPGRADED_GEAR))
    tracker.update(make_facts(depth=3, inventory=1, equipment=UPGRADED_GEAR))
    record = tracker.finish("victory")

    assert record["stairs_found"] is True
    assert record["stairs_floors"] == [1]
    assert record["floor_completed"] is True
    assert record["floors_completed"] == 2
    assert record["boss_reached"] is True
    assert record["looted"] is True
    assert record["equipped"] is True
    assert record["prepared_descent"] is True
    assert record["unprepared_death"] is False
    assert record["failures"] == []
    assert record["steps"] == 3
    assert record["game"] == "monsterlily" and record["worker"] == ":99"

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["deepest_floor"] == 3
    summary = tracker.summary()
    assert summary["episodes"] == 1
    assert summary["stairs_found_rate"] == 1.0
    assert summary["floor_completion_rate"] == 1.0
    assert summary["boss_reached_rate"] == 1.0
    assert summary["equipped_rate"] == 1.0


@pytest.mark.parametrize("inventory,equipment,expected", [
    (0, BASE_GEAR, True),
    (1, BASE_GEAR, True),
    (0, UPGRADED_GEAR, True),
    (1, UPGRADED_GEAR, False),
])
def test_unprepared_death_requires_loot_and_equipment(inventory, equipment, expected):
    tracker = EvaluationTracker(boss_floor=8)
    tracker.start(make_facts())
    tracker.update(make_facts(stairs=[(2, 2)], inventory=inventory, equipment=equipment))
    tracker.update(make_facts(depth=2, inventory=inventory, equipment=equipment))
    record = tracker.finish("death")

    assert record["floor_completed"] is True
    assert record["unprepared_death"] is expected
    assert record["prepared_descent"] is (not expected)
    assert ("unprepared_descent" in record["failures"]) is expected


def test_unknown_equipment_does_not_invent_an_unprepared_death():
    tracker = EvaluationTracker()
    tracker.start(make_facts(equipment=None))
    tracker.update(make_facts(stairs=[(2, 2)], inventory=1, equipment=None))
    tracker.update(make_facts(depth=2, inventory=1, equipment=None))
    record = tracker.finish("death")

    assert record["looted"] is True
    assert record["equipped"] is None
    assert record["prepared_descent"] is None
    assert record["unprepared_death"] is None


def test_summary_aggregates_rates_and_failure_reasons():
    tracker = EvaluationTracker(boss_floor=2)

    tracker.start(make_facts())
    tracker.update(make_facts(stairs=[(2, 2)], inventory=1, equipment=UPGRADED_GEAR))
    tracker.update(make_facts(depth=2, inventory=1, equipment=UPGRADED_GEAR))
    tracker.finish("victory")

    tracker.start(make_facts())
    tracker.finish("death")

    tracker.start(make_facts())
    tracker.update(make_facts(stairs=[(2, 2)]))
    tracker.finish("loop_restart")

    summary = tracker.summary()
    assert summary["episodes"] == 3
    assert summary["outcomes"] == {"death": 1, "loop_restart": 1, "victory": 1}
    assert summary["boss_reached_rate"] == pytest.approx(1 / 3)
    assert summary["floor_completion_rate"] == pytest.approx(1 / 3)
    assert summary["pathological_rate"] == pytest.approx(1 / 3)
    assert summary["failures"]["no_stairs"] == 1
    assert summary["failures"]["stairs_not_taken"] == 1
    assert summary["failures"]["pathological_loop"] == 1


def test_depth_jump_counts_each_floor_but_requires_stairs_for_descent_rate():
    tracker = EvaluationTracker()
    tracker.start(make_facts(stairs=[(2, 2)], inventory=0, equipment=BASE_GEAR))
    tracker.update(make_facts(stairs=[(2, 2)], inventory=1, equipment=UPGRADED_GEAR))
    tracker.update(make_facts(depth=3, inventory=1, equipment=UPGRADED_GEAR))
    record = tracker.finish("death")

    assert record["floors_completed"] == 2
    assert record["prepared_descents"] == 2
    assert tracker.summary()["stairs_to_descent_rate"] == 1.0

    no_stairs = EvaluationTracker()
    no_stairs.start(make_facts())
    no_stairs.update(make_facts(depth=2))
    no_stairs.finish("death")
    assert no_stairs.summary()["stairs_to_descent_rate"] == 0.0


def test_shared_jsonl_is_reloaded_without_duplicate_counts(tmp_path):
    path = tmp_path / "evaluation.jsonl"
    first = EvaluationTracker(path=str(path), recent_size=2)
    first.start(make_facts())
    first.finish("death")

    second = EvaluationTracker(path=str(path), recent_size=2)
    second.start(make_facts())
    second.finish("death")

    assert first.summary()["episodes"] == 2
    assert first.summary()["episodes"] == 2       # repeated summaries do not double-count
    assert second.summary()["episodes"] == 2
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_recent_decay_and_strategy_rates():
    tracker = EvaluationTracker(boss_floor=2, recent_size=2, decay_threshold=0.5)

    def episode(depth, strategy):
        tracker.start(make_facts())
        tracker.update(make_facts(stairs=[(2, 2)], inventory=1, equipment=UPGRADED_GEAR), strategy=strategy)
        if depth > 1:
            tracker.update(make_facts(depth=depth, inventory=1, equipment=UPGRADED_GEAR), strategy=strategy)
        tracker.finish("victory" if depth >= 2 else "death")

    episode(2, "DESCEND")
    episode(2, "DESCEND")
    episode(1, "EXPLORE")
    episode(1, "EXPLORE")

    summary = tracker.summary()
    assert summary["recent_floor_completion_rate"] == 0.0
    assert summary["decay"]["detected"] is True
    assert summary["decay"]["floor_completion_drop"] == 1.0
    assert summary["strategies"]["DESCEND"]["floor_completion_rate"] == 1.0
    assert summary["strategies"]["EXPLORE"]["floor_completion_rate"] == 0.0
    assert summary["prepared_descent_rate"] == 1.0
    assert summary["prepared_descents"] == 2
    assert summary["unprepared_descents"] == 0


class FakeEnv:
    action_names = ["WAIT"]
    progress_cells = 0

    def reset(self):
        self.current = make_facts(stairs=[(2, 2)])
        return {}, {"status": "PLAYING"}

    def facts(self):
        return self.current

    def step(self, action):
        self.current = make_facts(depth=2)
        return {}, 0.0, True, False, {"outcome": "death", "changed": True}

    def close(self):
        pass


class FakeAgent:
    strategy = "DESCEND"
    tactic = "GOTO_STAIRS"

    def reset(self):
        pass

    def act(self, obs, env):
        return 0

    def instruct(self, instruction):
        pass


def test_supervisor_publishes_evaluation_summary(tmp_path):
    path = tmp_path / "evaluation.jsonl"
    supervisor = Supervisor(lambda: FakeEnv(), FakeAgent(), log=lambda message: None, max_steps=5,
                            victory_pause=0, boss_floor=2, evaluation_path=str(path))
    stats = supervisor.run(episodes=1)

    assert stats["deaths"] == 1
    assert stats["evaluation"]["episodes"] == 1
    assert stats["evaluation"]["floor_completion_rate"] == 1.0
    assert stats["evaluation"]["boss_reached_rate"] == 1.0
    assert stats["evaluation"]["unprepared_death_rate"] == 1.0
    assert stats["evaluation"]["strategies"]["DESCEND"]["floor_completion_rate"] == 1.0
    assert stats["evaluation"]["tactics"]["GOTO_STAIRS"]["boss_reached_rate"] == 1.0
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1


def test_training_probe_records_terminal_episode(tmp_path):
    pytest.importorskip("numpy")
    pytest.importorskip("gymnasium")
    from roguebot.distributed.actor import _Probe

    class LowEnv:
        observation_space = action_space = None
        action_names = ["WAIT"]

        def reset(self, seed=None, options=None):
            self.current = make_facts(stairs=[(2, 2)])
            return {}, {}

        def facts(self):
            return self.current

        def step(self, action):
            self.current = make_facts(depth=2)
            return {}, 0.0, True, False, {"outcome": "death"}

        def close(self):
            pass

    path = tmp_path / "evaluation.jsonl"
    probe = _Probe(LowEnv(), "monsterlily", "base", None, boss_floor=2, evaluation_path=str(path),
                   evaluation_context={"worker": ":99"})
    probe.reset()
    probe.step(0)

    record = probe.evaluation.last_record
    assert record["outcome"] == "death"
    assert record["floor_completed"] is True
    assert record["boss_reached"] is True
    assert record["game"] == "monsterlily"
    assert record["variant"] == "base"
    assert record["worker"] == ":99"
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1
