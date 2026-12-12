"""Loop guard, encounter statistics / retrain rule, three tiers (rules), supervisor cycle on a fake game."""
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from roguebot.core.facts import Facts, bfs_step  # noqa: E402


def test_loop_guard_ladder_and_reset():
    from roguebot.core.loop_guard import LoopGuard
    g = LoopGuard(window=20, max_distinct=3, frozen=500, stagnation=10_000, cooldown=5, log=lambda m: None)
    got = []
    for i in range(400):
        ins = g.step(f"s{i % 2}", i % 2, improved=False)       # ping-pong between two screens
        if ins:
            got.append(ins[0])
        if got and got[-1] == "restart":
            break
    assert got == ["perturb", "replan", "escape", "restart"]
    g.progress()
    assert g.rung == 0


def test_loop_guard_ignores_straight_walk():
    from roguebot.core.loop_guard import LoopGuard
    g = LoopGuard(window=30, max_distinct=3, frozen=20, stagnation=10_000, log=lambda m: None)
    assert not any(g.step(f"pos{i}", 3, improved=False) for i in range(200))


def test_loop_guard_frozen_screen():
    from roguebot.core.loop_guard import LoopGuard
    g = LoopGuard(window=100, max_distinct=1, frozen=10, stagnation=10_000, log=lambda m: None)
    assert any(g.step("same", 0, improved=False) for _ in range(12))


def _f(**kw):
    f = Facts(player=(5, 5), hp=10, max_hp=10, depth=4, level=2)
    for k, v in kw.items():
        setattr(f, k, v)
    return f


def test_encounter_rule_590_of_600(tmp_path):
    from roguebot.core.encounters import EncounterTracker
    t = EncounterTracker(path=str(tmp_path / "e.json"), variant="v", log=lambda m: None)
    assert (t.window, t.deaths) == (600, 590)
    key = t.key("Zombie", 4, 2)
    stages = []
    for round_ in range(4):
        for i in range(600):
            t._record(key, died=(i >= 10))                    # 590 deaths in 600
        stages += [r["mode"] for r in t.pop_requests()]
    assert stages == ["adapt", "scratch", "avoid"]            # then no more: no endless retrain loop
    assert t.lethal("Zombie", 4, 2) and t.danger("Zombie", 4, 2) == 1.0
    t.save()
    assert EncounterTracker(path=str(tmp_path / "e.json"), variant="v").stats[key]["stage"] == 3


def test_encounter_not_triggered_below_threshold():
    from roguebot.core.encounters import EncounterTracker
    t = EncounterTracker(variant="v", log=lambda m: None)
    for i in range(1200):
        t._record("v|Bat|d0|l0", died=(i % 600) >= 11)          # 589 of 600
    assert t.pop_requests() == []


def test_encounter_tracking_and_death_attribution():
    from roguebot.core.encounters import EncounterTracker
    t = EncounterTracker(variant="v", log=lambda m: None)
    t.update(_f(monsters=[(6, 5, "Kobold", True)]))
    t.update(_f(monsters=[(6, 6, "Kobold", True), (20, 20, "Bat", False)]))
    t.on_episode_end("death")
    key = t.key("Kobold", 4, 2)
    assert t.stats[key]["died"] == 1 and t.key("Bat", 4, 2) not in t.stats


def test_bfs_routes_around_walls():
    f = Facts(player=(0, 0), passable={(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2)})
    assert bfs_step(f, [(0, 2)]) == "E"
    assert bfs_step(f, [(9, 9)]) is None


def test_heuristic_tiers_decisions():
    from roguebot.core.tiers import FloorMemory, HeuristicStrategist, HeuristicTactician, Strategy, Tactic
    hs, ht, mem = HeuristicStrategist(), HeuristicTactician(), FloorMemory()
    hurt = _f(hp=2, monsters=[(7, 5, "Ogre", True)], passable={(x, 5) for x in range(10)})
    assert hs.choose(hurt, mem) == Strategy.FLEE
    adj = _f(monsters=[(6, 5, "Rat", True)], passable={(x, 5) for x in range(10)})
    assert hs.choose(adj, mem) == Strategy.FIGHT and ht.choose(Strategy.FIGHT, adj, mem) == Tactic.ATTACK
    lethal = _f(monsters=[(8, 5, "Lich", False)], stairs=[(1, 5)], passable={(x, 5) for x in range(10)})
    mem.update(lethal)
    assert hs.choose(lethal, mem, danger=0.95) == Strategy.DESCEND
    assert hs.choose(lethal, mem, danger=0.0, banned={Strategy.DESCEND}) != Strategy.DESCEND


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the fake game uses a Unix pty")
def test_supervisor_endless_cycle_on_fake_game(tmp_path, monkeypatch):
    """Real pty + emulator + RogueEnv + three tiers (rules) + supervisor: victories pause, deaths restart."""
    monkeypatch.setenv("ROGUEBOT_DATA", str(tmp_path))
    monkeypatch.setenv("ROGUEBOT_VT", "mini")
    from roguebot.core.encounters import EncounterTracker
    from roguebot.core.supervisor import Supervisor
    from roguebot.core.tiers import HierarchicalAgent
    from roguebot.games.env import make_game_env
    from roguebot.games.profiles import load_profile
    prof = load_profile(os.path.join(ROOT, "tests", "fake", "fake.json"))
    script = os.path.join(ROOT, "tests", "fake", "fake_rogue.py")
    seeds = iter(range(100, 200))
    played = []

    class Sounds:
        def play(self, ev):
            played.append(ev)

    enc = EncounterTracker(path=str(tmp_path / "enc.json"), variant="fake", log=lambda m: None)
    sup = Supervisor(lambda: make_game_env(prof, cmd=[sys.executable, script, str(next(seeds))]),
                     HierarchicalAgent(encounters=enc, log=lambda m: None), sounds=Sounds(), encounters=enc,
                     victory_pause=0.2, log=lambda m: None, max_steps=1500)
    stats = sup.run(episodes=3)
    assert stats["episodes"] == 3 and stats["errors"] == 0
    assert stats["victories"] + stats["deaths"] + stats["truncated"] == 3
    assert stats["victories"] >= 2
    assert played.count("victory") == stats["victories"] and "start" in played


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the fake game uses a Unix pty")
def test_supervisor_survives_a_game_that_will_not_start(tmp_path):
    from roguebot.core.supervisor import Supervisor
    from roguebot.core.tiers import HierarchicalAgent
    calls = []

    def broken():
        calls.append(1)
        raise FileNotFoundError("no game here")

    sup = Supervisor(broken, HierarchicalAgent(log=lambda m: None), log=lambda m: None)
    import threading
    threading.Timer(1.0, sup.stop_flag.set).start()          # back-off waits are interruptible
    stats = sup.run(episodes=1)
    assert stats["errors"] >= 1 and stats["episodes"] == 0
