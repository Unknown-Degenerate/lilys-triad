"""Coordinator (HTTP) + one actor slot (env server) + the wire protocol + the global retrain rule."""
import os
import socket
import sys
import threading
import time
from multiprocessing import Process
from multiprocessing.connection import Client

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)


def _port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def test_task_queue_order_and_bounded_retries(tmp_path):
    from roguebot.distributed.coordinator import State
    st = State(str(tmp_path / "c.json"), ["g"], 1000, 1, log=lambda m: None)
    assert [t["tier"] for t in st.tasks] == ["executor", "tactician", "strategist"]
    for tier in ("executor", "tactician", "strategist"):
        st.add_task(dict(game="g", variant="base", tier=tier, steps=10, mode="adapt", focus="Zombie"))
    assert [(t["tier"], t["mode"]) for t in st.tasks[:4]] == [("executor", "adapt"), ("tactician", "adapt"),
                                                              ("strategist", "adapt"), ("executor", "new")]
    assert st.add_task(dict(game="g", variant="base", tier="executor", steps=10, mode="adapt", focus="Zombie")) is None
    t = st.next_task("L")
    for _ in range(3):
        st.finish(t["id"], ok=False)
        if any(x["id"] == t["id"] for x in st.tasks):
            st.tasks.remove(next(x for x in st.tasks if x["id"] == t["id"]))
            st.running[t["id"]] = t
    assert any("gave up" in d.get("note", "") for d in st.done)


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the fake game uses a Unix pty")
def test_actor_slot_protocol_and_global_retrain(tmp_path, monkeypatch):
    monkeypatch.setenv("ROGUEBOT_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("ROGUEBOT_VT", "mini")
    monkeypatch.setenv("RETRAIN_WINDOW", "2")
    monkeypatch.setenv("RETRAIN_DEATHS", "2")
    monkeypatch.setenv("FAKE_AGGRO", "1")
    from roguebot.distributed import coordinator as co
    from roguebot.distributed.actor import serve_slot
    cport, sport = _port(), _port()
    threading.Thread(target=co.serve, kwargs=dict(host="127.0.0.1", port=cport, state_path=str(tmp_path / "c.json"),
                                                  games=["fake"], steps=100, rounds=1, log=lambda m: None),
                     daemon=True).start()
    time.sleep(0.5)
    c = co.Client(f"http://127.0.0.1:{cport}")
    p = Process(target=serve_slot, args=(0, sport, f"http://127.0.0.1:{cport}"), daemon=True)
    p.start()
    try:
        time.sleep(1.0)
        c.post("/heartbeat", {"actor": "a", "host": "127.0.0.1", "slots": [{"slot": 0, "port": sport}]})
        assert c.post("/lease", {"learner": "L", "n": 3})["slots"][0]["port"] == sport
        spec = dict(game=os.path.join(ROOT, "tests", "fake", "fake.json"), tier="executor",
                    cmd=[sys.executable, os.path.join(ROOT, "tests", "fake", "fake_rogue.py"), "9"])
        conn = Client(("127.0.0.1", sport), authkey=b"roguebot-dev-key")
        conn.send(("make", spec))
        st, (obs_space, act_space) = conn.recv()
        assert st == "ok" and act_space.n == 20
        conn.send(("reset", None))
        st, obs = conn.recv()
        assert obs["vec"].shape == obs_space["vec"].shape
        deaths = 0
        for _ in range(2000):                                   # stand still next to kobolds: they kill us
            conn.send(("step", 8))
            st, (o, r, d, info) = conn.recv()
            deaths += d and info.get("outcome") == "death"
            if deaths >= 2:
                break
        conn.send(("close", None))
        time.sleep(1.0)
        queued = c.get("/status")["queued"]
        assert [(q["tier"], q["mode"]) for q in queued[:3]] == [("executor", "adapt"), ("tactician", "adapt"),
                                                                ("strategist", "adapt")]
    finally:
        p.terminate()
