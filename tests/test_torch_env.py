import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from roguebot.core import torch_env as T  # noqa: E402


def test_probe_reports_a_hang_as_timeout():
    res, err = T.probe({}, timeout=1, code="import time; time.sleep(30)")
    assert res is None and "no answer" in err


def test_probe_reports_a_crash():
    res, err = T.probe({}, timeout=10, code="raise SystemExit('illegal instruction')")
    assert res is None and err


def test_first_working_configuration_is_applied_and_remembered(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "CACHE", str(tmp_path / "torch_env.json"))
    monkeypatch.delenv("TORCH_ENV_PROBE", raising=False)
    monkeypatch.setenv("OMP_THREAD_LIMIT", "1")
    answers = {"as configured": (None, "no answer after 1s")}
    ok = ["1", "0.01", "0.01", "0.01"]
    monkeypatch.setattr(T, "probe", lambda ov, timeout=60, code=None: answers.get(
        next(n for n, o in T.CONFIGS if o == ov), (ok, None)))
    T.ensure_torch_works(timeout=1)
    assert "OMP_THREAD_LIMIT" not in os.environ and os.environ["OMP_NUM_THREADS"] == "1"
    assert T._cached() == "single-threaded math"
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.delenv(k, raising=False)


def test_exits_with_a_message_when_nothing_works(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "CACHE", str(tmp_path / "x.json"))
    monkeypatch.setattr(T, "probe", lambda *a, **k: (None, "no answer"))
    try:
        T.ensure_torch_works(timeout=1)
    except SystemExit as e:
        assert "probe" in str(e)
    else:
        raise AssertionError("should have exited")
