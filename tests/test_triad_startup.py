import sys
from pathlib import Path
import pytest
from roguebot.games.base import DEAD, MENU, PLAYING, Frame, GameAdapter, GameStartupError
from roguebot.games.env import RogueEnv, make_game_env
from roguebot.games.profiles import load_profile, resolve_executable


@pytest.mark.parametrize("name", ["adom", "brogue"])
def test_linux_launch_profiles(name, tmp_path):
    p = load_profile(name)
    (tmp_path / name).touch()
    cmd, cwd = resolve_executable(p, str(tmp_path))
    assert p["kind"] == "graphical" and cmd[0] == str(tmp_path / name)
    assert cwd == str(tmp_path)
    if name == "brogue":
        assert "--term" not in cmd and "-n" in cmd


@pytest.mark.parametrize("status", [DEAD, MENU, PLAYING])
def test_invalid_reset_never_becomes_an_episode(status, monkeypatch):
    class Adapter(GameAdapter):
        stopped = False
        def start(self):
            pass
        def observe(self):
            return Frame(status=status)
        def press(self, key):
            return True
        def stop(self):
            self.stopped = True
    monkeypatch.setenv("MAX_NONPLAY", "1")
    adapter = Adapter(load_profile("rogue"))
    env = RogueEnv(adapter)
    with pytest.raises(GameStartupError):
        env.reset()
    assert adapter.stopped and env.steps == 0


def test_terminal_error_is_visible():
    env = make_game_env(load_profile("rogue"), cmd=[sys.executable, "-c", "print('bad option');exit(3)"])
    with pytest.raises(GameStartupError, match="bad option"):
        env.reset()


def test_graphical_exit_reports_stderr(monkeypatch):
    monkeypatch.setenv("GFX_BOOT_WAIT", "0.5")
    env = make_game_env(load_profile("brogue"), cmd=[
        sys.executable, "-c", "import sys;print('config error',file=sys.stderr);sys.exit(7)"])
    with pytest.raises(GameStartupError, match=r"exited \(7\).*config error"):
        env.reset()
    assert env.game.proc is None and env.game.output is None


@pytest.mark.skipif(sys.platform != "linux", reason="Linux interpreter error")
def test_missing_interpreter_hint(tmp_path):
    exe = tmp_path / "adom"
    exe.write_text("#!/absent/triad-interpreter\n")
    exe.chmod(0o755)
    env = make_game_env(load_profile("adom"), str(tmp_path))
    with pytest.raises(GameStartupError, match="ELF loader"):
        env.reset()


def test_failed_training_preserves_checkpoint(tmp_path, monkeypatch):
    from types import ModuleType
    from roguebot.training import trainer
    from unittest.mock import Mock
    out = tmp_path / "adom/base/executor.zip"
    out.parent.mkdir(parents=True)
    out.write_bytes(b"previous model")
    model, env = Mock(num_timesteps=10), Mock(num_envs=1)
    model.learn.side_effect = GameStartupError("test failure")
    for name in ("stable_baselines3", "stable_baselines3.common",
                 "stable_baselines3.common.callbacks", "stable_baselines3.common.vec_env"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["stable_baselines3.common.callbacks"].CheckpointCallback = Mock()
    sys.modules["stable_baselines3.common.vec_env"].VecNormalize = Mock(return_value=env)
    monkeypatch.setattr(trainer, "load_or_build", Mock(return_value=model))
    spec = dict(game="adom", tier="executor", models_root=str(tmp_path))
    with pytest.raises(GameStartupError):
        trainer.train_tier(spec, 50, vec_env=Mock(num_envs=1))
    model.save.assert_not_called()
    env.close.assert_called_once()
    assert out.read_bytes() == b"previous model"


def test_exit_after_observation_still_reports_cause(monkeypatch):
    from roguebot.games.graphical import GraphicalGame
    from unittest.mock import Mock
    import tempfile
    game = GraphicalGame(load_profile("adom"))
    def start():
        game.proc = Mock(returncode=42)
        game.proc.poll.return_value = 42
        game.output = tempfile.TemporaryFile()
        game.output.write(b"sample startup failure")
        game.output.flush()
    monkeypatch.setattr(game, "start", start)
    monkeypatch.setattr(game, "observe", lambda: Frame(status=PLAYING, player=(84, 15)))
    with pytest.raises(GameStartupError, match=r"exited \(42\).*sample startup failure"):
        RogueEnv(game).reset()
