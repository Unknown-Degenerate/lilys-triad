"""A short PPO update, save, restore and second update with real policies and test observations."""

import pytest
import numpy as np
from test_hierarchy import FakeGame, MonsterLilyGymWrapper

pytest.importorskip("stable_baselines3")
pytest.importorskip("sb3_contrib")
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from roguebot.core.checkpoints import restore_pair, save_pair, training_callback


def low():
    game = FakeGame(truncate_at=4)
    game.num_actions = 20
    game._stop_game = lambda: None
    return MonsterLilyGymWrapper(game)


def policy(stage):
    from roguebot.training.trainer import build_model
    from roguebot.games.env import MonsterLilyLow
    from roguebot.core.tiers import ExecutorEnv, TacticianEnv, StrategistEnv, PolicySlot

    def make():
        game = MonsterLilyLow(low())
        if stage == "executor":
            return ExecutorEnv(game)
        if stage == "tactician":
            return TacticianEnv(game, PolicySlot())
        return StrategistEnv(game, PolicySlot(), PolicySlot())

    raw = DummyVecEnv([make])
    env = VecNormalize(raw, norm_obs=False, norm_reward=True, gamma=0.995)
    return build_model(stage, env, None), env, raw


@pytest.mark.parametrize("stage", ["executor", "tactician", "strategist"])
def test_resume_optimizer_stats_and_continuation(stage, tmp_path, monkeypatch):
    import torch

    monkeypatch.setenv("ML_DRY_NURSE", "off")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model, env, raw = policy(stage)
        model.n_epochs = 1
        model.learn(
            1, callback=training_callback(tmp_path, stage, model.n_steps, stage=stage)
        )
        path = tmp_path / f"{stage}_final.zip"
        save_pair(path, model, env, stage=stage)
        periodic, _ = restore_pair(
            tmp_path / f"{stage}_{model.num_timesteps}_steps.zip", raw, stage
        )
        assert periodic.num_timesteps == model.num_timesteps
        resumed, restored = restore_pair(path, raw, stage)
        assert resumed.num_timesteps == model.num_timesteps > 0
        assert resumed._n_updates == model._n_updates > 0
        for before, after in zip(
            model.policy.parameters(), resumed.policy.parameters()
        ):
            assert torch.equal(before, after)
        first = next(iter(resumed.policy.optimizer.state.values()))
        assert first["step"].item() > 0 and torch.isfinite(first["exp_avg"]).all()
        for key in ("mean", "var", "count"):
            np.testing.assert_equal(
                getattr(env.ret_rms, key), getattr(restored.ret_rms, key)
            )
        resumed.learn(1, reset_num_timesteps=False)
        assert resumed.num_timesteps > model.num_timesteps
        assert resumed._n_updates > model._n_updates
        assert restored.ret_rms.count > env.ret_rms.count
        with pytest.raises(ValueError, match="Expected"):
            restore_pair(path, raw, "other")
        save_pair(path, resumed, restored, stage=stage)
        previous, _ = restore_pair(tmp_path / "previous" / path.name, raw, stage)
        assert previous.num_timesteps == model.num_timesteps
        stats = path.with_name(path.stem + "_vecnormalize.pkl")
        stats.write_bytes(b"wrong pair")
        with pytest.raises(ValueError, match="checksum"):
            restore_pair(path, raw, stage)
        stats.unlink()
        with pytest.raises(FileNotFoundError):
            restore_pair(path, raw, stage)
        raw.close()
    finally:
        torch.set_num_threads(threads)


def test_legacy_pair_uses_sb3_sidecar_and_rejects_different_action_space(tmp_path):
    from gymnasium import spaces
    from stable_baselines3 import PPO
    import gymnasium as gym

    raw = DummyVecEnv([lambda: gym.make("CartPole-v1")])
    env = VecNormalize(raw, norm_obs=False, norm_reward=True)
    model = PPO(
        "MlpPolicy", env, n_steps=8, batch_size=8, policy_kwargs={"ortho_init": False}
    )
    path = tmp_path / "manager_0_steps.zip"
    model.save(path)
    env.save(str(tmp_path / "manager_vecnormalize_0_steps.pkl"))
    loaded, _ = restore_pair(path, raw, "manager")
    assert loaded.num_timesteps == 0
    raw.action_space = spaces.Discrete(9)
    with pytest.raises(ValueError, match="spaces"):
        restore_pair(path, raw, "manager")
    raw.close()
