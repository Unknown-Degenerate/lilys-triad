"""Train one tier for one game (variant) on a vectorised env: local subprocesses or remote actors.

    executor    RecurrentPPO  MultiInputLstmPolicy  on ExecutorEnv    (heuristic tiers above it)
    tactician   RecurrentPPO  MultiInputLstmPolicy  on TacticianEnv   (frozen executor below it)
    strategist  PPO           MlpPolicy             on StrategistEnv  (frozen tactician + executor below it)

mode: "new"     start from the best existing model when there is one, else a fresh network
      "adapt"   fine-tune the existing model (retrain rule, 1st trigger), focus = the monster that kills
      "scratch" a fresh network even if a model exists (retrain rule, 2nd trigger); the previous pair is kept under previous/
"""
import os

from .models import find_tier, tier_path
from roguebot.core.checkpoints import restore_pair, save_pair, training_callback


def build_tier_env(spec):
    """spec: dict(game, game_dir, variant, tier, focus, models_root, cmd). Runs inside the worker process.
    Same construction as an actor slot (encounter probe included), statistics kept locally."""
    from stable_baselines3.common.monitor import Monitor
    from roguebot.distributed.actor import build_env
    return Monitor(build_env(spec, coord=None))


def _local_vec(spec, n):
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    from roguebot.platform import IS_WINDOWS

    def make(rank):
        def _init():
            if not IS_WINDOWS and os.environ.get("ROGUEBOT_DOCKER") == "1":
                os.environ["DISPLAY"] = f":{99 + rank}"        # one Xvfb display per game in the container
            return build_tier_env(spec)
        return _init

    if n == 1:
        return DummyVecEnv([make(0)])
    return SubprocVecEnv([make(i) for i in range(n)])


def build_model(tier, env, tb):
    from roguebot.core.extractor import GameExtractor
    if tier == "strategist":
        from stable_baselines3 import PPO
        return PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=128, batch_size=64, gamma=0.99, ent_coef=0.02,
                   policy_kwargs=dict(ortho_init=False, net_arch=[128, 128]), tensorboard_log=tb, verbose=1)
    from sb3_contrib import RecurrentPPO
    kw = dict(features_extractor_class=GameExtractor, features_extractor_kwargs=dict(features_dim=256),
              lstm_hidden_size=256 if tier == "executor" else 128, n_lstm_layers=1, enable_critic_lstm=True,
              ortho_init=False)
    n_steps = 256 if tier == "executor" else 64
    return RecurrentPPO("MultiInputLstmPolicy", env, learning_rate=3e-4 if tier == "executor" else 2e-4,
                        n_steps=n_steps, batch_size=n_steps, gamma=0.995 if tier == "executor" else 0.99,
                        gae_lambda=0.95, ent_coef=0.01, policy_kwargs=kw, tensorboard_log=tb, verbose=1)


def train_tier(spec, steps, n_envs=1, vec_env=None, mode="new", log=print):
    """Train and save. spec as in build_tier_env (+ models_root). Returns the saved path."""
    from stable_baselines3.common.vec_env import VecNormalize
    from roguebot.games.profiles import load_profile
    game, variant, tier = load_profile(spec["game"])["name"], spec.get("variant", "base"), spec["tier"]
    root = spec.get("models_root")
    out = tier_path(game, variant, tier, root)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    start, how = find_tier(game, variant, tier, root)
    if mode == "scratch":
        start, how = None, None
    elif spec.get("resume"):
        start, how = spec["resume"], "explicit"
    env = vec_env if vec_env is not None else _local_vec(spec, n_envs)
    tb = os.path.join(os.path.dirname(out), "tensorboard")
    metadata = dict(tier=tier, game=game, variant=variant, mode=mode, focus=spec.get("focus"))
    try:
        if start:
            model, env = restore_pair(start, env, tier, tb, game=game)
            if mode == "adapt":
                model.ent_coef = max(float(model.ent_coef), 0.03)
        else:
            env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=0.995)
            model = build_model(tier, env, tb)
        initial_steps = model.num_timesteps
        ck = training_callback(os.path.dirname(out), tier + "_ckpt", 20000 // env.num_envs, **metadata)
        log(f"[Trainer] {game}/{variant} {tier}: {steps} steps on {env.num_envs} games, "
            f"mode={mode}, start={how or 'fresh'} at {initial_steps}")
        try:
            model.learn(total_timesteps=int(steps), callback=[ck], reset_num_timesteps=(mode == "scratch" or not start))
        except KeyboardInterrupt:
            if model.num_timesteps <= initial_steps:
                raise
            log("[Trainer] interrupted after gameplay; saving")
        if model.num_timesteps <= initial_steps:
            raise RuntimeError("No training steps collected. Keeping existing checkpoints.")
        save_pair(out, model, env, steps=int(model.num_timesteps - initial_steps), **metadata)
    finally:
        env.close()
    return out


CURRICULUM = [("executor", 1.0), ("tactician", 0.35), ("strategist", 0.15)]


def train_all(spec, total_steps, n_envs=1, rounds=1, log=print, vec_factory=None):
    """Bottom-up: executor, tactician, strategist; `rounds` times (later rounds fine-tune)."""
    for r in range(rounds):
        for tier, share in CURRICULUM:
            s = dict(spec, tier=tier)
            ve = vec_factory(s) if vec_factory else None
            train_tier(s, int(total_steps * share), n_envs, vec_env=ve, mode="new", log=log)
