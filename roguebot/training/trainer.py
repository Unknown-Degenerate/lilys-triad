"""Train one tier for one game (variant) on a vectorised env: local subprocesses or remote actors.

    executor    RecurrentPPO  MultiInputLstmPolicy  on ExecutorEnv    (heuristic tiers above it)
    tactician   RecurrentPPO  MultiInputLstmPolicy  on TacticianEnv   (frozen executor below it)
    strategist  PPO           MlpPolicy             on StrategistEnv  (frozen tactician + executor below it)

mode: "new"     start from the best existing model when there is one, else a fresh network
      "adapt"   fine-tune the existing model (retrain rule, 1st trigger), focus = the monster that kills
      "scratch" a fresh network even if a model exists (retrain rule, 2nd trigger); the old file is kept as .bak
"""
import os
import shutil
import signal
import threading
import time

from .models import RECURRENT, find_tier, tier_path, write_meta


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


def load_or_build(tier, env, path, mode, tb, log=print):
    if mode != "scratch" and path and os.path.exists(path):
        try:
            if RECURRENT[tier]:
                from sb3_contrib import RecurrentPPO as Algo
            else:
                from stable_baselines3 import PPO as Algo
            model = Algo.load(path, env=env, device="cpu", tensorboard_log=tb)
            log(f"[Trainer] {tier}: continuing from {path} ({mode})")
            if mode == "adapt":
                model.ent_coef = max(float(model.ent_coef), 0.03)     # explore more while adapting
            return model
        except Exception as exc:                                     # spaces changed (new game version / mod)
            log(f"[Trainer] {tier}: cannot reuse {path} ({exc}); new network")
    return build_model(tier, env, tb)


def train_tier(spec, steps, n_envs=1, vec_env=None, mode="new", log=print):
    """Train and save. spec as in build_tier_env (+ models_root). Returns the saved path."""
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.vec_env import VecNormalize
    from roguebot.games.profiles import load_profile
    game, variant, tier = load_profile(spec["game"])["name"], spec.get("variant", "base"), spec["tier"]
    root = spec.get("models_root")
    out = tier_path(game, variant, tier, root)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    start, how = find_tier(game, variant, tier, root)
    if mode == "scratch" and os.path.exists(out):
        shutil.copyfile(out, out + f".{int(time.time())}.bak")
    env = vec_env or _local_vec(spec, n_envs)
    env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=0.995)
    tb = os.path.join(os.path.dirname(out), "tensorboard")
    model = load_or_build(tier, env, start, mode, tb, log)
    ck = CheckpointCallback(save_freq=max(1, 20000 // max(1, env.num_envs)), save_path=os.path.dirname(out),
                            name_prefix=f"{tier}_ckpt")
    stop_requested = threading.Event()
    callbacks = [ck]
    try:
        from stable_baselines3.common.callbacks import BaseCallback
    except ImportError:                       # lightweight unit-test doubles may omit it
        BaseCallback = None
    if BaseCallback is not None:
        class _StopCallback(BaseCallback):
            def _on_step(self):
                return not stop_requested.is_set()
        callbacks.append(_StopCallback())

    previous_handlers = {}

    def request_stop(signum, frame):
        stop_requested.set()
        log(f"[Trainer] stop requested (signal {signum}); saving after the current step")

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            previous_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, request_stop)
        except (ValueError, OSError):         # train_tier can also be called from a worker thread
            pass

    log(f"[Trainer] {game}/{variant} {tier}: {steps} steps on {env.num_envs} games, mode={mode}, start={how or 'fresh'}")
    initial_steps = model.num_timesteps
    try:
        try:
            model.learn(total_timesteps=int(steps), callback=callbacks, reset_num_timesteps=(mode == "scratch" or not start))
        except KeyboardInterrupt:
            if model.num_timesteps <= initial_steps:
                raise
            log("[Trainer] interrupted after gameplay; saving")
        if model.num_timesteps <= initial_steps:
            raise RuntimeError("No training steps collected. Keeping existing checkpoints.")
        tmp = out + ".saving.zip"
        model.save(tmp)
        os.replace(tmp, out)
        env.save(os.path.splitext(out)[0] + "_vecnormalize.pkl")
        write_meta(out, algo="RecurrentPPO" if RECURRENT[tier] else "PPO", tier=tier, game=game, variant=variant,
                   mode=mode, focus=spec.get("focus"), steps=int(model.num_timesteps - initial_steps))
    finally:
        for sig, handler in previous_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass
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
