"""Training entry point.

  python train.py --stage worker            # stage 1: goal-conditioned recurrent worker (default)
  python train.py --stage manager --worker models/worker_final.zip     # stage 2: learned manager
  python train.py --stage flat              # no hierarchy (baseline, same recurrent policy)
  python train.py --stage flat --no-memory  # ...and without the LSTM

Stage 1 uses the heuristic manager (plus P_RANDOM_GOAL random goals) to hand out goals; stage 2
freezes the worker and trains PPO to choose goals. models/*.json records the algorithm so the
loaders know what to open.
"""
import argparse
import faulthandler
from pathlib import Path
import os
import signal
import sys
import threading
import time

import importlib.util

if importlib.util.find_spec("stable_baselines3") is None:
    sys.exit("Missing Python package 'stable_baselines3'. This project runs inside its Docker image: use "
             "./rebuild_bots.sh (menu). To run on the host instead: pip install -r requirements.txt, install "
             "Xvfb/openbox and start displays :99-:101 first.")
if __name__ == "__main__":                       # not in the worker processes, not when imported by tests
    from roguebot.core.torch_env import ensure_torch_works
    ensure_torch_works()                         # picks thread/kernel settings that do not hang, before torch loads

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from gym_wrapper import MonsterLilyGymWrapper
from roguebot.core.checkpoints import restore_pair, save_pair, training_callback
from roguebot.adapters.discovery import DiscoveryManager
from roguebot.adapters.monster_lily_env import MonsterLilyEnv
from roguebot.core.hierarchy import GoalWorkerEnv, ManagerEnv, load_worker
from roguebot.core.policy import LilyExtractor


class Phase:
    """Says what the trainer is doing, and repeats it every 10 minutes, so a long silent step is visible."""

    def __init__(self):
        self.name, self.t0 = "startup", time.time()
        threading.Thread(target=self._beat, daemon=True).start()

    def set(self, name):
        self.name, self.t0 = name, time.time()
        print(f"[Training] {name}", flush=True)

    def _beat(self):
        while True:
            time.sleep(600)
            print(f"[Training] heartbeat: the trainer is still running\n"
                  f"[Training]   phase: {self.name}\n"
                  f"[Training]   in this phase for {int(time.time() - self.t0) // 60} min", flush=True)


class PhaseCallback(BaseCallback):
    """SB3 calls on_training_start after the first env.reset(), i.e. once every game is up."""

    def __init__(self, phase):
        super().__init__()
        self.phase = phase

    def _on_training_start(self):
        faulthandler.cancel_dump_traceback_later()       # startup is over: stop the stall dumps
        self.phase.set("training (first rollout: 256 steps per game before the first update)")

    def _on_rollout_end(self):
        self.phase.set("updating the policy")

    def _on_rollout_start(self):
        if self.phase.name == "updating the policy":
            self.phase.set("collecting a rollout")

    def _on_step(self):
        return True


def make_env(rank, stage, worker_path=None):
    """Creates an isolated environment for each worker."""
    def _init():
        os.environ["DISPLAY"] = f":{99 + rank}"          # one virtual screen per worker
        discovery = DiscoveryManager(output_dir=os.path.join(os.environ.get("LOG_DIR", "/app/logs"), f"discoveries_worker_{rank}"))
        low = MonsterLilyGymWrapper(MonsterLilyEnv(discovery))
        # SubprocVecEnv performs reset() itself; resetting here would launch each game twice.
        if stage == "worker":
            return Monitor(GoalWorkerEnv(low))
        if stage == "manager":
            return Monitor(ManagerEnv(low, load_worker(worker_path)))
        return Monitor(low)
    return _init


def torch_selftest():
    """Times the two kinds of math the model build needs. On one user's CPU the QR step inside SB3's
    orthogonal weight init ran for 17+ minutes, so this prints the numbers and says so if they look wrong."""
    import torch
    t = time.time()
    a = torch.randn(1500, 192)
    torch.linalg.qr(a)
    qr = time.time() - t
    t = time.time()
    b = torch.randn(512, 512)
    for _ in range(10):
        b @ b
    mm = time.time() - t
    print(f"[Training] torch self-test: threads={torch.get_num_threads()} qr(1500x192)={qr:.2f}s "
          f"matmul 10x(512x512)={mm:.2f}s", flush=True)
    if qr > 5 or mm > 5:
        print("[Training] WARNING: this CPU math library is pathologically slow. Try TORCH_THREADS=1 / "
              "check OMP_THREAD_LIMIT and the container CPU limits.", flush=True)


# Orthogonal weight init (SB3's default) needs a QR decomposition per layer; it is optional for PPO and
# it is what hung for 17 minutes on the first real run, so it is off unless you set ORTHO_INIT=1.
ORTHO_INIT = os.environ.get("ORTHO_INIT", "0") == "1"


def build_model(stage, env, memory, tb):
    if stage == "manager":
        return PPO("MlpPolicy", env, verbose=1, learning_rate=3e-4, n_steps=128, batch_size=64,
                   gamma=0.99, ent_coef=0.02, policy_kwargs=dict(ortho_init=ORTHO_INIT),
                   tensorboard_log=tb), "PPO"
    kw = dict(features_extractor_class=LilyExtractor, features_extractor_kwargs=dict(features_dim=192),
              ortho_init=ORTHO_INIT)
    if memory:
        from sb3_contrib import RecurrentPPO
        kw.update(lstm_hidden_size=128, n_lstm_layers=1, enable_critic_lstm=True)
        return RecurrentPPO("MultiInputLstmPolicy", env, verbose=1, learning_rate=3e-4, n_steps=256,
                            batch_size=256, gamma=0.995, gae_lambda=0.95, ent_coef=0.01,
                            policy_kwargs=kw, tensorboard_log=tb), "RecurrentPPO"
    return PPO("MultiInputPolicy", env, verbose=1, learning_rate=3e-4, n_steps=1024, batch_size=64,
               gamma=0.995, ent_coef=0.01, policy_kwargs=kw, tensorboard_log=tb), "PPO"


def train(args):
    n_envs = args.envs
    phase = Phase()
    # Where is the trainer waiting? Python stacks go to the log every STALL_DUMP_S seconds until training
    # starts, and on demand:  docker compose kill -s USR1 trainer
    faulthandler.enable()
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    faulthandler.dump_traceback_later(int(os.environ.get("STALL_DUMP_S", "90")), repeat=True)
    phase.set(f"starting {n_envs} game workers")
    raw = SubprocVecEnv([make_env(i, args.stage, args.worker) for i in range(n_envs)])
    try:
        phase.set("torch self-test")
        if os.environ.get("TORCH_THREADS"):
            import torch
            torch.set_num_threads(int(os.environ["TORCH_THREADS"]))
        torch_selftest()
        phase.set("building the model")
        train_policy(args, raw, phase)
    finally:
        faulthandler.cancel_dump_traceback_later()
        raw.close()


def train_policy(args, raw, phase, tb="./tensorboard/"):
    stage = args.stage
    output = Path("models")
    if args.resume:
        model, env = restore_pair(args.resume, raw, stage, tb)
        output /= "resumed"
        if Path(args.resume).resolve().parent == output.resolve():
            output /= "next"
    else:
        env = VecNormalize(raw, norm_obs=False, norm_reward=True, gamma=0.995)
        model, _ = build_model(stage, env, not args.no_memory, tb)
    initial = model.num_timesteps
    checkpoint = training_callback(output, stage, 30000 // raw.num_envs, stage=stage)
    print(f"[Training] stage={stage} algo={type(model).__name__} envs={raw.num_envs} "
          f"start={initial} output={output}", flush=True)
    phase.set("first reset: launching the games and verifying settings")
    try:
        model.learn(total_timesteps=args.steps, callback=[checkpoint, PhaseCallback(phase)],
                    reset_num_timesteps=not args.resume)
    except KeyboardInterrupt:
        if model.num_timesteps <= initial:
            raise
        print("[Training] Interrupted after progress. Saving model...")
    if model.num_timesteps <= initial:
        raise RuntimeError("No steps collected. Existing checkpoints preserved.")
    save_pair(output / f"{stage}_final.zip", model, env, stage=stage)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["worker", "manager", "flat"], default="worker")
    ap.add_argument("--resume", default=os.getenv("RESUME_FROM") or None,
                    help="trusted policy .zip with its matching VecNormalize file. --steps adds steps")
    ap.add_argument("--worker", help="trained worker .zip (required for --stage manager)")
    ap.add_argument("--envs", type=int, default=3, help="parallel games (needs that many Xvfb displays)")
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--no-memory", action="store_true", help="plain PPO instead of RecurrentPPO")
    ap.add_argument("--no-images", action="store_true", help="do not write debug images into logs/")
    ap.add_argument("--images", action="store_true", help="write debug images (default; overrides LOG_IMAGES=0)")
    a = ap.parse_args()
    if a.stage == "manager" and not a.worker:
        ap.error("--stage manager needs --worker <trained worker .zip>")
    if a.no_images:
        os.environ["LOG_IMAGES"] = "0"       # inherited by the SubprocVecEnv workers
    elif a.images:
        os.environ["LOG_IMAGES"] = "1"
    train(a)
