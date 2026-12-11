"""Play a trained agent on screen. Writes nothing into the trainer's logs/ folder.

  python watch.py models/worker_final.zip                    # worker + heuristic manager
  python watch.py models/worker_final.zip --manager models/manager_final.zip   # learned manager
  python watch.py models/flat_final.zip --flat               # a --stage flat model
  add --deterministic for argmax actions (can loop on one screen; default is sampled)

Game path: export GAME_PATH=/path/to/monsterlily. Temp logs are deleted on exit; set LOG_DIR to keep them.
"""
import argparse
import atexit
import os
import shutil
import tempfile
import time

if "LOG_DIR" not in os.environ:
    _tmp = tempfile.mkdtemp(prefix="roguebot_watch_")
    os.environ["LOG_DIR"] = _tmp
    atexit.register(shutil.rmtree, _tmp, ignore_errors=True)
os.environ.setdefault("LOG_IMAGES", "0")

import importlib.util  # noqa: E402

if importlib.util.find_spec("stable_baselines3") is None:
    raise SystemExit("Missing Python package 'stable_baselines3'. Run via ./rebuild_bots.sh watch (Docker), "
                     "or pip install -r requirements.txt on the host.")
if __name__ == "__main__":
    from roguebot.core.torch_env import ensure_torch_works  # noqa: E402
    ensure_torch_works()

import numpy as np  # noqa: E402

from gym_wrapper import MonsterLilyGymWrapper  # noqa: E402
from roguebot.adapters.discovery import DiscoveryManager  # noqa: E402
from roguebot.adapters.monster_lily_env import MonsterLilyEnv  # noqa: E402
from roguebot.core.hierarchy import HeuristicManager, ManagerEnv, load_worker, read_facts  # noqa: E402


def watch_flat(model, low, deterministic):
    obs, _ = low.reset()
    state, first, total = None, True, 0.0
    while True:
        action, state = model.predict(obs, state=state, episode_start=np.array([first]), deterministic=deterministic)
        first = False
        obs, r, term, trunc, _ = low.step(int(action))
        total += r
        if term or trunc:
            print(f"--- Episode finished. Total reward: {total:.1f}")
            time.sleep(3)
            obs, _ = low.reset()
            state, first, total = None, True, 0.0


def watch_hier(worker, low, manager_path, deterministic):
    menv = ManagerEnv(low, worker)
    heuristic = HeuristicManager()
    learned = None
    if manager_path:
        from stable_baselines3 import PPO
        learned = PPO.load(manager_path, device="cpu")
    obs, _ = menv.reset()
    total = 0.0
    while True:
        if learned is not None:
            goal, _ = learned.predict(obs, deterministic=deterministic)
        else:
            goal = heuristic.choose(read_facts(low))
        obs, r, term, trunc, info = menv.step(int(goal))
        total += r
        print(f"goal={info['goal']} reached={info['goal_reached']} steps={info['low_steps']} reward={r:.1f}", flush=True)
        if term or trunc:
            print(f"--- Episode finished. Total reward: {total:.1f}")
            time.sleep(3)
            heuristic.reset()
            obs, _ = menv.reset()
            total = 0.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="trained worker (or flat) .zip")
    ap.add_argument("--manager", help="trained manager .zip (default: heuristic manager)")
    ap.add_argument("--flat", action="store_true", help="the model is a --stage flat model")
    ap.add_argument("--deterministic", action="store_true")
    a = ap.parse_args()
    discovery = DiscoveryManager(output_dir=os.path.join(os.environ["LOG_DIR"], "discoveries"))
    low = MonsterLilyGymWrapper(MonsterLilyEnv(discovery))
    model = load_worker(a.model)
    print("[Inference] Starting game. Watch the bot play!")
    if a.flat:
        watch_flat(model, low, a.deterministic)
    else:
        watch_hier(model, low, a.manager, a.deterministic)
