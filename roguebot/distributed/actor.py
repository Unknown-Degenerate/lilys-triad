"""Actor container: SLOTS env servers (one game each, on its own Xvfb display) + coordinator heartbeats.

Protocol (multiprocessing.connection, authkey = ROGUEBOT_AUTHKEY), one learner connection per slot at a time:
    ("make", spec) -> ("ok", (observation_space, action_space))
    ("reset", None) -> ("ok", obs)
    ("step", action) -> ("ok", (obs, reward, done, info))   auto-reset on done (SB3 VecEnv semantics)
    ("close", None)
A crash inside the game never reaches the learner as an exception: the env is rebuilt and the step is reported
as the end of an episode (info["remote_error"]).
"""
import os
import socket
import threading
import time
import traceback
from multiprocessing import Process
from multiprocessing.connection import Listener

IDLE_S = float(os.environ.get("ACTOR_IDLE_S", "900"))     # a learner silent this long is gone


def _authkey():
    return os.environ.get("ROGUEBOT_AUTHKEY", "roguebot-dev-key").encode()


from roguebot.compat import gym


class _Probe(gym.Env):
    """Wraps the low-level game env: per-step encounter tracking, records sent to the coordinator in batches.
    A gym.Env itself (gymnasium's Wrapper only wraps Env instances), forwarding facts() / action_names."""
    metadata = {"render_modes": []}

    def __init__(self, low, game, variant, coord, local_dir=None):
        from roguebot.core.encounters import EncounterTracker
        self.low, self.game, self.coord, self.buf = low, game, coord, []
        self.local_dir = local_dir
        # distributed: the coordinator owns the statistics (sink); local: this process keeps them in a file
        path = None if coord else (os.path.join(local_dir, "encounters.json") if local_dir else None)
        self.enc = EncounterTracker(path=path, variant=variant, sink=self._sink if coord else None,
                                    log=lambda m: print(m, flush=True))
        self.observation_space, self.action_space = low.observation_space, low.action_space
        self.action_names = low.action_names

    def _sink(self, rec):
        self.buf.append(dict(rec, game=self.game))
        if len(self.buf) >= 20:
            self.flush()

    def flush(self):
        if self.buf and self.coord:
            try:
                self.coord.post("/encounter", {"records": self.buf})
            except Exception:
                pass
        self.buf = []

    def facts(self):
        return self.low.facts()

    @property
    def progress_cells(self):
        return getattr(self.low, "progress_cells", None)

    def reset(self, seed=None, options=None):
        return self.low.reset(seed=seed, options=options)

    def step(self, a):
        obs, r, term, trunc, info = self.low.step(a)
        self.enc.update(self.low.facts())
        if term or trunc:
            self.enc.on_episode_end(info.get("outcome") or ("death" if term else "time_limit"))
            self.flush()
            reqs = self.enc.pop_requests()             # with a coordinator, its global copy of the rule decides
            if not self.coord and self.local_dir:
                from roguebot.training.requests import append_requests
                append_requests(self.local_dir, self.game, reqs)
        return obs, r, term, trunc, info

    def close(self):
        self.flush()
        self.low.close()


def build_env(spec, coord):
    """Like training.trainer.build_tier_env, with the encounter probe between the game and the tier."""
    from roguebot.core.tiers import ExecutorEnv, StrategistEnv, TacticianEnv, load_slot
    from roguebot.games.env import make_game_env
    from roguebot.games.profiles import load_profile
    from roguebot.platform import user_data_dir
    from roguebot.training.models import find_tier
    prof = load_profile(spec["game"])
    game = prof["name"]                          # spec["game"] may be a path to a profile file
    variant = spec.get("variant", "base")
    data_dir = os.path.join(user_data_dir(), game, variant)
    os.makedirs(data_dir, exist_ok=True)
    low = make_game_env(prof, spec.get("game_dir") or os.environ.get("GAME_DIR") or None, data_dir=data_dir,
                        cmd=spec.get("cmd"))
    low = _Probe(low, game, variant, coord, local_dir=data_dir)
    root = spec.get("models_root")
    if spec["tier"] == "executor":
        return ExecutorEnv(low, focus=spec.get("focus"))
    exe = load_slot(find_tier(game, variant, "executor", root)[0], True)
    if spec["tier"] == "tactician":
        return TacticianEnv(low, exe)
    tac = load_slot(find_tier(game, variant, "tactician", root)[0], True)
    return StrategistEnv(low, exe, tac)


def serve_slot(slot, port, coord_url):
    os.environ["DISPLAY"] = f":{99 + slot}"
    from .coordinator import Client
    coord = Client(coord_url) if coord_url else None
    listener = Listener(("0.0.0.0", port), authkey=_authkey())
    print(f"[Actor] slot {slot} on port {port}, DISPLAY {os.environ['DISPLAY']}", flush=True)
    while True:
        conn = listener.accept()
        env, spec = None, None
        try:
            while conn.poll(IDLE_S):
                cmd, arg = conn.recv()
                if cmd == "close":
                    break
                try:
                    if cmd == "make":
                        if env is not None:
                            env.close()
                        spec = arg
                        env = build_env(spec, coord)
                        conn.send(("ok", (env.observation_space, env.action_space)))
                    elif cmd == "reset":
                        obs, _ = env.reset()
                        conn.send(("ok", obs))
                    elif cmd == "step":
                        obs, r, term, trunc, info = env.step(arg)
                        done = term or trunc
                        if done:
                            info = dict(info, terminal_observation=obs)
                            info["TimeLimit.truncated"] = bool(trunc and not term)
                            obs, _ = env.reset()
                        conn.send(("ok", (obs, float(r), bool(done), info)))
                except (EOFError, ConnectionError):
                    raise
                except Exception as exc:                          # game crashed: rebuild, report an episode end
                    print(f"[Actor] slot {slot}: {exc}\n{traceback.format_exc(limit=3)}", flush=True)
                    try:
                        if env is not None:
                            env.close()
                    except Exception:
                        pass
                    try:
                        env = build_env(spec, coord)
                        obs, _ = env.reset()
                        if cmd == "step":
                            conn.send(("ok", (obs, 0.0, True, {"remote_error": str(exc), "terminal_observation": obs})))
                        elif cmd == "reset":
                            conn.send(("ok", obs))
                        else:
                            conn.send(("ok", (env.observation_space, env.action_space)))
                    except Exception as exc2:
                        conn.send(("error", f"{exc}; rebuild failed: {exc2}"))
                        env = None
                        break
        except (EOFError, ConnectionError, OSError):
            pass
        finally:
            try:
                if env is not None:
                    env.close()
            except Exception:
                pass
            conn.close()


def run(slots=None, base_port=None, coord_url=None):
    slots = int(slots or os.environ.get("ACTOR_SLOTS", "3"))
    base_port = int(base_port or os.environ.get("ACTOR_PORT", "7000"))
    coord_url = coord_url or os.environ.get("COORDINATOR_URL", "http://coordinator:8765")
    host = os.environ.get("ACTOR_HOST") or socket.gethostbyname(socket.gethostname())
    actor = os.environ.get("ACTOR_ID") or socket.gethostname()
    procs = {}

    def spawn(i):
        p = Process(target=serve_slot, args=(i, base_port + i, coord_url), daemon=True)
        p.start()
        procs[i] = p

    for i in range(slots):
        spawn(i)
    from .coordinator import Client
    c = Client(coord_url)
    while True:
        for i, p in list(procs.items()):           # a dead slot server is restarted (bounded by the loop period)
            if not p.is_alive():
                print(f"[Actor] slot {i} died; restarting", flush=True)
                spawn(i)
        try:
            c.post("/heartbeat", {"actor": actor, "host": host,
                                  "slots": [{"slot": i, "port": base_port + i} for i in procs]})
        except Exception as exc:
            print(f"[Actor] coordinator unreachable: {exc}", flush=True)
        time.sleep(15)
