"""SB3 VecEnv whose environments run in actor containers. Steps are sent to every slot, then gathered."""
import time
from multiprocessing.connection import Client as ConnClient

import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

STEP_TIMEOUT = 300.0


def _stack(obs_list, space):
    if isinstance(obs_list[0], dict):
        return {k: np.stack([o[k] for o in obs_list]) for k in obs_list[0]}
    return np.stack(obs_list)


class RemoteVecEnv(VecEnv):
    def __init__(self, endpoints, spec, authkey, replace=None, log=print):
        """endpoints: [{"id", "host", "port"}]; replace(): -> a new endpoint dict or None."""
        self.spec, self.authkey, self.replace, self.log = spec, authkey, replace, log
        self.eps, self.conns = [], []
        spaces = None
        for ep in endpoints:
            conn, sp = self._open(ep)
            self.eps.append(ep)
            self.conns.append(conn)
            spaces = spaces or sp
        if not self.conns:
            raise RuntimeError("no actor slots")
        super().__init__(len(self.conns), spaces[0], spaces[1])
        self.last_obs = [None] * self.num_envs
        self._actions = None

    def _open(self, ep):
        conn = ConnClient((ep["host"], int(ep["port"])), authkey=self.authkey)
        conn.send(("make", self.spec))
        if not conn.poll(STEP_TIMEOUT):
            raise TimeoutError(f"slot {ep['id']}: make timed out")
        st, sp = conn.recv()
        if st != "ok":
            raise RuntimeError(f"slot {ep['id']}: {sp}")
        return conn, sp

    def _call(self, i, msg):
        self.conns[i].send(msg)

    def _get(self, i):
        c = self.conns[i]
        if not c.poll(STEP_TIMEOUT):
            raise TimeoutError(f"slot {self.eps[i]['id']} did not answer in {STEP_TIMEOUT:.0f}s")
        st, val = c.recv()
        if st != "ok":
            raise RuntimeError(val)
        return val

    def _swap(self, i, why):
        """Replace a dead slot. Bounded: 30 tries, 10 s apart."""
        self.log(f"[RemoteVecEnv] slot {self.eps[i]['id']} failed ({why}); replacing")
        try:
            self.conns[i].close()
        except Exception:
            pass
        for _ in range(30):
            ep = self.replace() if self.replace else None
            if ep:
                try:
                    conn, _ = self._open(ep)
                    conn.send(("reset", None))
                    if conn.poll(STEP_TIMEOUT):
                        st, obs = conn.recv()
                        if st == "ok":
                            self.eps[i], self.conns[i] = ep, conn
                            return obs
                except Exception as exc:
                    self.log(f"[RemoteVecEnv] replacement {ep['id']} failed: {exc}")
            time.sleep(10)
        raise RuntimeError("no replacement slot available")

    # VecEnv API -----------------------------------------------------------------------
    def reset(self):
        for i in range(self.num_envs):
            self._call(i, ("reset", None))
        obs = []
        for i in range(self.num_envs):
            try:
                obs.append(self._get(i))
            except Exception as exc:
                obs.append(self._swap(i, exc))
        self.last_obs = obs
        return _stack(obs, self.observation_space)

    def step_async(self, actions):
        self._actions = actions
        for i, a in enumerate(actions):
            try:
                self._call(i, ("step", int(a)))
            except Exception:
                pass                                      # reported by step_wait

    def step_wait(self):
        obs, rews, dones, infos = [], [], [], []
        for i in range(self.num_envs):
            try:
                o, r, d, info = self._get(i)
            except Exception as exc:
                o = self._swap(i, exc)
                r, d, info = 0.0, True, {"remote_error": str(exc), "terminal_observation": self.last_obs[i],
                                         "TimeLimit.truncated": True}
            obs.append(o)
            rews.append(r)
            dones.append(d)
            infos.append(info)
        self.last_obs = obs
        return _stack(obs, self.observation_space), np.array(rews, np.float32), np.array(dones), infos

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
                c.close()
            except Exception:
                pass

    def get_attr(self, name, indices=None):
        return [None] * len(self._idx(indices))

    def set_attr(self, name, value, indices=None):
        pass

    def env_method(self, name, *args, indices=None, **kw):
        return [None] * len(self._idx(indices))

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._idx(indices))

    def seed(self, seed=None):
        return [None] * self.num_envs

    def _idx(self, indices):
        if indices is None:
            return list(range(self.num_envs))
        return [indices] if isinstance(indices, int) else list(indices)
