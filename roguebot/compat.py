"""gymnasium when installed; otherwise a minimal stand-in so that playing with the rule-based agent, the
supervisor and the tests work on a machine without the training stack (torch / SB3 / gymnasium)."""
try:
    import gymnasium as gym
    from gymnasium import spaces
    HAVE_GYM = True
except ImportError:                                   # pragma: no cover - exercised only without gymnasium
    import types

    import numpy as np

    HAVE_GYM = False

    class _Space:
        def sample(self):
            raise NotImplementedError

    class Discrete(_Space):
        def __init__(self, n):
            self.n = int(n)
            self.shape = ()

        def sample(self):
            return int(np.random.randint(self.n))

        def contains(self, x):
            return 0 <= int(x) < self.n

    class Box(_Space):
        def __init__(self, low, high, shape=None, dtype=np.float32):
            self.low, self.high, self.shape, self.dtype = low, high, tuple(shape or ()), dtype

        def sample(self):
            return np.random.uniform(self.low, self.high, self.shape).astype(self.dtype)

        def contains(self, x):
            x = np.asarray(x)
            return x.shape == self.shape and (x >= self.low - 1e-6).all() and (x <= self.high + 1e-6).all()

    class Dict(_Space):
        def __init__(self, d):
            self.spaces = dict(d)

        def __getitem__(self, k):
            return self.spaces[k]

        def sample(self):
            return {k: v.sample() for k, v in self.spaces.items()}

        def contains(self, x):
            return all(self.spaces[k].contains(x[k]) for k in self.spaces)

    class Env:
        metadata = {}
        observation_space = action_space = None

        def reset(self, seed=None, options=None):
            return None, {}

        def close(self):
            pass

    class Wrapper(Env):
        def __init__(self, env):
            self.env = env
            self.observation_space, self.action_space = env.observation_space, env.action_space

        def reset(self, **kw):
            return self.env.reset(**kw)

        def step(self, a):
            return self.env.step(a)

        def close(self):
            return self.env.close()

        def __getattr__(self, name):
            return getattr(self.env, name)

    spaces = types.SimpleNamespace(Discrete=Discrete, Box=Box, Dict=Dict)
    gym = types.SimpleNamespace(Env=Env, Wrapper=Wrapper, spaces=spaces)
