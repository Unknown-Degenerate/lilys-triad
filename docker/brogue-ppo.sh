#!/usr/bin/env bash
set -euo pipefail
src=${BROGUE_DIR:-"$HOME/Downloads/roguebot_v3/game/BrogueCE-linux"}
out=${TRIAD_OUTPUT:-"$HOME/Downloads/triad-check/ppo"}
test -d "$src" || { echo "Missing $src"; exit 1; }
mkdir -p "$out"
docker run --rm --init -i --cpus=2 --memory=6g --pids-limit=192 \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e ACTOR_SLOTS=1 -e SDL_AUDIODRIVER=dummy \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  -e OPENCV_FOR_THREADS_NUM=1 -e OMP_THREAD_LIMIT=1 -e MAX_NONPLAY=6 \
  -v "$src:/mnt/brogue:ro" -v "$out:/shared" triad-check:1b262f5 \
  timeout -k 10s 900s python -u - <<'PY' 2>&1 | tee "$out/run.log"
import os, shutil, torch, numpy as np, gymnasium as gym
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecCheckNan
from roguebot.training.trainer import build_model,build_tier_env
from roguebot.games.profiles import ACTIONS
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.backends.mkldnn.enabled=False
torch.manual_seed(23)
np.random.seed(23)
print("[CPU]",torch.__version__,torch.get_num_threads(),"thread, mkldnn off")

class Probe(gym.Env):
    def __init__(self):
        from roguebot.core.tiers import ExecutorEnv
        from roguebot.games.env import RogueEnv
        from roguebot.games.base import GameAdapter
        from roguebot.games.profiles import load_profile
        e=ExecutorEnv(RogueEnv(GameAdapter(load_profile("brogue"))))
        self.observation_space=e.observation_space
        self.action_space=e.action_space
        self.obs={k:np.zeros(s.shape,np.float32) for k,s in self.observation_space.spaces.items()}
        self.obs["map"][0]=1
    def reset(self,**kw): return self.obs,{}
    def step(self,a):
        self.obs["vec"][:]=np.random.rand(self.obs["vec"].size)
        return self.obs,-.01,False,False,{}

class Motion(gym.Wrapper):
    def __init__(self):
        super().__init__(build_tier_env(dict(game="brogue",tier="executor",game_dir="/tmp/brogue",variant="motion")))
        self.indices=[ACTIONS.index(x) for x in ("N","S","W","E","NW","NE","SW","SE","WAIT")]
        self.action_space=gym.spaces.Discrete(9)
        self.steps=self.moves=self.stalled=0
        self.seen=set()
    def reset(self,**kw):
        obs,info=self.env.reset(**kw)
        self.pos=self.env.unwrapped.facts().player
        self.seen.add(self.pos)
        return obs,info
    def step(self,a):
        result=self.env.step(self.indices[int(a)])
        pos=self.env.unwrapped.facts().player
        self.steps+=1
        moved=pos is not None and self.pos is not None and pos!=self.pos
        self.moves+=int(moved)
        self.stalled=0 if moved else self.stalled+1
        if pos is not None: self.seen.add(pos)
        self.pos=pos
        if self.steps%32==0: print(f"[Motion] steps={self.steps} moves={self.moves} unique={len(self.seen)}")
        if self.stalled>=64: raise RuntimeError("64 steps without displacement")
        return result

def guard(name,t):
    if not torch.isfinite(t).all(): raise FloatingPointError(f"nonfinite {name} shape={tuple(t.shape)}")

def run(factory,live):
    env=VecCheckNan(VecNormalize(DummyVecEnv([factory]),norm_obs=False),raise_exception=True)
    try:
        model=build_model("executor",env,None)
        model.n_epochs=2
        for group in model.policy.optimizer.param_groups: group["lr"]=1e-4
        model.lr_schedule=lambda _:1e-4
        for name,module in model.policy.named_modules():
            if isinstance(module,(torch.nn.Linear,torch.nn.Conv2d,torch.nn.LSTM)):
                module.register_forward_hook(lambda m,i,o,n=name: guard(n,o[0] if isinstance(o,tuple) else o))
        for name,p in model.policy.named_parameters():
            p.register_hook(lambda grad,n=name: guard("gradient "+n,grad))
        before=model.policy.action_net.weight.detach().clone()
        model.learn(total_timesteps=512 if live else 256)
        for name,p in model.policy.named_parameters(): guard(name,p)
        delta=(before-model.policy.action_net.weight.detach()).abs().max().item()
        if not delta>0: raise RuntimeError("No parameter change")
        print(f"[{'Live' if live else 'Synthetic'}] actions={env.action_space.n} updates={model._n_updates} finite=True max_delta={delta:.7g}")
        if live:
            model.save("/shared/motion9.zip")
            env.venv.save("/shared/motion9-normalize.pkl")
    finally: env.close()
run(Probe,False)
shutil.copytree("/mnt/brogue","/tmp/brogue")
run(Motion,True)
PY
