import gymnasium as gym
from gymnasium import spaces
import numpy as np
import os
import random
import json
from stable_baselines3 import PPO

class MonsterLilyGymEnv(gym.Env):
    def __init__(self, env, worker_id):
        super().__init__()
        self.env = env
        self.worker_id = worker_id
        
        self.action_space = spaces.Discrete(7)
        self.actions = ["UP", "DOWN", "LEFT", "RIGHT", "WAIT", "PICKUP", "DESCEND"]
        
        # Observation Space: [HP, Max_HP, Level, Screen_Type_ID] + Map_Flattened (2400)
        self.observation_space = spaces.Box(low=0, high=255, shape=(2404,), dtype=np.float32)
        
        self.char_to_idx = {" ": 0, "#": 1, "?": 2, "@": 3}
        self.idx_counter = 4
        self.reload_knowledge()

    def reload_knowledge(self):
        """Loads entities from JSON to build the character dictionary."""
        if os.path.exists("knowledge.json"):
            with open("knowledge.json", "r") as f:
                kb = json.load(f)
                
            for entity_key in kb.get("entities", {}).keys():
                if entity_key not in self.char_to_idx:
                    self.char_to_idx[entity_key] = self.idx_counter
                    self.idx_counter += 1

    def _get_obs(self, state):
        # Hot-reload check for new entities
        if len(self.char_to_idx) < self.idx_counter + 5:
            self.reload_knowledge()

        ui = state.get("ui", {})
        hp = ui.get("hp", 0)
        max_hp = ui.get("max_hp", 30)
        level = ui.get("level", 1)
        
        screen_map = {"GAMEPLAY": 1, "MODAL": 2, "DEATH": 3, "TITLE": 4}
        screen_val = screen_map.get(state.get("screen_type", "GAMEPLAY"), 0)
        
        map_grid = state.get("map", [[" " for _ in range(60)] for _ in range(40)])
        map_array = np.zeros((40, 60), dtype=np.float32)
        
        for y in range(40):
            for x in range(60):
                char = map_grid[y][x]
                # If it's a new string (e.g., "*_red") not in dict, map to "?" (2)
                map_array[y][x] = self.char_to_idx.get(char, 2) 
                
        return np.concatenate([[hp, max_hp, level, screen_val], map_array.flatten()])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        state = self.env.reset()
        return self._get_obs(state), {}

    def step(self, action_idx):
        # This function is technically not used by the LifecycleManager directly,
        # but SB3 requires it. We delegate to the parent env.
        action_str = self.actions[action_idx]
        state, reward, done, info = self.env.step(action_str)
        return self._get_obs(state), reward, done, False, {}

class RLAgent:
    def __init__(self, env, worker_id):
        self.worker_id = worker_id
        self.gym_env = MonsterLilyGymEnv(env, worker_id)
        
        os.makedirs("logs/models", exist_ok=True)
        self.model_path = f"logs/models/ppo_monster_lily_{worker_id}.zip"
        
        if os.path.exists(self.model_path):
            print(f"[{self.worker_id}] Loading existing model from {self.model_path}")
            self.model = PPO.load(self.model_path, env=self.gym_env)
        else:
            print(f"[{self.worker_id}] Creating new PPO model.")
            self.model = PPO("MlpPolicy", self.gym_env, verbose=0, learning_rate=0.0003, n_steps=2048, batch_size=64)
            
    def act(self, state):
        """Uses the passed state to predict an action and applies the mask."""
        obs = self.gym_env._get_obs(state)
        action_idx, _states = self.model.predict(obs, deterministic=False)
        
        # Apply Action Masking based on the CURRENT state (no extra screenshots)
        mask = self.gym_env.env.get_action_mask(state)
        
        if mask[action_idx] == 0:
             valid_actions = [i for i, m in enumerate(mask) if m == 1]
             if valid_actions:
                 action_idx = random.choice(valid_actions)
                 
        return self.gym_env.actions[action_idx]

    def get_random_action(self):
        return random.choice(self.gym_env.actions)

    def learn(self, state, action, reward, done):
        # We rely on PPO's built-in learning loop (n_steps=2048) rather than step-by-step learning
        pass
        
    def save(self):
        self.model.save(self.model_path)
