import sys
from roguebot.adapters.discovery import DiscoveryManager
from roguebot.adapters.monster_lily_env import MonsterLilyEnv
from roguebot.core.lifecycle import LifecycleManager

class DummyAgent:
    def act(self, state):
        if state.get("screen_type") == "GAMEPLAY":
            # Example logic: If the legend says there is a "Moon", attack it
            legend = state.get("enemy_legend", {})
            if "Moon" in legend.values():
                return "RIGHT" # Move towards it (simplified)
            
            # If we have the "Lust" status, maybe we shouldn't attack blindly
            if "Lust" in state.get("statuses", []):
                return "WAIT"
                
            return "RIGHT"
        return "WAIT"
        
    def get_random_action(self):
        import random
        # When stuck, try moving or waiting to clear the input buffer
        return random.choice(["UP", "DOWN", "LEFT", "RIGHT", "WAIT", "ESCAPE"])
        
    def learn(self, state, action, reward, done):
        pass 

def main():
    print("=== Monster Lily Bot Initializing ===")
    discovery = DiscoveryManager()
    env = MonsterLilyEnv(discovery, game_path="game/MonsterLily")
    agent = DummyAgent()
    manager = LifecycleManager(env, agent)
    
    try:
        manager.run()
    except KeyboardInterrupt:
        print("\n[System] Shutting down gracefully.")
        if env.proc:
            env.proc.terminate()
        sys.exit(0)

if __name__ == "__main__":
    main()
