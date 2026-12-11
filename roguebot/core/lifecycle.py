import time
from collections import Counter

class LifecycleManager:
    def __init__(self, env, agent, victory_pause=15):
        self.env = env
        self.agent = agent
        self.victory_pause = victory_pause
        self.state_history = []

    def _cycle_detected(self, state):
        """Checks for spatial loops AND message log spam."""
        
        # 1. Message Log Spam Detection
        messages = state.get("message_log", [])
        if len(messages) >= 5:
            # If the last 5 messages are identical, we are stuck in an action loop
            last_5 = messages[-5:]
            if len(set(last_5)) == 1: 
                print(f"[Anti-Loop] Message spam detected: '{last_5[0]}'")
                return True

        # 2. State Hash Detection (fallback for silent loops)
        # We hash the UI + Player Position + Statuses
        state_hash = str(state.get("ui", {})) + str(state.get("statuses", []))
        self.state_history.append(state_hash)
        
        if len(self.state_history) > 20:
            self.state_history.pop(0)
            
        return self.state_history.count(state_hash) > 10

    def run(self):
        print("[Lifecycle] Starting endless training loop.")
        while True:
            state = self.env.reset()
            done = False
            
            while not done:
                action = self.agent.act(state)
                
                if self._cycle_detected(state):
                    print("[Anti-Loop] Injecting random action to break loop.")
                    action = self.agent.get_random_action()
                    self.state_history.clear()
                
                state, reward, done, info = self.env.step(action)
                self.agent.learn(state, action, reward, done)
                
                if state.get("screen_type") == "DEATH":
                    print("[Lifecycle] Death detected. Restarting...")
                    done = True
                elif state.get("screen_type") == "VICTORY":
                    print("[Lifecycle] Victory! Sitting on screen for 15 seconds.")
                    time.sleep(self.victory_pause)
                    done = True
