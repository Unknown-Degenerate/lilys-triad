"""Parallel training across Docker containers.

    coordinator   one container. HTTP/JSON (stdlib). Knows every actor slot (a slot = one game on one virtual
                  display), hands out training tasks (curriculum + retrain requests), leases slots to learners,
                  aggregates encounter statistics from everyone and applies the 590/600 retrain rule globally.
    actor         N containers (docker compose --scale actor=N). Each runs SLOTS env servers (one Xvfb display
                  and one game each), registers them with the coordinator and heartbeats.
    learner       one container. Takes the next task, leases slots, drives them through RemoteVecEnv
                  (step all slots in parallel), runs PPO / RecurrentPPO and saves models to the shared volume,
                  where actors pick up the frozen lower tiers for the next task.

Nothing waits forever: every socket call has a timeout, leases expire without heartbeats, a slot that dies in the
middle of a rollout is replaced (its episode ends as truncated) and tasks whose learner vanished are re-queued.
"""
