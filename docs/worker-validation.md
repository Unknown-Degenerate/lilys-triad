# Worker validation on testing

## Live check on unk

Run `bash tools/check_worker.sh /home/unk/Downloads/yuri-a-Matic/game/MonsterLily` from the checkout being tested. The script builds the committed revision, runs targeted offline tests, then starts one game in a temporary container with a 640×360 X display. It mounts the game read-only and publishes no ports. It leaves the existing training containers and Voyeur alone. The smoke run has a 20-minute limit after the build and offline tests.

By default, the test follows a short sequence of cardinal moves and periodic cancel requests. To use a trained goal-conditioned worker, append the path to its trusted `worker_final.zip`. Keep its JSON metadata alongside it. Only the worker is evaluated. No training or checkpoint saves occur.

The final `WORKER_SMOKE` JSON reports the game hash, action count, controller outcomes, readable observations, distinct maps, XTEST sends, episode endings and mean environment step time. Passing requires readable starting states, at least 32 readable gameplay observations in 256 decisions, at least two distinct maps, XTEST activity, an executed request and no unresolved terminal transitions. A pass checks input and perception. It cannot establish learning progress or speedup.

## Training options

| Setting | Behavior |
|---|---|
| `STAIRS_DEADLINE=4000` | Truncate with `stairs_timeout` when no stairs have been found on the first floor. The map and Descent legend both count. Zero disables the deadline. |
| `ML_DRY_NURSE=off` | Default control. No detector runs. |
| `ML_DRY_NURSE=observe` | Log findings without intervening. |
| `ML_DRY_NURSE=reset` | Truncate as `dry_nurse` when a reset is recommended. An actual ending has priority. |
| `ML_STATE_FEED=record` | Record screen observations and input audits in rotating JSONL files. |
| `ML_CPU_PROFILE=1` | Write worker CPU profiles and log step timing every 100 decisions or at episode end. |
| `ML_END_FRAMES` | Optional container directory for terminal evidence. Use a writable mounted log directory to keep it. |
| `ML_SCREEN_SIZE` | Training defaults to 1920×1080. The smoke check selects 640×360 explicitly. |

Dry Nurse checks every 90 low-level decisions per episode, including skipped requests. Passive screen rechecks do not advance it. Three consecutive checks with a static screen or repeating cycle in the last 50 decisions recommend a reset. Two consecutive 250-decision windows without a new high floor or character level also recommend a reset. The first two completed windows are reviewed at decisions 270 and 540. A reset carries no death penalty.

Each request gets an input audit. Executed means all requested controller calls succeeded, partial means some succeeded, failed means all were rejected and skipped means no request was sent. Automatic inputs are tracked separately. Accepted input does not guarantee an in-game effect. TensorBoard reports input fractions, episode outcomes and available goal or tactic metrics.

## Recovery

Use `--resume /app/models/worker_final.zip` with the matching stage in the two-tier trainer, or set `RESUME_FROM` for that invocation. The step budget is additional. This resumes weights, optimizer state, timestep count and reward normalization at a new episode. The active game, partially collected rollouts and recurrent hidden state are not saved. Resumed runs write under `resumed/`.

Preserve each ZIP together with its JSON and `_vecnormalize.pkl` files. New checkpoints include hashes for both files. Older SB3 numbered checkpoints use `worker_vecnormalize_N_steps.pkl` and can only be checked by naming, stage, step count and compatible spaces. Missing statistics or incompatible spaces stop recovery. Only load trusted files. The last replaced checkpoint generation is kept under `previous/`.

The main three-tier trainer automatically restores matching executor, tactician and strategist pairs. Scratch mode starts fresh. The 9-action motion model is separate from the 20-action Monster Lily executor. The smoke script accepts a 20-action legacy goal-conditioned worker, not an executor or motion model. In supervised play, Dry Nurse reset mode takes over loop intervention from LoopGuard. Observation mode leaves LoopGuard active.
