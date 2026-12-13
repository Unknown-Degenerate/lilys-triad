# Lily’s Triad

> **Stable baseline for Brogue CE movement only.** The executor completed 512 live steps and four PPO updates with finite weights. Dungeon progression, the other tiers and the other games remain experimental.

Lily’s Triad is a bot learning to play roguelikes by playing with itself as three different people. They share one character, one keyboard and, inevitably, one death screen.

| Who | Question | Example |
|---|---|---|
| Strategist | What should we accomplish? | “Get to the next floor.” |
| Tactician | How do we get there? | “Go around the enemy.” |
| Executor | Which key do I press now? | “One step west.” |

The three roles cooperate on a single run. Training starts with the executor. The tactician then learns to direct it, and the strategist learns to choose longer-term goals. The project uses hierarchical reinforcement learning. There are no opposing copies of the bot in the dungeon.

## Reproduce the baseline

From the repository root on Linux x86-64 with Docker, build the image and run the original nine-action diagnostic. The output directory must be fresh because the diagnostic starts a new model.

```bash
docker build -t triad-check:1b262f5 .
TRIAD_OUTPUT="$(mktemp -d "$HOME/Downloads/triad-run.XXXXXX")" \
BROGUE_DIR="$HOME/Downloads/roguebot_v3/game/BrogueCE-linux" bash docker/brogue-ppo.sh
```

The live run recorded 293 movements and 96 distinct coordinate pairs across five launches. Coordinates can repeat across maps. The earlier synthetic check used 20 actions. The live policy uses eight directions and wait. It cannot descend, and its weights cannot be loaded into a 20-action model.

Keep `motion9.zip` together with `motion9-normalize.pkl`. Existing trained weights and game files are external. The generic training CLI uses a different action space. Development continues on `testing`.
