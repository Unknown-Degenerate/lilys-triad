#!/usr/bin/env bash
# Rebuild the image and start the bot in the mode you pick.
#
#   ./rebuild_bots.sh                      menu
#   ./rebuild_bots.sh worker               stage 1: train the goal-conditioned worker (default path)
#   ./rebuild_bots.sh manager [worker.zip] stage 2: train a learned manager on a frozen worker
#   ./rebuild_bots.sh flat                 baseline: one flat recurrent policy, no goals
#   ./rebuild_bots.sh flat-nomem           baseline: flat, plain PPO (no LSTM)
#   ./rebuild_bots.sh watch [model.zip]    play a trained model on screen (VNC on localhost:5900)
#   ./rebuild_bots.sh shell                bash inside the container
#   ./rebuild_bots.sh test                 run the unit tests inside the container
#   ./rebuild_bots.sh export               export the knowledge base to ./data/knowledge_export (+ .zip) for another model or bot
#   ./rebuild_bots.sh probe                time torch's CPU math under each thread/kernel setting (use if startup hangs)
#   ./rebuild_bots.sh build                rebuild the image only
#
# Options (environment variables):  ENVS=3 (games in parallel, max 3)  STEPS=1000000
#   LOG_IMAGES=0 (no debug images)  MANAGER=models/manager_final.zip (watch with a learned manager)
#   PRUNE=1 (also prune ALL stopped containers / dangling images / unused networks on this machine)
set -Eeuo pipefail
cd "$(dirname "$0")"

MODE="${1:-}"
ARG="${2:-}"
ENVS="${ENVS:-3}"
STEPS="${STEPS:-1000000}"
(( ENVS >= 1 && ENVS <= 3 )) || { echo "ENVS must be 1..3 (the image starts 3 virtual displays)" >&2; exit 1; }
mkdir -p data models tensorboard logs

MODES=(
  "worker       train the goal-conditioned worker (stage 1)"
  "manager      train a learned manager on a frozen worker (stage 2)"
  "flat         baseline: flat recurrent policy, no goals"
  "flat-nomem   baseline: flat plain PPO, no LSTM"
  "watch        play a trained model on screen (VNC)"
  "shell        bash inside the container"
  "test         run unit tests in the container"
  "probe        diagnose slow/hanging torch CPU math"
  "export       export the knowledge base (bundle + zip in ./data)"
  "build        rebuild the image only"
)

if [[ -z "$MODE" ]]; then
  echo "Entry points:"
  PS3="Pick one (number): "
  select line in "${MODES[@]}"; do
    [[ -n "${line:-}" ]] && { MODE="${line%% *}"; break; }
  done
fi

# choose_model <regex> <prompt>: explicit path argument wins; else newest match, or a menu if several
choose_model() {
  if [[ -n "$ARG" ]]; then echo "$ARG"; return; fi
  local -a found
  # order: worker_final, flat_final, other *_final, then checkpoints (newest first)
  mapfile -t found < <({ ls models/worker_final.zip 2>/dev/null; ls models/flat_final.zip 2>/dev/null; ls -t models/*_final.zip 2>/dev/null; ls -t models/*.zip 2>/dev/null; } | awk '!seen[$0]++' | grep -E "$1" || true)
  if (( ${#found[@]} == 0 )); then
    echo "No model matching '$1' in ./models - train one first (./rebuild_bots.sh worker)." >&2
    exit 1
  fi
  if (( ${#found[@]} == 1 )) || [[ ! -t 0 ]]; then echo "${found[0]}"; return; fi
  PS3="$2 "
  select f in "${found[@]}"; do [[ -n "${f:-}" ]] && { echo "$f"; return; }; done
}

case "$MODE" in
  worker)      BOT_CMD="python train.py --stage worker --envs $ENVS --steps $STEPS" ;;
  flat)        BOT_CMD="python train.py --stage flat --envs $ENVS --steps $STEPS" ;;
  flat-nomem)  BOT_CMD="python train.py --stage flat --no-memory --envs $ENVS --steps $STEPS" ;;
  manager)
    WORKER="$(choose_model 'models/worker' 'Worker to freeze:')"
    BOT_CMD="python train.py --stage manager --worker $WORKER --envs $ENVS --steps ${STEPS_MANAGER:-$STEPS}" ;;
  watch)
    MODEL="$(choose_model 'models/(worker|flat)' 'Model to watch:')"
    FLAGS=""
    [[ "$(basename "$MODEL")" == flat* ]] && FLAGS="--flat"
    if [[ -z "${MANAGER:-}" && -t 0 && -z "$FLAGS" ]]; then
      read -rp "Learned manager .zip (Enter = rule-based manager): " MANAGER || true
    fi
    [[ -n "${MANAGER:-}" ]] && FLAGS="$FLAGS --manager $MANAGER" ;;
  shell|test|build|probe|export) ;;
  *) echo "Unknown mode '$MODE'. Run ./rebuild_bots.sh with no argument for the menu." >&2; exit 1 ;;
esac

echo "=== Stopping running bots ==="
docker compose -f docker-compose.legacy.yml down --remove-orphans
if [[ "${PRUNE:-0}" == "1" ]]; then
  docker container prune -f
  docker image prune -f
  docker network prune -f
fi

echo "=== Rebuilding bot image ==="
DOCKER_BUILDKIT=1 docker compose -f docker-compose.legacy.yml build --pull=false trainer

case "$MODE" in
  build) echo "Image rebuilt." ;;
  shell) exec docker compose -f docker-compose.legacy.yml run --rm --service-ports trainer bash ;;
  test)  exec docker compose -f docker-compose.legacy.yml run --rm trainer python -m pytest -q tests ;;
  probe) exec docker compose -f docker-compose.legacy.yml run --rm trainer python -m roguebot.core.torch_env ;;
  export) exec docker compose -f docker-compose.legacy.yml run --rm trainer python tools/export_knowledge.py data/knowledge_export --images --zip ;;
  watch)
    echo "=== Watching $MODEL (VNC viewer -> localhost:5900) ==="
    exec docker compose -f docker-compose.legacy.yml run --rm --service-ports -e LOG_IMAGES=0 trainer bash -c \
      "x11vnc -display :99 -forever -nopw -bg >/dev/null 2>&1; python watch.py $MODEL $FLAGS" ;;
  *)
    echo "=== Starting: $BOT_CMD ==="
    BOT_CMD="$BOT_CMD" docker compose -f docker-compose.legacy.yml up -d --force-recreate
    echo "=== Container status ==="
    docker compose -f docker-compose.legacy.yml ps
    echo "=== Follow logs ==="
    echo "docker compose -f docker-compose.legacy.yml logs -f trainer --tail=100" ;;
esac
