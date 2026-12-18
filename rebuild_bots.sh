#!/usr/bin/env bash
# Rebuild the image and start the bot in the mode you pick.
#
#   ./rebuild_bots.sh                      menu
#   ./rebuild_bots.sh worker               stage 1: train the goal-conditioned worker (default path)
#   ./rebuild_bots.sh manager [worker.zip] stage 2: train a learned manager on a frozen worker
#   ./rebuild_bots.sh flat                 baseline: one flat recurrent policy, no goals
#   ./rebuild_bots.sh flat-nomem           baseline: flat, plain PPO (no LSTM)
#   ./rebuild_bots.sh watch [model.zip]    play a trained model on screen (VNC on localhost:5901)
#   ./rebuild_bots.sh shell                bash inside the container
#   ./rebuild_bots.sh test                 run the unit tests inside the container
#   ./rebuild_bots.sh export               export the knowledge base to ./data/knowledge_export (+ .zip) for another model or bot
#   ./rebuild_bots.sh probe                time torch's CPU math under each thread/kernel setting (use if startup hangs)
#   ./rebuild_bots.sh build                rebuild the image only
#
#   ./rebuild_bots.sh train                choose game and duration
#   ./rebuild_bots.sh train brogue 2^13    8192 additional steps
#   ./rebuild_bots.sh train nethack 1.5h   90 minutes plus rollout completion
# Options (environment variables):  ENVS=3 (games in parallel, max 3)  STEPS=1000000
#   VOYEUR=0 (disable dashboard)  VOYEUR_PORT (override localhost port)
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
  "train        choose a game and train by steps or hours"
)

if [[ -z "$MODE" ]]; then
  echo "Entry points:"
  PS3="Pick one (number): "
  select line in "${MODES[@]}"; do
    [[ -n "${line:-}" ]] && { MODE="${line%% *}"; break; }
  done
fi

# Triad uses a separate one-worker launcher. Keep legacy Compose services running.
if [[ "$MODE" == train ]]; then
  games=(brogue nethack rogue monsterlily adom cogmind cavesofqud rogueelements)
  game="$ARG"
  budget="${3:-}"
  dir="${4:-}"
  if (( $# > 4 )); then echo 'Usage: ./rebuild_bots.sh train GAME BUDGET [DIRECTORY]' >&2; exit 2; fi
  if [[ -z "$game" ]]; then
    PS3="Game number: "
    select choice in "${games[@]}"; do
      if [[ -n "$choice" ]]; then game=$choice; break; fi
    done
  fi
  [[ " ${games[*]} " == *" $game "* && "$game" =~ ^[a-z]+$ ]] || { echo "Unknown game: $game" >&2; exit 2; }
  if [[ -z "$budget" ]]; then
    echo '1) Power-of-two steps (additional steps)'
    echo '2) Hours (finish and save the current rollout)'
    read -rp 'Duration type [1/2]: ' kind
    case "$kind" in
      1) read -rp 'Steps, e.g. 256, 512, 1024, 8192 or 2^14: ' budget ;;
      2) read -rp 'Hours, e.g. 0.5, 1 or 4: ' budget; budget="${budget}h" ;;
      *) echo 'Choose 1 or 2.' >&2; exit 2 ;;
    esac
    if (( $# < 4 )); then
      read -rp 'Game directory [Enter for default]: ' dir
    fi
  fi
  if [[ "$budget" =~ ^2\^([0-9]{1,2})$ ]]; then
    exponent=$((10#${BASH_REMATCH[1]}))
    (( exponent >= 8 && exponent <= 62 )) || { echo 'Use 2^8 through 2^62.' >&2; exit 2; }
    budget=$((1 << exponent))
  fi
  if [[ "$budget" =~ ^[1-9][0-9]{0,18}$ ]]; then
    if (( budget < 256 || (budget & (budget - 1)) != 0 )); then
      echo 'Steps must be a power of two, at least 256.' >&2; exit 2
    fi
    duration="$budget additional steps"
  elif [[ "$budget" =~ ^([0-9]+([.][0-9]+)?|[.][0-9]+)h$ && "$budget" =~ [1-9] ]]; then
    duration="${budget%h} hours, rounded up to a completed rollout"
  else
    echo 'Use a power of two (8192 or 2^13) or positive hours (0.5h).' >&2; exit 2
  fi
  [[ "$dir" != "~/"* ]] || dir="$HOME/${dir:2}"
  [[ -z "$dir" || -d "$dir" ]] || { echo "Missing directory: $dir" >&2; exit 2; }
  echo "Triad movement training | $game | $duration | one worker"
  flags=()
  if [[ "$game" == cogmind ]]; then
    flags+=(--build-arg WITH_WINE=1)
    export TRIAD_IMAGE="${TRIAD_IMAGE:-triad-training:wine}"
  else
    export TRIAD_IMAGE="${TRIAD_IMAGE:-triad-training:local}"
  fi
  docker build "${flags[@]}" -t "$TRIAD_IMAGE" .
  exec bash ./docker/motion.sh "$game" "$budget" "$dir"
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
# Unregister only this checkout's bot before recreating its trainer.
if command -v python3 >/dev/null 2>&1; then
  python3 voyeur/launch.py stop triad || echo "Warning: could not stop previous Voyeur monitor." >&2
fi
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
    echo "=== Watching $MODEL (VNC viewer -> localhost:5901) ==="
    exec docker compose -f docker-compose.legacy.yml run --rm --service-ports -e LOG_IMAGES=0 trainer bash -c \
      "x11vnc -display :99 -forever -nopw -bg >/dev/null 2>&1; python watch.py $MODEL $FLAGS" ;;
  *)
    echo "=== Starting: $BOT_CMD ==="
    BOT_CMD="$BOT_CMD" docker compose -f docker-compose.legacy.yml up -d --force-recreate
    echo "=== Container status ==="
    docker compose -f docker-compose.legacy.yml ps
    VOYEUR_URL=""
    if [[ "${VOYEUR:-1}" != 0 ]]; then
      if command -v python3 >/dev/null 2>&1 && TRAINER_ID="$(docker compose -f docker-compose.legacy.yml ps -q trainer)" && [[ -n "$TRAINER_ID" ]]; then
        if ! VOYEUR_URL="$(python3 voyeur/launch.py start triad "$TRAINER_ID" "$ENVS")"; then
          echo "Warning: Voyeur could not start; training continues." >&2
          VOYEUR_URL=""
        fi
      else
        echo "Warning: Voyeur needs host Python 3 and a running trainer; training continues." >&2
      fi
    fi
    echo "=== Follow logs ==="
    echo "docker compose -f docker-compose.legacy.yml logs -f trainer --tail=100"
    if [[ -n "$VOYEUR_URL" ]]; then echo "Voyeur: $VOYEUR_URL"; fi ;;
esac
