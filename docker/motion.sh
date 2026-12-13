#!/usr/bin/env bash
# One disposable, non-interactive worker. Only shared state persists.
set -euo pipefail
cd "$(dirname "$0")/.."
game=${1:-}
steps=${2:-0}
src=${3:-}
steam="$HOME/.steam/steam/steamapps/common"
case "$game" in
  brogue) src=${src:-"$HOME/Downloads/roguebot_v3/game/BrogueCE-linux"} ;;
  monsterlily) src=${src:-"$steam/Monster Lily"} ;;
  cavesofqud) src=${src:-"$steam/Caves of Qud"} ;;
  cogmind) src=${src:-"$steam/Cogmind"} ;;
  rogueelements) src=${src:-"$PWD/game/RogueElements"} ;;
  adom) src=${src:-"$steam/ADOM"} ;;
  rogue) src=${src:-"$PWD/game/rogue"} ;;
  nethack) ;;
  *) echo "Usage: $0 GAME [STEPS or HOURS with h suffix, default 0] [INSTALL_DIRECTORY]" >&2; exit 2 ;;
esac
mounts=()
if [[ -n "$src" ]]; then
  [[ -d "$src" ]] || { echo "Missing $src. Supply the install directory as argument 3." >&2; exit 1; }
  mounts+=(-v "$(realpath "$src"):/mnt/install:ro")
fi
if [[ -n "${RESUME_FROM:-}" ]]; then
  [[ "$game" == brogue && -f "$RESUME_FROM/motion9.zip" && -f "$RESUME_FROM/motion9-normalize.pkl" ]] || exit 2
  mounts+=(-v "$(realpath "$RESUME_FROM"):/mnt/legacy:ro")
fi
mkdir -p shared
image=${TRIAD_IMAGE:-triad-testing:local}
docker run --rm --init --cpus=2 --memory=6g --pids-limit=256 \
  -e ACTOR_SLOTS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e OPENCV_FOR_THREADS_NUM=1 -e TERM=xterm -e SDL_AUDIODRIVER=dummy -e MAX_NONPLAY=12 \
  -e LOG_IMAGES=0 -e LOG_DIR=/tmp/logs -e HOME=/tmp/triad-home \
  -e VARIANT="${VARIANT:-base}" -v "$PWD/shared:/shared" "${mounts[@]}" \
  --user "$(id -u):$(id -g)" "$image" bash -ec '
    mkdir -p "$HOME"
    opts=(--game "$1" --variant "$VARIANT")
    case "$2" in
      *h) opts+=(--hours "${2%h}") ;;
      *) opts+=(--steps "$2") ;;
    esac
    if [[ -d /mnt/install ]]; then
      dir=$(mktemp -d)
      cp -a /mnt/install/. "$dir/"
      chmod -R u+rwX "$dir"
      opts+=(--game-dir "$dir")
    fi
    if [[ -d /mnt/legacy ]]; then opts+=(--resume-from /mnt/legacy); fi
    exec python -u -m roguebot motion "${opts[@]}"
  ' triad "$game" "$steps"
