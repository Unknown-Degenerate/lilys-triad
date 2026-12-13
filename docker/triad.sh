#!/usr/bin/env bash
# Single-worker diagnostic and training launcher. The host install stays read-only.
set -euo pipefail
cd "$(dirname "$0")/.."
game=${1:-}
mode=${2:-verify}
case "$game" in
  adom) source_dir="${3:-$HOME/.steam/steam/steamapps/common/ADOM}" ;;
  brogue) source_dir="${3:-$PWD/game/BrogueCE-linux}" ;;
  *) echo "Usage: $0 adom|brogue [verify|train|play] [install-directory]" >&2; exit 2 ;;
esac
case "$mode" in verify|train|play) ;; *) exit 2 ;; esac
[[ -d "$source_dir" ]] || { echo "Missing game folder: $source_dir" >&2; exit 1; }
source_dir=$(realpath "$source_dir")
extra=()
if [[ "$game" == adom && -n "${ADOM_STEAM_API:-}" ]]; then
  [[ -f "$ADOM_STEAM_API" ]] || { echo "Missing $ADOM_STEAM_API"; exit 1; }
  extra=(-v "$(realpath "$ADOM_STEAM_API"):/mnt/steam32/libsteam_api.so:ro")
fi
echo "[Triad] host runtime-check-2"
docker compose run "${extra[@]}" --rm --no-deps -e ACTOR_SLOTS=1 -e SDL_AUDIODRIVER=dummy \
  -e STEPS="${STEPS:-5000}" -e TIER="${TIER:-executor}" \
  -v "$source_dir:/mnt/triad-install:ro" actor bash -ec '
    grep -q runtime-check-2 /app/roguebot/games/graphical.py || {
      echo "Stale actor image. Run docker compose build actor from this checkout." >&2
      exit 1
    }
    game=$1
    mode=$2
    dir=$(mktemp -d)
    cp -a /mnt/triad-install/. "$dir/"
    chmod -R u+rwX "$dir"
    if [[ "$game" == adom ]]; then
      test -f "$dir/adom" || { echo "Missing adom in mounted folder"; exit 1; }
      test -x /lib/ld-linux.so.2 || { echo "Missing i386 loader. Rebuild actor."; exit 1; }
      chmod u+x "$dir/adom"
      if [[ -f /mnt/steam32/libsteam_api.so ]]; then
        mkdir -p "$dir/.triad32"
        cp /mnt/steam32/libsteam_api.so "$dir/.triad32/"
      fi
      api=$(python -c "import sys; from roguebot.games.adom_runtime import steam_api; print(steam_api(sys.argv[1]))" "$dir")
      echo "ADOM Steam API: $api"
      deps=$(LD_LIBRARY_PATH="$(dirname "$api")" ldd "$dir/adom" 2>&1) || { echo "$deps"; exit 1; }
      if grep -F "not found" <<< "$deps"; then exit 1; fi
    else
      for exe in brogue brogue-ce; do if [[ -f "$dir/$exe" ]]; then chmod u+x "$dir/$exe"; fi; done
    fi
    opts=(--game "$game" --game-dir "$dir")
    probe=$(mktemp -d)
    cp -a "$dir/." "$probe/"
    timeout 150s python -m roguebot verify --game "$game" --game-dir "$probe"
    case "$mode" in
      train) exec python -m roguebot train "${opts[@]}" --envs 1 --steps "$STEPS" --tier "$TIER" ;;
      play) exec python -m roguebot play "${opts[@]}" --episodes 1 ;;
    esac
  ' triad "$game" "$mode"
