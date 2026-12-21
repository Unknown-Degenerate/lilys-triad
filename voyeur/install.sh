#!/usr/bin/env bash
# Install static files only. No Docker/systemd mutations.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
dest=$(realpath -m "${1:?usage: install.sh OUTPUT_DIRECTORY}")
mkdir -p "$dest"
if [[ -f "$dest/index.html" ]]; then
    cp "$dest/index.html" "$dest/index.html.backup.$(date +%s)"
fi
for f in voyeur-logo.svg voyeur-logo-dark.svg research.js index.html; do
    install -m 644 "$src/web/$f" "$dest/$f.new"
    mv "$dest/$f.new" "$dest/$f"
done
echo "Voyeur static files installed in $dest; no services restarted."
