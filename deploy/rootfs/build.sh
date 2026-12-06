#!/bin/bash
set -euo pipefail
source_assets=${EMBED_ASSET_CACHE:-$ROOTFS_SOURCE/.assets}
mkdir -m 700 .assets
jq -er '.groups | [.e5,.minilm,.qwen3,.gemma2,."gemma2-media"] | flatten | .[] | [.path,.sha256] | @tsv' assets.lock.json > .assets/serving-assets.tsv
while IFS=$'\t' read -r name digest; do
    [[ "$name" =~ ^[a-zA-Z0-9_.-]+$ && "$digest" =~ ^[a-fA-F0-9]{64}$ ]]
    install -m 600 "$source_assets/$name" ".assets/$name"
    printf '%s  %s\n' "$digest" ".assets/$name" | sha256sum -c -
done < .assets/serving-assets.tsv
# The worker's generated release uses relative sibling library links.
worker=$(realpath -e "$source_assets/embedding-worker/current")
[[ "$worker" == "$(realpath -e "$source_assets/embedding-worker")/"* ]]
mkdir .assets/embedding-worker
rsync -a "$worker" .assets/embedding-worker/
ln -s "${worker##*/}" .assets/embedding-worker/current
.venv/bin/python service/main.py --version
