#!/bin/bash
set -euo pipefail
source_assets=${EMBED_ASSET_CACHE:-$ROOTFS_SOURCE/.assets}
mkdir -m 700 .assets
jq -er '.groups | [.e5,.minilm,.qwen3,.embeddinggemma2,."embeddinggemma2-media",.tokenizers] | flatten | .[] | [.path,.sha256] | @tsv' assets.lock.json > .assets/serving-assets.tsv
while IFS=$'\t' read -r name digest; do
    [[ "$name" != *".."* ]]
    [[ ( "$name" =~ ^[a-zA-Z0-9_.-]+$ || "$name" =~ ^tokenizers/[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+$ ) && "$digest" =~ ^[a-fA-F0-9]{64}$ ]]
    mkdir -m 700 -p "$(dirname ".assets/$name")"
    install -m 600 "$source_assets/$name" ".assets/$name"
    printf '%s  %s\n' "$digest" ".assets/$name" | sha256sum -c -
done < .assets/serving-assets.tsv
# The worker's generated release uses relative sibling library links.
worker=$(realpath -e "$source_assets/embedding-worker/current")
[[ "$worker" == "$(realpath -e "$source_assets/embedding-worker")/"* ]]
mkdir .assets/embedding-worker
rsync -a "$worker" .assets/embedding-worker/
ln -s "${worker##*/}" .assets/embedding-worker/current
.venv/bin/python - <<'PY'
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path

root = Path.cwd()
root_device = root.stat().st_dev
worker = (root / ".assets/embedding-worker/current").resolve(strict=True)
manifest = json.loads((worker / "manifest.json").read_text())
if manifest["dirty"] or manifest["source_revision"] != os.environ["ROOTFS_REVISION"]:
    raise SystemExit("Build the worker with the same --revision as the release before staging.")
patches = sorted((root / "service/native").glob("*.patch"))
if sha256(b"".join(p.read_bytes() for p in patches)).hexdigest() != manifest["patch_sha256"]:
    raise SystemExit("Worker patches do not match this revision. Rebuild the worker first.")
for name, digest in manifest["files"].items():
    path = (worker / name).resolve(strict=True)
    if path.parent != worker:
        raise SystemExit(f"Worker file outside release: {name}")
    with path.open("rb") as handle:
        if file_digest(handle, "sha256").hexdigest() != digest:
            raise SystemExit(f"Incorrect worker hash: {name}")
for path in root.rglob("*"):
    if path.is_symlink() and path.resolve(strict=True).stat().st_dev != root_device:
        raise SystemExit(f"External filesystem dependency: {path}")
for ext in ("service", "caddy"):
    name = f"embedding-mcp.{ext}"
    template = (root / "service/deploy" / name).read_text()
    (root.parent / name).write_text(template.replace("@APP@", str(root)))
PY
.venv/bin/python service/main.py --version
