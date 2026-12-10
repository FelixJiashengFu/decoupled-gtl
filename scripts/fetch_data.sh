#!/usr/bin/env bash
# Install the benchmark tables and embeddings (~199 MiB, CC BY 4.0) from a fixed revision.
set -euo pipefail
if [[ $# -gt 1 ]]; then
    echo "Usage: bash scripts/fetch_data.sh [destination]" >&2
    exit 2
fi
if [[ ${1:-} == "--help" || ${1:-} == "-h" ]]; then
    echo "Usage: bash scripts/fetch_data.sh [destination]"
    echo "Download and verify the LIC and AoI benchmark files (default destination: data)."
    exit 0
fi

dest="${1:-data}"
manifest="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/benchmark-data.sha256"
upstream="https://github.com/nmdl-mizo/decoupled-gnn-transfer-learning.git"
revision="b5a0ce65774c1a41918ea764f5f01bd8fbde0834"

if command -v sha256sum >/dev/null; then
    checksum=(sha256sum)
elif command -v shasum >/dev/null; then
    checksum=(shasum -a 256)
else
    echo "Install sha256sum or shasum to verify the benchmark files." >&2
    exit 1
fi

verify() (
    cd -- "$1" && "${checksum[@]}" -c "$manifest"
)

if verify "$dest" >/dev/null 2>&1; then
    echo "Verified benchmark data in $dest (upstream $revision)"
    exit 0
fi

mkdir -p -- "$dest"
tmp="$(mktemp -d -- "$dest/.dgtl-download.XXXXXX")"
trap 'rm -rf -- "$tmp"' EXIT
repo="$tmp/src"
git init -q "$repo"
git -C "$repo" config core.autocrlf false
git -C "$repo" remote add origin "$upstream"
git -C "$repo" sparse-checkout set data
git -C "$repo" fetch --depth 1 --no-tags --filter=blob:none origin "$revision"
git -C "$repo" checkout -q --detach "$revision"

# Verify the entire download before replacing any local file. Each rename is atomic.
verify "$repo/data"
while read -r digest path; do
    target="$dest/$path"
    mkdir -p -- "$(dirname -- "$target")"
    mv -f -- "$repo/data/$path" "$target"
done < "$manifest"
verify "$dest" >/dev/null
echo "Verified benchmark data in $dest (upstream $revision)"
