#!/bin/sh
# Stage a GitHub Actions artifact for an offline CUDA build.
set -eu

if [ "$#" -gt 1 ]; then
    echo "Usage: $0 [RUN_ID]" >&2
    exit 2
fi
kernel_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
pin="$kernel_dir/filtergraph.ptx.sha256"
read -r digest _ < "$pin"
stage=$(mktemp -d "$kernel_dir/.ptx.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT

gh run download "$@" --repo "${GH_REPO:-DarrylGamroth/filtergraph-rs}" \
    --name "filtergraph-ptx-$digest" --dir "$stage"
cd -- "$stage"
# The downloaded checksum is never the trust anchor.
for file in filtergraph.ptx filtergraph.ptx.sha256; do
    if [ ! -f "$file" ] || [ -L "$file" ]; then
        echo "Expected a regular $file in the PTX artifact" >&2
        exit 1
    fi
done
cmp "$pin" filtergraph.ptx.sha256
sha256sum --check "$pin"
mv -T -- filtergraph.ptx "$kernel_dir/filtergraph.ptx"
