#!/usr/bin/env bash
# Assemble the three source trees and the diagnostics from an existing vLLM clone.
set -euo pipefail
checkout=$1
target=$2
phase=${3:-ranks}
case "$phase" in
    ranks|pd|unit|sync) ;;
    *) echo "Use ranks, pd, unit or sync" >&2; exit 2 ;;
esac
here=$(cd "$(dirname "$0")" && pwd -P)
base=76c386031f0301c2d2987a41ac2e3c5164ff8a46
candidate=1276dac3851a7f9eea3b41b7c4d762f0cb5f0dcd
draft=0d7014d3c750bff45f21f8c326b8c6685a21b380
if [[ "$phase" == sync ]]; then
    base=93130e87bd9222be2b12bf2eb02a369da1071a00
    candidate=fc7281eae5be4d8908140e527118ce4a4e85f95b
fi
mkdir "$target"
target=$(cd "$target" && pwd -P)
git -C "$checkout" archive --format=tar.gz --output="$target/upstream.tar.gz" "$base"
git -C "$checkout" diff --name-only "$base" "$candidate" > "$target/changed.txt"
git -C "$checkout" diff "$base" "$candidate" > "$target/change.patch"

# Use disposable indexes to apply the reference changes to exactly the same main.
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
pack() {
    local tree=$1 output=$2 paths_file=$3
    local paths=() path
    while IFS= read -r path; do paths+=("$path"); done < "$paths_file"
    git -C "$checkout" archive --format=tar.gz --output="$target/$output.tar.gz" "$tree" -- "${paths[@]}"
}
pack "$candidate" overlay "$target/changed.txt"
if [[ "$phase" == sync ]]; then
    cp "$here"/{pd.py,ranks.py,lifecycle.py,deferred.py} "$target/"
    cp "$here/../../experiments/stream_probe.py" "$target/"
    cp "$here/run-sync.sh" "$target/run.sh"
    cp "$here/manifest-sync.json" "$target/manifest.json"
    exit 0
fi
git -C "$checkout" diff "$draft^" "$draft" > "$target/draft.patch"
GIT_INDEX_FILE="$tmp/reference.index" git -C "$checkout" read-tree "$base"
GIT_INDEX_FILE="$tmp/reference.index" git -C "$checkout" apply --cached "$target/draft.patch"
reference=$(GIT_INDEX_FILE="$tmp/reference.index" git -C "$checkout" write-tree)
git -C "$checkout" diff --name-only "$base" "$reference" > "$tmp/reference.txt"
pack "$reference" draft "$tmp/reference.txt"

GIT_INDEX_FILE="$tmp/wide.index" git -C "$checkout" read-tree "$candidate"
GIT_INDEX_FILE="$tmp/wide.index" git -C "$checkout" apply --cached "$here/wide-sync.patch"
wide=$(GIT_INDEX_FILE="$tmp/wide.index" git -C "$checkout" write-tree)
offload=vllm/distributed/kv_transfer/kv_connector/v1/offloading
git -C "$checkout" archive --format=tar.gz --output="$target/wide-sync.tar.gz" "$wide" -- \
    "$offload/common.py" "$offload/scheduler/scheduler.py" "$offload/worker.py"
cp "$here"/{run.sh,manifest.json,pd.py,ranks.py,lifecycle.py,deferred.py,resume.py} "$target/"
cp "$here/../../experiments/stream_probe.py" "$target/"
if [[ "$phase" != ranks ]]; then
    sed '/^export HF_HUB_OFFLINE=1$/q' "$here/run.sh" > "$target/run.sh"
    cat "$here/$phase.sh" >> "$target/run.sh"
    sed "s/\"phase\": \"ranks\"/\"phase\": \"$phase\"/" "$here/manifest.json" > "$target/manifest.json"
fi
