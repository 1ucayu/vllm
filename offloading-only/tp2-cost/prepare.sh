#!/usr/bin/env bash
# Make the same two source trees without modifying the checkout.
set -euo pipefail
checkout=${1:?vLLM checkout}
dest=${2:?new bundle directory}
here=$(cd "$(dirname "$0")" && pwd -P)
base=3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373
candidate=8c0848cdc41fc559f272e1e1452d6e9f60911cec
[[ $(git -C "$checkout" rev-parse "$candidate^2") == "$base" ]]
mkdir "$dest"
dest=$(cd "$dest" && pwd -P)
git -C "$checkout" archive --format=tar.gz --output="$dest/upstream.tar.gz" "$base"
git -C "$checkout" diff --name-only "$base" "$candidate" > "$dest/changed.txt"
git -C "$checkout" diff "$base" "$candidate" > "$dest/change.patch"
files=()
while IFS= read -r file; do
    files+=("$file")
done < "$dest/changed.txt"
git -C "$checkout" archive --format=tar.gz --output="$dest/overlay.tar.gz" "$candidate" -- "${files[@]}"
cp "$here"/{run.sh,tp_cost.py,manifest.json} "$dest/"
cp "$here"/../experiments/{pd.py,ranks.py} "$dest/"
