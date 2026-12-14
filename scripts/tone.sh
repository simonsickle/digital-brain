#!/usr/bin/env bash
# Fit the small, optional English tone observer from the pinned GoEmotions split.
# The test split is fetched only when evaluation is explicitly requested.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -n ${BRAIN:-} ]]; then
  binary=$BRAIN
elif [[ -x bin/brain ]]; then
  binary=bin/brain
else
  cargo build --locked --release --bin brain
  binary=target/release/brain
fi
folder=.local/tone
mkdir -p "$folder"
base=https://raw.githubusercontent.com/google-research/google-research/2adf640a14f11025ae5a9d0ec493b78530d276d3/goemotions/data
fetch_tone_split() {
  local file=$1 sha=$2
  if ! echo "$sha  $folder/$file" | sha256sum --check --status 2>/dev/null; then
    curl --proto '=https' --proto-redir '=https' --fail --location --retry 3 "$base/$file" -o "$folder/$file.part"
    echo "$sha  $folder/$file.part" | sha256sum --check
    mv "$folder/$file.part" "$folder/$file"
  fi
}
case ${1:-fit} in
  fit)
    fetch_tone_split train.tsv 1c254a142be5c00e80d819b9ae1bbd36d94b2eeb8f4b1271846508d57e57d9c5
    fetch_tone_split dev.tsv 575489c079c9de1097062a01738f998590d6b7ead66dd1c9fd1d2ba01fd8bc62
    output="$folder/listener.$$.part"
    "$binary" train-tone "$folder/train.tsv" "$folder/dev.tsv" "$output"
    mv "$output" "$folder/listener.bin"
    printf 'Use %s --tone-model %s/listener.bin repl\n' "$binary" "$folder"
    ;;
  score)
    fetch_tone_split test.tsv 0587b2dd8b27b97352adbfc3fb083d46005c8946657fdc2b1ca8b1cc7f1f8be4
    "$binary" --tone-model "$folder/listener.bin" score-tone "$folder/test.tsv"
    ;;
  *) echo "Usage: scripts/tone.sh [fit|score]" >&2; exit 2 ;;
esac
