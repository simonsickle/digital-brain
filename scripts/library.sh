#!/usr/bin/env bash
# Optional English abstracts from the BEIR DBpedia-Entity release.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
dir=.local/references
archive=$dir/dbpedia-entity.zip
expected=e4c13080b5399a19e02b04c908c485f8997ac9e265a06ef5f9f28c3f1134c472
index=$dir/dbpedia.idx
if [[ -f "$index" ]]; then
  printf 'Using existing %s\n' "$index"
  exit 0
fi
if [[ -x bin/brain ]]; then
  brain=bin/brain
else
  cargo build --release --locked --bin brain
  brain=target/release/brain
fi
command -v unzip >/dev/null
mkdir -p "$dir"
work=$(mktemp -d "$dir/.install-XXXXXXXX")
trap 'rm -f -- "$work"/{archive.zip,reference.idx,stats.json}; rmdir "$work"' EXIT
if [[ ! -f "$archive" ]]; then
  curl --proto '=https' --proto-redir '=https' --fail --location --retry 3 \
    https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/dbpedia-entity.zip \
    -o "$work/archive.zip"
  echo "$expected  $work/archive.zip" | sha256sum --check
  ln "$work/archive.zip" "$archive"
fi
echo "$expected  $archive" | sha256sum --check
printf 'Indexing DBpedia-Entity from BEIR. Allow several minutes and 3 GB free disk.\n'
unzip -p "$archive" dbpedia-entity/corpus.jsonl | \
  "$brain" index --dbpedia "$work/reference.idx" > "$work/stats.json"
cat "$work/stats.json"
grep -Eq '"entries"[[:space:]]*:[[:space:]]*4635921,' "$work/stats.json"
ln "$work/reference.idx" "$index"
printf 'Installed %s\n' "$index"
