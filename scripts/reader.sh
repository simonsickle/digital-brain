#!/usr/bin/env bash
# English extractive QA weights and vocabulary, distributed by deepset under CC BY 4.0.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .local/reader
cd .local/reader
base=https://huggingface.co/deepset/minilm-uncased-squad2/resolve/934656cdda79824eabf503ed56e15c01ddbdbe3f
fetch_reader_file() {
  local file=$1 sha=$2
  if ! echo "$sha  $file" | sha256sum --check --status 2>/dev/null; then
    curl --proto '=https' --proto-redir '=https' --fail --location --retry 3 "$base/$file" -o "$file.part"
    echo "$sha  $file.part" | sha256sum --check
    mv "$file.part" "$file"
  fi
}
fetch_reader_file config.json 688d980e03e028843d378fb3bf9919dc4b677b24e2a6ef37c97815d5c056151b
fetch_reader_file vocab.txt 07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3
fetch_reader_file model.safetensors 240478c7251d5e55be35feb47177054b960259b9328af662ea3cee87ce9755a6
