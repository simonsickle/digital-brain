#!/usr/bin/env bash
# ImageNet feature backbone from timm. Apache 2.0, see docs/research/vision.md.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .local/vision
cd .local/vision
file=model.safetensors
sha=46d2c063b18125884c48937afa4c49e18128869e52e8db96df48bf0a4d7ff697
base=https://huggingface.co/timm/mobilenetv3_small_100.lamb_in1k/resolve/76b303ec28c466e9df37f4745dfb7aef20ab87ae
if ! echo "$sha  $file" | sha256sum --check --status 2>/dev/null; then
  temp=$(mktemp model.XXXXXXXX)
  trap 'rm -f -- "$temp"' EXIT
  curl --proto '=https' --proto-redir '=https' --fail --location --retry 3 "$base/$file" -o "$temp"
  echo "$sha  $temp" | sha256sum --check
  mv "$temp" "$file"
fi
