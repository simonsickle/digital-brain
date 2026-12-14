#!/usr/bin/env bash
# Linux x86-64. Download once, verify before execution, bind only to loopback.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x bin/brain ]]; then cargo build --release --locked; fi

mkdir -p .local
cd .local
fetch() {
  if ! echo "$2  $1" | sha256sum --check --status 2>/dev/null; then
    curl --fail --location --retry 3 "$3" -o "$1.part"
    echo "$2  $1.part" | sha256sum --check
    mv "$1.part" "$1"
  fi
}
if [[ ${1:-fast} == deep ]]; then
  fetch deep.gguf 3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597 https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/a06e946bb6b655725eafa393f4a9745d460374c9/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
else
  if [[ -x ../bin/brain ]]; then ../bin/brain adapters adapters; else ../target/release/brain adapters adapters; fi
  fetch qwen.gguf 74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf
fi
fetch llama.tar.gz 9dfd06783e12d2d03db426fa77497f380acea847b8b3ce1c24b9d6b11b401e9b https://github.com/ggml-org/llama.cpp/releases/download/b13171/llama-b13171-bin-ubuntu-x64.tar.gz
if [[ ! -x runtime/llama-server ]]; then
  mkdir -p runtime
  tar xzf llama.tar.gz -C runtime --strip-components=1
fi
export LD_LIBRARY_PATH="$PWD/runtime:${LD_LIBRARY_PATH:-}"
if [[ ${1:-fast} == deep ]]; then
  exec runtime/llama-server -m deep.gguf -a deep -t 4 -fa on -c 8192 -np 1 --cache-ram 256 --host 127.0.0.1 --port "${BRAIN_PORT:-8101}"
fi
adapters=$(printf '%s:0\n' adapters/action-{0..12}.gguf | paste -sd,)
exec runtime/llama-server --lora-scaled "$adapters" -m qwen.gguf -a qwen -fa on -t 4 -c 4096 -np 1 --cache-ram 256 --host 127.0.0.1 --port "${BRAIN_PORT:-8099}"
