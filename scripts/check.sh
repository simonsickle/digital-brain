#!/usr/bin/env bash
# Checks for the source distribution. No language model or personal state required.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo fmt --all -- --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --locked
cargo test --locked --example score --example calibrate --example extract --example choices --example choice_report --example operations --example hops --example biographies --example attribution --example popqa --example visual --example catalog
cargo build --release --locked
