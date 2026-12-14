#!/usr/bin/env bash
# Run from the project root. Override BRAIN to use another local binary.
set -euo pipefail
exec "${BRAIN:-target/release/brain}" repl --script - <<'BRAIN'
:checkpoint start
:run 1
:begin
:link internal reflect 0.9
:diff
:replay
:abort
:restore start
:learn on
:run 3 15
:why
:links
:undo
:redo
BRAIN
