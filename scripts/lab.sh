#!/usr/bin/env bash
# Start the local stack. Only stop processes launched by this script.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-dual}
if [[ ${BRAIN_BRIEF_FACTS:-0} == 1 && ${BRAIN_REVIEW_FACTS:-0} == 1 ]]; then
  echo 'Choose either BRAIN_BRIEF_FACTS=1 or BRAIN_REVIEW_FACTS=1.' >&2
  exit 2
fi
if [[ ( ${BRAIN_BRIEF_FACTS:-0} == 1 || ${BRAIN_REVIEW_FACTS:-0} == 1 ) && $mode != dual ]]; then
  echo 'Factual answer modes require both models. Run scripts/lab.sh without an argument.' >&2
  exit 2
fi
case "$mode" in dual|fast|offline) ;; *) echo 'usage: scripts/lab.sh [dual|fast|offline]' >&2; exit 2;; esac
mkdir -p .local
if [[ -x bin/brain ]]; then brain=bin/brain; else cargo build --release --locked; brain=target/release/brain; fi
children=()
cleanup() {
  for pid in "${children[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT
trap 'exit 130' INT TERM
unset BRAIN_API_KEY BRAIN_ENDPOINT BRAIN_MODEL BRAIN_PORT
ready() { curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:$1/health" 2>/dev/null | grep -q '"ok"'; }
start_model() {
  local name=$1 port=$2 pid
  if ready "$port"; then
    curl --noproxy '*' -fsS "http://127.0.0.1:$port/v1/models" | grep -q "\"$3\"" || { echo "Unexpected model on $port" >&2; exit 1; }
    return
  fi
  echo "Preparing $name model. See .local/$name.log for progress."
  scripts/model.sh "$name" >".local/$name.log" 2>&1 &
  pid=$!
  children+=("$pid")
  until ready "$port"; do
    kill -0 "$pid" 2>/dev/null || { tail -12 ".local/$name.log" >&2; exit 1; }
    sleep 1
  done
}
args=()
if [[ -n ${BRAIN_LIBRARY:-} ]]; then args+=(--library "$BRAIN_LIBRARY"); fi
if [[ ${BRAIN_VISION:-0} == 1 ]]; then
  scripts/vision.sh
  args+=(--vision .local/vision)
fi
if [[ -n ${BRAIN_TONE_MODEL:-} ]]; then args+=(--tone-model "$BRAIN_TONE_MODEL"); fi
if [[ ${BRAIN_READER:-$mode} != offline && ${BRAIN_READER:-1} != 0 ]]; then
  scripts/reader.sh
  args+=(--reader .local/reader)
fi
if [[ ${BRAIN_WEB:-0} == 1 ]]; then args+=(--web); fi
if [[ $mode != offline ]]; then
  start_model fast 8099 qwen
  args+=(--llm --plastic)
fi
if [[ $mode == dual ]]; then
  start_model deep 8101 deep
  args+=(--deep)
  if [[ ${BRAIN_BRIEF_FACTS:-0} == 1 ]]; then args+=(--brief-facts); fi
  if [[ ${BRAIN_REVIEW_FACTS:-0} == 1 ]]; then args+=(--review-facts); fi
fi
"$brain" "${args[@]}" --state "${BRAIN_STATE:-.local/lab.brain}" serve --port "${LAB_PORT:-3030}" &
pid=$!
children+=("$pid")
wait "$pid"
