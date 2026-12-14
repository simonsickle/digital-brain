# Testing a decision in another order

A language model can prefer one answer label even when the text moves to another slot. [Pezeshkpour and Hruschka](https://arxiv.org/abs/2308.11483) study sensitivity to option order. [Zheng and colleagues](https://arxiv.org/abs/2309.03882) describe a cyclic permutation baseline in section 3.1. The agent borrows the cyclic design. It makes an adaptive decision about repeating a question and uses a geometric mean when it has all the log probabilities. This differs from the paper’s arithmetic mean and from its learned prior correction.

## Try a question

Use the local fast model and a running server. In chat or the REPL try the following.

```text
/pick Think carefully. Which word is a color? | silk | red | horse
/self confidence
```

For a machine-readable demonstration run `target/release/brain --llm run < scripts/choices.jsonl`. The response contains `audit.selection`. Use the reply for the final label and `votes` for the label chosen on each pass, mapped back to its original position. The first gap is in natural log units. It measures preference for the leading token. Only observed grades update the reliability estimate.

## Selection policy

1. Accept a standalone question with 2–6 distinct options labeled A onward or 1 onward, one option per line, and an explicit request for just the label. The parser rejects common interdependent choices such as “A and B” and “all of the above”. Other forms use the usual language route. A user can still write a dependency this small parser misses.
2. Keep the chosen action. The local model is asked to select one token under a grammar. The stem and option text are the entire task. The mood and body affect resources and the upper limit on effort. The fast model retains its enabled adapters. A live sensory interrupt still has priority. Described events inside an explicit exercise are treated as hypothetical.
3. When resources are at least 0.48 and the budget exceeds 80 tokens, review if the first log score gap is below 2.0, scores are incomplete, the agent is retrying, the relevant past grades are poor, or careful reasoning was explicitly requested. Otherwise stop after one presentation.
4. A review cycles each alternative through every position, then compares the sum of its log probabilities. Normalizing each row over the valid labels would subtract the same constant from every total. If any score is missing, use vote counts for the whole cycle. Retain the first selection when it ties for first. An interrupted review keeps the original answer and marks it unchecked.
5. Agreement and disagreement are recorded separately. One model voting repeatedly can be consistently wrong. The procedure does not establish an answer by proof. The self-report distinguishes the number of votes from earlier correctness grades.

The specialized path uses the loopback server's grammar and token scores. `--plain` and the fast model's `--full-context` use the conventional chat path. The [evaluation plan](protocol.md#sensitivity-to-option-position) fixes the sample, controls and metrics.

## Paired results

The first 100 ARC-Easy and first 100 ARC-Challenge validation questions ran on the same CPU host with one Qwen2.5-0.5B-Instruct Q4_K_M server. Each attempt used an independent brain process. The measured time includes process startup, inference and output. The model stayed in memory across questions. The [frozen comparison](protocol.md#sensitivity-to-option-position) used revisions `1f60ec7` and `cb36a50`.

| Metric | Easy, 100 questions | Challenge, 100 questions | Combined, 200 questions |
|---|---:|---:|---:|
| Correct label only, baseline | 25 | 25 | 50 |
| Correct label only, revised | 72 | 49 | 121 |
| Correct leading label, baseline | 66 | 42 | 108 |
| Correct leading label, revised | 72 | 49 | 121 |
| First selection correct, before rechecking | 69 | 43 | 112 |
| Rechecking fixed / spoiled | 7 / 4 | 14 / 8 | 21 / 12 |
| Median time, baseline → revised | 1,537 → 315 ms | 1,761 → 766 ms | 1,626 → 494 ms |
| 95th percentile, baseline → revised | 2,094 → 1,131 ms | 2,264 → 1,316 ms | 2,232 → 1,280 ms |

The largest change was complying with the requested format. The baseline returned just a label 111 times. The revised version did so 199 times. One question fell back to general conversation and stayed in the denominator. Neither arm had a runtime error. The revised agent issued 490 model requests versus 391 for the baseline. Most of the revised requests generated a single token. A higher request count can cost more on a remote service.

On the exact metric, 82 wrong answers became correct and 11 correct answers became wrong (two-sided paired sign test, p < 0.0001). Allowing extra text leaves 33 improvements and 20 regressions (p = 0.098). Reordering alone changed 21 wrong first selections to correct and 12 correct ones to wrong (p = 0.163). These data support a speed and format improvement on this sample. The direction of the underlying accuracy change still needs replication.

The 102 eligible questions answered on the first presentation yielded 76 correct. Of 97 rechecked cases, 16 were unanimous (10 correct) and 81 had disagreement (35 correct). Rechecking targeted uncertain decisions, so comparing these groups directly would select on difficulty. A small gap or a disagreement is a reason to seek independent evidence. The model can be confidently mistaken. [Full counts and hashes](arc-results.json) include split-level paired comparisons.

## Reproduction

Run `scripts/model.sh` in another terminal. The following commands build the two revisions in a fresh temporary directory and run the scorer. Use the pinned dataset revision in the protocol if the public data service has changed. Compare response hashes with the results file.

```bash
work=$(mktemp -d)
for ref in 1f60ec7 cb36a50
do
  mkdir "$work/$ref"
  git archive "$ref" | tar -xf - -C "$work/$ref"
  cargo build --release --locked --manifest-path "$work/$ref/Cargo.toml"
done
cargo build --release --locked --example choices --manifest-path "$work/cb36a50/Cargo.toml"
for split in Easy Challenge
do
  curl -fsSL "https://datasets-server.huggingface.co/rows?dataset=allenai%2Fai2_arc&config=ARC-${split}&split=validation&offset=0&length=100" -o "$work/$split.json"
  "$work/cb36a50/target/release/examples/choices" \
    --before "$work/1f60ec7/target/release/brain" \
    --after "$work/cb36a50/target/release/brain" \
    --data "$work/$split.json" --count 100 > "$work/$split-run.jsonl"
done
```

## Asking a second model

With both local servers running, try `target/release/brain --cascade --plastic repl`. Enter `/pick Which word is a color? | silk | red | horse`, then `/self confidence`. To inspect the two decisions together, enter `{"op":"self_report","aspect":"confidence"}` and look under `attempt.selection`.

`--cascade` enables the usual dual-model behavior and adds one shortcut for eligible option questions. With sufficient energy and control the fast model tries one token. If the winning label is ahead of every other label by at least 3 natural log units, the agent keeps it. Otherwise the larger model sees the original question and can check alternative orders. The fast label never becomes a vote in the larger model’s review. This keeps the second opinion independent of the first answer. An explicit “think carefully”, a retry or a weak grade history goes directly to the ordinary deliberation policy. A request for a quick answer or an inadequate budget still limits work.

The final model’s votes and gap stay in `selection`. The preliminary label, gap and outcome appear in `selection.screen`. A large gap describes a model's preference. It does not measure the probability of being correct.

| Screen resolution | Meaning |
| --- | --- |
| `accepted` | A single fast decision cleared the threshold |
| `escalated` | The larger model evaluated the question afresh |
| `fast_unavailable` | The small model failed to deliver a usable label. The larger model answered. |
| `deep_unavailable` | The larger check failed. A valid preliminary answer survived, marked as fallback evidence. |

Missing option scores cannot qualify for early exit. The policy requires local constrained responses. A non-local fast endpoint, `--plain` and `--full-context` are incompatible with `--cascade`. If you only use `--llm` or `--deep`, the existing routes are unchanged.

[FrugalGPT](https://arxiv.org/abs/2305.05176) studies model cascades. [RouteLLM](https://arxiv.org/abs/2406.18665) studies routing learned from preference data. Here the policy is a small deterministic rule with a skill check. It is tested using [a separate evaluation protocol](protocol.md#when-to-ask-the-larger-model).

### Reproduce the three-way comparison

Use a fresh terminal per model. Disable llama.cpp's prompt cache in both. This prevents processing the same question with several policies from making the last one unusually fast.

```sh
LLAMA_ARG_CACHE_PROMPT=0 scripts/model.sh fast
LLAMA_ARG_CACHE_PROMPT=0 scripts/model.sh deep
```

Once both are ready, run these commands from the repository root. Each output line records all three decisions, the arm order and exact-match scores. Reference labels never enter the agent's input.

```sh
cargo build --release --locked --bin brain --example choices
for part in Easy Challenge; do
  curl -fSs "https://datasets-server.huggingface.co/rows?dataset=allenai%2Fai2_arc&config=ARC-$part&split=validation&offset=100&length=100" -o ".local/$part.json"
  target/release/examples/choices --compare-policies --after target/release/brain \
    --data ".local/$part.json" > ".local/$part.jsonl"
done
```

The report accepts one or more result files in the order you supply them.

```sh
cargo run --release --locked --example choice_report -- .local/Easy.jsonl .local/Challenge.jsonl
```

## Results on the next 200 questions

I ran the [frozen policies](protocol.md#when-to-ask-the-larger-model) from [ce89244](https://github.com/simonsickle/digital-brain/commit/ce89244) on validation rows 100–199 from each split. The larger model was worth waiting for when accuracy mattered. The shortcut saved 91.054 seconds across 200 decisions while missing 16 answers that the usual dual-model router got right. That is a 20.9% reduction in total waiting time and an eight percentage point loss in accuracy.

| Policy | Easy /100 | Challenge /100 | Total /200 | Model calls | Questions sent to 4B | 4B calls | Median ms | Mean ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast 0.5B | 72 | 53 | 125 | 473 | 0 | 0 | 471 | 865.1 | 1,953 |
| `--cascade` | 89 | 87 | 176 | 327 | 121 | 127 | 1,993.5 | 1,725.2 | 3,647 |
| `--deep` | 98 | 94 | 192 | 206 | 196 | 202 | 2,046.5 | 2,180.5 | 3,290 |

The cascade gained 52 correct answers and lost one against fast alone (paired two-sided exact binomial p = 1.20 × 10⁻¹⁴). Against the dual router it gained zero and lost 16 (p = 0.0000305). On the 75 early exits the fast answer was wrong 16 times, including seven of 26 exits on Challenge. The 4B model got all 75 right. The more difficult split also illustrates the latency risk. On Challenge the cascade median was 2,198.5 ms compared with 2,142 ms for the ordinary dual route. Asking two models in sequence can cost more than asking one.

Four questions took the ordinary fast path under all three policies. On the other 196 questions the screened label always agreed with the first fast pass. In all 121 escalations the independent 4B result agreed with the ordinary dual result. All 600 responses had valid labels. There were no transport failures or interrupted reviews. After subtracting a three-question startup check, server logs showed 677 fast and 329 larger evaluations, exactly matching the report. These are single runs on a shared CPU with prompt reuse disabled. A public dataset can overlap model training. The result informs this particular routing choice on short science questions.

[Full results](cascade-results.json) list Easy first, then Challenge. The two raw JSONL files contain measured times and will vary between machines. Their run-specific SHA-256 digests were `9588462419607f3cb5938e0e68885d4e38781b20d51be575acd01127b8aaeb3d` and `7a20ccdc1a3e57dfef2cb75e0ead5f0a2aab1044ad57da093ca6ef1320cedf6b`. The release executable was `8c4c4e8e003cafa917e89ec4d6ee98099ff1be135444cb95ea0d164d8a5b1a4c`.
