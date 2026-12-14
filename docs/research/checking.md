# Which guess should I check first?

Imagine two guesses. The first feels like a coin flip. The second seems a little more likely. This library usually has a source for the second kind of question and rarely helps with the first. It can be worth checking the second guess first.

The brain now learns from its own local searches. For comparable guesses, it weighs two estimates together.

* The chance that the current guess needs correction is `1 − confidence`.
* The estimated chance of finding support is `(supported + 1) / (attempted + 6)`. This starts with a Beta(1, 5) prior. About one in five development checks met the reader's support threshold.

It multiplies the two values to set a priority. This is a heuristic. It does not assume the product reliably predicts a correct answer. The library may be least useful exactly when the model has the most difficulty. A source can be wrong.

## What the agent can learn

Without any completed automatic library checks, the original [curiosity rule](confidence.md) chooses the first question. After that, when a calibrated, ungraded token estimate is in focus, other eligible token estimates can compete for that search. A partial lead, an unknown answer, a conflict or a correction keeps its ordinary priority if it wins the first selection. Explicit requests and fresh evidence still have precedence. The usual discount for previous attempts still applies. The pressure to act continues to depend on curiosity, competing needs and the configured gain.

The [availability record](../../src/research/availability.rs) groups questions by their first two normalized words. It stores two small counters in each of up to 128 hash buckets. Unrelated questions can collide or begin the same way. “Who wrote” is a coarse cue. It says little about the difficulty of a specific title. At 512 attempts in a bucket the counters halve before the next update. Each completed autonomous library check contributes one observation. Only a supported finding contributes a success. The agent cannot learn from a result it never requested, an interrupted check, a manual lookup or an unrelated conversation. These counts never train the correctness estimator.

The counters survive sleep and restart with the same collection. Clearing research or mounting a different one discards them. No filenames, question strings or answer strings enter the counters. Other parts of the notebook, such as open questions and citations, do retain text. In the lab, open **Self-awareness & research** and expand the unanswered questions. The next eligible question can show an earlier success count. In chat, try `/self curiosity`.

[Jiang et al.](https://arxiv.org/abs/2305.06983) use low-probability output tokens to trigger retrieval while generating a passage. [Jeong et al.](https://arxiv.org/abs/2403.14403) train a classifier to choose a retrieval strategy based on question complexity. Here a lightweight online record informs the order in which already issued answers are checked. It adds no language model calls.

## Replay with a limited budget

We aligned the [fast model's original guesses](token-confidence.md) with the [archive readings](archive.md) by subject, index and exclusion label. We excluded questions containing an alias, abstentions and guesses without a usable token likelihood or with a score of 85% or higher. This left 2,287 development and 1,145 reserved guesses. The fast model and reader were both calibrated on development data. The two sets have disjoint subjects.

The [replay](../../examples/popqa/budget.rs) simulates a queue of up to 12 questions, the live notebook's limit. Each policy receives the same ordered batches, selects one question at a time and has its own initially empty record. Unselected questions leave the queue at the end of each batch. The policy sees the confidence and question before choosing. After a check it learns whether an unambiguous extraction passed 80%. It never sees a correctness label. We use the original frozen archive predictions, before additional title, category and definition checks.

The primary outcome counts **new exact answers** with three checks per batch. The original fast reply must lack any accepted alias as a complete word sequence. The newly selected span must match an entire accepted alias after normalization. We also count a lost mention when the original contained an alias and the supported replacement contains none. These are evidence comparisons. A live lookup preserves the original answer for grading.

### Reserved subjects

| Policy | Checks | Supported | Exact | New exact answers | Lost mentions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Oldest first | 288 | 41 | 36 | 31 | 1 |
| Highest curiosity | 288 | 43 | 37 | 24 | 2 |
| Lowest confidence | 288 | 54 | 48 | 48 | 0 |
| Learned availability and error risk | 288 | 65 | 60 | **59** | 0 |

The learned rule recovered 35 more missed answers than curiosity alone and 11 more than starting with the lowest confidence. Five of its supported extractions missed the exact answer. Checking every one of the 1,145 guesses yielded 150 new exact answers. Three checks per batch recovered 39% of those at about 25% of the lookup count.

| Checks per batch | Oldest | Highest curiosity | Lowest confidence | Learned availability and error risk |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 12 | 8 | 17 | 20 |
| 3 | 31 | 24 | 48 | 59 |
| 6 | 76 | 62 | 88 | 91 |

These are counts of new exact answers. On 32 alternate orderings of the same reserved cases at three checks per batch the learned rule gained 5 to 37 over curiosity, averaging 24.9 more. This is an order sensitivity check on one sample. It does not supply 32 independent replications. In development at one check per batch, starting with the lowest confidence did better, 47 versus 39. Different question distributions, library contents and grades can change these results. We have not measured an increase in general intelligence or subjective experience.

### Reproduction

Collect the fast profile in [the token experiment](token-confidence.md) and the three-passage records in [the reader experiment](archive.md). The replay uses only those files and the original PopQA questions.

```sh
cargo build --release --locked --example popqa
P=target/release/examples/popqa
R=.local/popqa
$P budget "$R/popQA.tsv" "$R/development.jsonl" "$R/read-dev.jsonl"
$P budget "$R/popQA.tsv" "$R/evaluation.jsonl" "$R/read-test.jsonl"
cargo test --locked --test consult a_useful_library
```

See the [development](checking-development.json) and [reserved](checking-results.json) counts. The integration test compares two copies of the same brain with and without the learned history and checks what survives a restart.
