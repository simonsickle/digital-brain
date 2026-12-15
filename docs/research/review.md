# When should the agent ask for a second opinion?

Run `BRAIN_REVIEW_FACTS=1 scripts/lab.sh` or start both local model servers and use `target/release/brain --review-facts repl`. Try “Who is the author of Persuasion?” followed by “How sure are you?”. The agent reports whether it kept the first guess or changed its mind. A reference lookup is still useful. Two models can share an error.

## Decision

On a short, direct factual question, the [fast model](token-confidence.md) answers first. Let *p* be its estimate of matching an accepted answer. The [decision rule](../../src/confidence/review.rs) allows one additional call when *p* is below 65% and the [curiosity signal](confidence.md) 4*p*(1 − *p*) reaches 0.50. This targets uncertain guesses where the fast model has some prospect of being right. An abstention or missing measurement cannot trigger a call. Very low scores can motivate looking for a source through other routes.

The [4B model](quiz.md) gets the original context without the first answer. The agent chooses the second guess only when its measured score reaches 30% and exceeds the first score. A tie, an abstention, an invalid proposal or a failed second call leaves the original guess in place. The agent retains the chosen forecast unchanged. This is still an unchecked answer.

The JSON field `turn.audit.fact_review` records the available estimates and the decision. A skipped check counts as one call in all. A failed check counts as two. Only the chosen answer can affect memory and only its model can learn from `/grade`. The [tests](../../tests/review.rs) check this across delayed replies, restarts and inconsistent records.

Review is optional and requires the two bundled local profiles. `--brief-facts` bypasses screening and asks the larger model directly. Choose one of the two modes. The [router](../../src/reason.rs) keeps the fast model alone for a request with an 80-token budget, including a request for a quick answer. Exact solutions, multiple-choice questions and multi-pass reasoning keep their own procedures. A nonzero action adapter changes the fast model's distribution and disables this comparison. The larger model runs without that adapter.

## Paired evaluation

We chose the rule on 2,400 development subjects. We fixed the two curves, the decision rule and the tests below before collecting brief answers for the reserved 1,200 subjects. The earlier [fast model evaluation](token-confidence.md#results-on-1200-held-out-questions) already used those subjects. This comparison and the [brief answer study](quiz.md) share data.

We paired independently generated replies by dataset, position, subject and whether the question contains an accepted answer. We excluded questions containing an accepted answer and kept every other pair, including failed generations and abstentions. A match means the reply mentions a listed answer as a sequence of whole words. Unscored replies still contribute to total matches. The Brier scores and confidence levels use only measured guesses. We replayed the policy without any feedback, memory from earlier questions or reference material.

We compared the gain over the fast model against two other ways to spend model calls. One checks the same number of measured guesses in a fixed shuffled order determined by index alone. The other checks all measured guesses. Checking every answer can replace a correct guess with an incorrect one. The shuffle is one allocation, so differences from that comparison are descriptive. The paired interval uses the standard error of the −1, 0 or +1 change for each question, treating subjects as independent and the curves as fixed.

As a separate diagnostic, we computed the expected number of matches and the standard deviation across **all** ways of choosing that many measured guesses uniformly without replacement. Let *N* be the number of measured first guesses and *k* the check budget. Let *d* be the change in correctness if a particular second answer were available. The expected gain is *k* times the mean of *d*. Its variance is *k* × (*N* − *k*) times the sample variance of *d* divided by *N*. The [test](../../examples/popqa/review.rs) compares the calculation with exhaustive enumeration on small datasets. This variation comes only from moving the same calls between the same questions. It leaves out uncertainty from the choice of questions and from model generation.

To offer the mode we required a gain in total matches, no decrease in matches at 65% confidence or above, checks on fewer than 35% of questions, and an increase in Brier loss of at most 0.01. We also compared capital-city answers without changing the rule. We count requests rather than elapsed time. Token lengths, prompt caching and the chosen device affect time per request.

Some questions in the primary comparison do not accept the brief prompt. A separate calculation reconstructs the prompt for each question and restricts the comparison to eligible forms. It retains questions that received a valid prompt but an unusable answer. Neither comparison includes every routing decision in live conversation.

## What changed?

On the [development sample](review-development.json), selective checks increased the number of matches from 279 to 310 across 2,324 non-echo questions. The [reserved comparison](review-evaluation.json) included 1,167 such questions after removing 33 echoes.

| Policy on the reserved sample | Extra calls | Switched | Matches | Matches at 65% or higher | Brier loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fast model alone | 0 | 0 | 127 | 15 / 15 | 0.07412 |
| Curiosity rule | 260 | 79 | 142 | 39 / 48 | 0.07198 |
| One shuffled allocation | 260 | 42 | 139 | 22 / 25 | 0.07444 |
| Check every measured guess | 1,145 | 193 | 175 | 57 / 73 | 0.08284 |

The policy met the criteria for offering it as an option. It used an extra call on 22.3% of questions. Of those 260 calls, 177 yielded a measured alternative. The agent accepted 79 alternatives, of which 48 matched. It corrected 18 misses and spoiled 3 matches. The gain was **1.29 percentage points** over the fast model, with a paired 95% interval of 0.52 to 2.05 points.

There are two important costs. Overall matches remained low at 142 of 1,167, and the number of mistakes at 65% confidence or above increased from zero to nine. Asking the larger model on every measured guess produced more matches, used over four times as many calls and increased Brier loss. A second model can be persuasive and wrong.

For comparison, taking the 4B model's replies alone gave **148 matches on those same 1,167 questions**. This counts every row with `matched` true and `echo` false in `quiz-test.jsonl`, including two matches with no usable word probabilities. The [4B confidence study](quiz.md#how-well-did-the-estimates-predict-matches) scores the other 146 matches among its 780 measured answers.

Selective review used fewer 4B calls and returned many more guesses. On the 346 questions where the larger model abstained with a measurable response, the fast model gave 337 measured answers. Just 31 of those 337 matched. A willingness to guess carries a cost.

The same number of randomly allocated calls would give an average of 137.9 matches with a standard deviation of 3.2, conditional on these fixed replies. The 142 observed matches give limited evidence that this rule selects better questions than other allocations of the same budget. Restricting the comparison to the 1,127 non-echo questions that passed the prompt screen removed one check and left the 18 gains and 3 losses unchanged.

## Does the same rule work for capital cities?

In the [capital-city replay](review-capital.json), the agent sought a second opinion on **75 of 186** questions (40.3%). This exceeds the 35% budget we set for the PopQA evaluation. The number of calls depends on the questions asked. The agent changed 43 answers, gaining 12 matches and losing none. Its total rose from 149 to 161, a gain of 6.45 percentage points with a paired 95% interval of 2.91 to 9.99 points. The Brier loss fell from 0.15023 to 0.13501. Among answers with at least 65% confidence, 118 of 122 matched after review, compared with 94 of 97 before.

The shuffled allocation achieved 159 matches with the same budget. Checking all 186 guesses gave 168 matches. Asking the [larger model directly](quiz.md#does-it-transfer-to-geography) yielded 172. On this topic the extra decision to keep or replace a guess can cost accuracy even when both models are available.

## Can a reflex interrupt a review?

The [stream test](../../tests/review.rs) starts a fresh `brain --review-facts stream` process and asks who wrote *Persuasion*. Once the local action arrives, the client sends 1,000 simulated heat signals with pain set to 1. It waits for the local action after each signal. The stopwatch runs from writing a stimulus to parsing its withdrawal event over the process pipes. Each timing includes communication and scheduling. The test also checks that the initial answer used both models.

In five runs, all 5,000 withdrawals arrived before their respective reviewed answers. Across the runs, 26 withdrawals took over 1 ms. The longest took 8.72 ms. Each run skipped 998 requests for speech when the two waiting slots filled. The reflexes and local actions still ran. A client that needs every utterance must pace its inputs and check for `speech` events marked `skipped`.

| Run | Median withdrawal | 99th percentile | Longest | Over 1 ms | Reviewed answer |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 23.9 µs | 193 µs | 7.08 ms | 8 | 1.90 s |
| 2 | 20.1 µs | 192 µs | 3.71 ms | 4 | 2.31 s |
| 3 | 26.0 µs | 256 µs | 8.72 ms | 5 | 1.80 s |
| 4 | 16.4 µs | 278 µs | 5.92 ms | 5 | 1.87 s |
| 5 | 20.0 µs | 150 µs | 4.07 ms | 4 | 2.08 s |

These are measurements on a shared Linux x86-64 host with a four-CPU quota, using Rust 1.100.1 release builds and the two local models. The 4B server used `--poll 0 --poll-batch 0`. Both servers were warm. The measurements exclude physical sensors, a browser and mechanical motion. This test checks ordering and completeness. It imposes no real-time deadline.

## Reproduce

Keep the measurements from the [fast](token-confidence.md#reproduce-the-comparison) and [brief](quiz.md#reproduce) evaluations, including both capital-city files. The replay uses the packaged coefficients. No inference server is required for these commands.

```sh
cargo build --locked --release --example popqa
P=target/release/examples/popqa
D=.local/popqa
$P compare-review "$D/development.jsonl" "$D/quiz-dev.jsonl" --questions "$D/popQA.tsv"
$P compare-review "$D/evaluation.jsonl" "$D/quiz-test.jsonl" --questions "$D/popQA.tsv"
$P compare-review "$D/capitals.jsonl" "$D/quiz-capitals.jsonl"
```

To try a live decision and measure interruptions with both servers running, use the following commands. The first includes the initial burst.

```sh
cargo test --release --locked --test review -- --ignored --test-threads=1 --nocapture
for run in 2 3 4 5; do
  cargo test --release --locked --test review speech_backpressure_preserves_each_withdrawal -- --ignored --exact --test-threads=1 --nocapture
done
```
