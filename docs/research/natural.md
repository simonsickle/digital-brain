# How much can I trust the phrase I found?

An article retrieved by matching the subject's name gives the reader a useful clue. A word search might land on a sentence about an entirely different subject. We tested a separate confidence estimate for that second situation. It can change which phrase the agent selects and whether it even offers a guess.

## Try it

Install the [reader and library](archive.md#try-it). This example uses three training questions to demonstrate the thresholds. Each line requests a local search. The agent can offer the name Rachel Carson with a quotation, leave the water supply question open with a lead, and withhold a guess about the historical date.

```sh
target/release/brain --reader .local/reader --library .local/references/dbpedia.idx run < scripts/word-search.jsonl
```

## What the number means

The target is whether the **complete phrase** the reader selected matches one of the supplied answers, ignoring case and punctuation. It is enough to match any recorded interpretation of the question. The estimate does not resolve [what the speaker meant](intent.md) or determine whether the source is up to date.

Only certain short English questions enter this comparison. They have 8 to 24 words, start with *when*, *who*, *how*, *what*, *which* or *where*, and pass [the wording screen](../../src/research/intent.rs). The search reads the first three ranked historical abstracts. When any usable answer comes from a title match the agent keeps the [original estimator](archive.md) for **all** those passages. This avoids ranking two answers by forecasts from different populations. An incomplete passage cannot supply an answer.

With no matching title, the reader uses [76 weights](../../calibration/natural.json). The [model](../../src/research/library/natural.rs) adds the opening word and its interactions with the span margin, presence of digits, capital letters, length and advantage over a competing span to the original forty predictors. A year and a name have different implications after *when* and *who*. The estimator sees neither the answer list nor a question identifier. The same 30% and 80% thresholds govern which results count as leads and which can be offered with a citation.

## Evaluation design

We used the original questions in [AmbigNQ](https://arxiv.org/abs/2004.10645), without rewriting them to identify the intended sense. We trained on the 10,036 examples in the light training file. A question that already contains an accepted answer is excluded when fitting and scoring. The live agent lacks that information. Five-fold comparisons on training prefixes informed the choice of predictors. The final fit uses logistic regression with a unit ridge penalty except on the intercept.

We fixed the scoring rule and coefficients before extracting answer spans for the 2,002 development questions. The earlier [ambiguity study](intent.md) used these questions for a different target. The evaluator checks for shared identifiers and normalized questions between files. Our primary statistic compares the Brier loss of **the same spans**, averaged within each question and then across questions. The score of the selected answer is also useful but the selection itself can change. Intervals use the paired standard error by question, treating the fit as fixed. Precision intervals use Wilson's method.

The deployment criteria were a lower primary loss, more exact first choices, and at least ten answers at 80% or higher with at least 70% exact. Small numbers of endorsements give wide intervals. A shared topic may correlate errors across questions.

## Results with three passages

This comparison holds the number of passages fixed. The [follow-up experiment](prospects.md) tests when to check one or two more sources.

The [reserved run](natural-results.json) contained 2,002 questions. We excluded 37 with the answer in the question and 340 outside the wording screen. Of the remaining 1,625 questions, 47 had a usable span from a title match. That left 1,578 word searches and 4,734 spans. The training split supplied 23,364 spans from 7,789 such searches.

The mean Brier loss **fell by 0.01085** across comparable spans, with a paired 95% interval from 0.00823 to 0.01347. The new selection found an exact answer on 22 questions where the earlier method missed and lost 10 earlier matches. That is a net gain of 0.76 percentage points, with a paired interval from 0.06 to 1.46 points. An independent SciPy fit agreed with the Rust training forecasts to within 0.00000001.

| Measure | Original | Word search |
| --- | ---: | ---: |
| Exact first choices | 237 / 1,578 | 249 / 1,578 |
| Average first-choice estimate | 8.99% | 13.53% |
| Observed first-choice accuracy | 15.02% | 15.78% |
| First-choice Brier loss | 0.11592 | 0.09979 |
| Exact among estimates of at least 80% | No estimates | 14 / 15 |

The change met the deployment criteria. The reader still missed most questions, and only 0.95% reached the 80% cutoff. The 95% interval for accuracy in that small group spans 70.2% to 98.8%. Even when the reader selects a matching phrase, the live agent can ask for clarification or withhold a misleading interpretation.

## Transfer to the original archive benchmark

Only 11 of 1,167 non-echo [PopQA questions](archive.md#held-out-results) qualified for the new curve. Both methods selected 541 exact answers. Brier loss for the selected spans increased from 0.16993 to 0.17057. The new method endorsed one additional incorrect answer at the 80% cutoff, moving from 174/197 to 174/198 exact. These are [replayed readings](natural-transfer.json) with the same first three passages and the same check for competing names. The scores precede any further checks for the type of place or the meaning of the question.

## Reproduce

Install the [reader and library](archive.md#try-it) and follow the [checked AmbigNQ download](intent.md#reproduce). This run requires CPU time and no chat server. The intermediate files store predictors, indices and labels. The example checks the fitted weights against the shipped coefficients.

```sh
cargo build --release --locked --example popqa
P=target/release/examples/popqa
I=.local/references/dbpedia.idx
A=.local/ambig
T="$A/train_light.json"
E="$A/dev_light.json"
$P read-natural "$I" .local/reader "$T" 0 10036 > "$A/train.jsonl"
$P train-natural "$T" "$A/train.jsonl" > "$A/fit.json"
$P read-natural "$I" .local/reader "$E" 0 2002 > "$A/test.jsonl"
$P test-natural "$T" "$A/train.jsonl" "$E" "$A/test.jsonl"
```

To measure transfer on the previously evaluated [PopQA sample](archive.md#reproduce), keep the original 1,200 evaluation readings and run the following command.

```sh
$P transfer-natural .local/popqa/popQA.tsv .local/popqa/read-test.jsonl
```
