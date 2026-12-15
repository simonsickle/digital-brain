# Is another passage worth reading?

The reader can come away from three sources with the feeling that it has missed something. A fourth or fifth source costs time and might also displace a correct answer. We tested a rule that considers both the uncertainty of the first guess and the likely value of unread material.

## Decision

The [first three passages](natural.md) are identical in both conditions. The reader only considers extra work on an eligible English question when every article in the pool came from word search, it has a complete first guess, and its score is below 80%. A name lookup or a choice among titles keeps its original budget.

Let *p* be the best initial span score. For each unread article, a [second estimator](../../src/research/library/prospects.rs) predicts *m*, the chance that the text contains a complete sequence of words matching an accepted answer. Read up to two additional articles with `(1 − p) × m ≥ 0.15`, taking higher scores first. A tie keeps retrieval order. Both choices use the initial *p*. Then recompute the span scores on the whole set, including any new evidence for or against the first guess. No extra confidence is awarded merely for spending more time.

The product is a priority rule. A mention may refer to the wrong person, or it may answer a different question. A reader can also miss a relevant phrase in a promising article.

## Experiment

We fit [35 coefficients](../../calibration/prospects.json) using 77,420 articles from 7,742 training questions in the [AmbigNQ light data](intent.md#reproduce). The labels were available only to the training procedure and evaluator. In 5,368 articles at least one supplied answer appeared. Features include overlap between the question and title, contiguous runs of shared words, the original ranker score, dates, capitalization and the opening word of the question. The estimator uses logistic regression with a unit ridge penalty except on its intercept.

We chose the cutoff on a prefix of 4,000 training examples. Those exploratory runs used out-of-fold predictions for spans and a mention model fitted on the entire training set. The two fitted models and the rule were fixed before answering the reserved questions.

The comparison uses the **same** 2,002 reserved questions as the [span experiment](natural.md). These two experiments share observations. A lead is any score at or above 30%, including answers scoring at least 80%. We compare the change in the fraction of questions with an exact lead. Each question contributes +1, 0 or −1. We report a paired normal interval using the standard error across questions. Correlated topics or repeated sources can narrow that interval artificially.

We required a positive lower 95% bound, a gain in exact top selections, no decrease in the number of exact answers at 80% or above, and at most 400 additional reader calls. The 80% cutoff is unchanged. Selection from a larger pool can change the calibration of a score, so we also report the outcomes for new or replaced answers separately. The experiment counts reader calls. It does not measure the cost of scoring the unread articles or the full latency of a conversation.

## What the extra reading found

The [paired results](prospects-results.json) include 1,578 word searches with comparable answers. The agent looked beyond the first three passages on 185 questions. It spent 246 extra reader passes on top of 4,734 initial passes, an increase of 5.2%.

| Which estimate counts? | Exact before | Exact after | Gained | Lost |
| --- | ---: | ---: | ---: | ---: |
| First choice at any score | 249 / 1,578 | 267 / 1,578 | 20 | 2 |
| At least 30% | 112 / 209 | 123 / 225 | 12 | 1 |
| At least 80% | 14 / 15 | 15 / 16 | 1 | 0 |

Each denominator in the table counts guesses that cleared that row's threshold. The main comparison uses **all 1,578 questions**. The fraction with an exact lead rose by 0.70 percentage points, with a paired 95% interval of 0.25 to 1.14 points. This met the deployment criteria. The number of incorrect leads also grew from 97 to 102.

Of 19 leads that were new or changed passages, 13 were exact, compared with a mean forecast of 48.8%. The small sample leaves substantial uncertainty about how well the original score transfers. Just one additional answer cleared 80%. We kept the threshold for offering an answer in place.

## Transfer check

We also tried the rule on the 1,200 [PopQA evaluation questions](archive.md#held-out-results). Only 11 non-echo questions used the word-search score. The [transfer run](prospects-transfer.json) read one additional passage. It recovered one exact lead and left the one erroneous high-confidence answer unchanged. This sample is too small to characterize performance on other question types.

## Try it

With the [local collection installed](archive.md#try-it), start `target/release/brain --reader .local/reader --library .local/references/dbpedia.idx repl`. These two training questions illustrate different reading budgets.

```text
/research Who won the title of miss world 2000?
/self confidence
/research What year did apollo 11 land on the moon?
/self confidence
```

The reader found Priyanka Chopra in a fourth article and 1969 after checking five articles. Both remained tentative. The [integration test](../../tests/prospects.rs) checks the initial retrieval order, the source quote, the reading count and the forecast saved by the agent.

## Reproduce

Prepare the [data and local models](natural.md#reproduce). The commands below do not need any chat server. The first command refits the mention model for comparison with the shipped file. The second uses both shipped fits and rejects overlaps between the two sets of questions.

```sh
cargo build --locked --release --example popqa
P=target/release/examples/popqa
I=.local/references/dbpedia.idx
A=.local/ambig
$P train-prospects "$I" "$A/train_light.json" > "$A/mentions.json"
$P test-prospects "$I" .local/reader "$A/train_light.json" "$A/dev_light.json"
cargo test --locked --release --test prospects -- --ignored --test-threads=1
```

For the transfer check, download [the pinned PopQA file](token-confidence.md#reproduce-the-comparison). The training data and coefficients stay fixed.

```sh
$P test-prospects "$I" .local/reader "$A/train_light.json" .local/popqa/popQA.tsv --popqa 2400 1200
```
