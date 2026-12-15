# Confidence in a short factual answer

A single name can be easy for a model to say even when it is wrong. We tested whether token probabilities from the bundled Qwen3 4B Instruct 2507 can predict which of its short answers will match a reference.

## Try it

For selective use of the 4B model, try the [second opinion mode](review.md). The instructions below use the 4B model directly.

Run `BRAIN_BRIEF_FACTS=1 scripts/lab.sh`. For a terminal session start the [two local servers](../../README.md) and run `target/release/brain --brief-facts repl`. Try the following lines one at a time.

```text
Who is the author of Persuasion?
/self confidence
/self curiosity
```

After checking the answer, use `/grade correct` or `/grade wrong`. The [correction](token-confidence.md#learning-a-personal-correction) updates only the model and prompt that supplied the measured guess. A preference reward cannot teach the agent that a name was correct. Both histories survive a restart with the same state file. Earlier checkpoints start the new history at zero grades.

The [prompt](../../src/cortex/facts.rs) requests a name or short phrase and permits an abstention. The agent still uses its usual reasoning routes for requests like “Explain how...” and its usual conversational prompt for questions like “What is a telescope?”. The measured profile requires a short, direct knowledge question ending in a question mark, at most 100 characters, a single pass, no active adapter and the bundled local 4B endpoint. Self-initiated speech and orientation are excluded. A valid measurement requires the bytes of a complete constrained reply to [line up with the token scores](token-confidence.md#what-the-harness-measures). An abstention receives no probability of being right.

## Model

Let *m* be the minimum log probability of a token overlapping the answer and *u* the mean of those log probabilities. The geometric mean probability is *s* = exp(*u*). We predict a match with a logistic regression on three inputs.

* *m* reflects the least predictable part of the answer.
* *u* = log(*s*) measures predictability over the whole answer.
* −log(max(0.000001, 1 − *s*)) distinguishes very predictable answers while bounding the value for a probability of one.

The last two terms follow the shape used in [beta calibration by Kull, Silva Filho and Flach (2017)](https://proceedings.mlr.press/v54/kull17a.html). We added the minimum, computed the complement using `expm1` for stability and used a unit ridge penalty on each slope. The intercept has no penalty. The [fitter](../../examples/popqa/stats.rs) rejects a negative slope so that making a token more probable cannot lower the score. This is a statistical estimate for a particular prompt and population. Predictability alone cannot establish truth.

## Experiment

We followed the [PopQA sampling and scoring procedure](token-confidence.md#reproduce-the-comparison). We chose the brief prompt after a [96-question pilot](token-confidence.md#pilot-on-the-first-96-development-questions). Five-fold comparisons on the first 1,800 development examples informed the choice of predictors. We fixed the [coefficients](../../calibration/quiz.json) before collecting brief answers on the next 1,200 subjects after the 2,400 development subjects.

On the development set, 76 questions already contained an alias, 80 other turns lacked a usable likelihood, and 766 of the remaining turns were recognized abstentions. Of the 1,478 measured answers, 308 included a listed alias. This target can credit a sentence that includes the right name in the wrong role. The `compare` command also checks whether the entire reply matches an alias.

We required a lower Brier score than the smoothed development match rate and an AUROC above 0.70 on the reserved sample before enabling this option. Brier score averages the squared difference between the estimate and a 0 or 1 match. AUROC measures how often a correct guess outranks an incorrect one, with half credit for ties. The intervals treat the curve as fixed and the subjects as independent. Repeated topics can make those intervals too narrow.

## How well did the estimates predict matches?

The [reserved run](quiz-results.json) met both criteria. On the 780 scored answers, the three-input curve reduced Brier loss by **0.05336** relative to the development rate, with a paired 95% interval of 0.03925 to 0.06746. Its AUROC was 0.881, with a 95% interval of 0.851 to 0.910. The mean log probability by itself gave a slightly higher AUROC but less accurate probabilities on average.

| Forecast | Average estimate | Brier loss | AUROC |
| --- | ---: | ---: | ---: |
| Smoothed development rate | 20.9% | 0.15261 | 0.500 |
| Minimum log probability | 22.4% | 0.10844 | 0.864 |
| Mean log probability | 21.7% | 0.10409 | 0.884 |
| Three inputs | 21.8% | 0.09925 | 0.881 |

The model was overconfident on average. Only 146 of the 780 scored answers contained a listed name or phrase, a match rate of **18.7%**. Of the 1,200 reserved questions, 33 already included a listed answer, 41 further responses lacked a usable likelihood, and 346 more were recognized abstentions. Treating abstentions as missing from the probability study makes coverage especially important.

| Confidence | Matches | Average estimate | Observed match |
| --- | ---: | ---: | ---: |
| Doubtful | 33 / 567 | 9.0% | 5.8% |
| Tentative | 63 / 147 | 46.5% | 42.9% |
| Likely | 36 / 51 | 74.0% | 70.6% |
| Strong | 14 / 15 | 88.8% | 93.3% |

Only 15 scored answers reached the strongest band. In the fifth with the highest curiosity, 70 of 156 matched. An independent SciPy fit agreed with all four coefficients to within 0.000000001. A chronological replay with a grade after each forecast gave a Brier loss of 0.09890, a small change from 0.09925. That replay assumes feedback on every scored guess.

## Does asking for a short answer help?

We compared [brief and detailed replies](quiz-compare.json) from the same 4B model on the first 200 reserved subjects. Excluding nine questions that contained an accepted answer left 191 pairs. Both prompts produced a match on 22 questions. Only the detailed prompt matched on 11, and only the brief prompt matched on four.

| Outcome on the same 191 questions | Detailed | Brief |
| --- | ---: | ---: |
| Mentioned an accepted answer | 33 | 26 |
| Entire reply matched an accepted answer | 0 | 14 |
| Answered without a match | 151 | 106 |
| Recognized abstentions | 0 | 59 |
| Invalid replies | 7 | 0 |
| Mean words per valid reply | 47.1 | 8.8 |

The strict whole-reply match is a subset of mentions. It rewards concise answers. The broader test gives longer replies more opportunities to include the expected words. The brief prompt gave fewer matches overall, but reduced the number of unmatched guesses of 12 words or more from 148 to 28. Those counts measure the amount of unverified text. They cannot tell us whether every unmatched answer was false.

## Does it transfer to geography?

Using the same curve, we asked for the capital of each of the 193 UN members with one listed capital in the [country database](token-confidence.md#changing-the-subject). Seven questions already included the expected city. The [capital-city comparison](quiz-capitals.json) shows a large change in the direction of the error. The model matched **172 of 186** remaining cities (92.5%) while estimating only **57.2%** on average. Even 11 of the 17 doubtful answers matched. The tentative, likely and strong groups matched 98 of 104, 59 of 61 and 4 of 4, respectively.

AUROC fell to 0.722, with a 95% interval of 0.554 to 0.889. Brier loss was 0.20319, slightly worse than the minimum log probability alone. The paired difference in loss (minimum minus three inputs) was −0.00160, with a 95% interval of −0.01165 to 0.00844. We kept the original coefficients. In a separate replay, grading each answer immediately after its forecast reduced the loss to 0.07981. That improvement depends on a consistent supply of reliable feedback from the new topic.

## How repeatable is one forecast?

The main sample was collected in batches, with the coefficients held fixed. A server restart interrupted a separate geography run after 19 questions, so we discarded that partial run from the transfer results and started the full geography set again. This gave us a small repeatability check. After excluding one question that already contained the answer, all 18 repeated responses mentioned the expected city both times. The median absolute change in the estimate was 2.6 percentage points. The largest was 36.2 points and three estimates changed confidence band. The repeat does not isolate a cause. Individual scores can change even when a temperature-zero answer still matches.

## Reproduce

Follow the [PopQA download](token-confidence.md#reproduce-the-comparison) and [country list download](token-confidence.md#changing-the-subject) including the file checks. Run `scripts/model.sh deep` in a separate terminal. The collector uses a fresh agent for each question. It saves summary statistics and identifiers without storing the reply text. Timing, processor instructions and prompt caching may change generations.

```sh
cargo build --locked --release --example popqa
P=target/release/examples/popqa
D=.local/popqa
$P collect "$D/popQA.tsv" 0 2400 --profile quiz > "$D/quiz-dev.jsonl"
$P fit "$D/quiz-dev.jsonl"
$P collect "$D/popQA.tsv" 2400 1200 --profile quiz > "$D/quiz-test.jsonl"
$P evaluate "$D/quiz-dev.jsonl" "$D/quiz-test.jsonl"
$P capitals "$D/countries.json" --profile quiz > "$D/quiz-capitals.jsonl"
$P evaluate "$D/quiz-dev.jsonl" "$D/quiz-capitals.jsonl"
$P collect "$D/popQA.tsv" 2400 200 --profile detailed > "$D/detailed-200.jsonl"
head -n 200 "$D/quiz-test.jsonl" > "$D/quiz-200.jsonl"
$P compare "$D/detailed-200.jsonl" "$D/quiz-200.jsonl"
```
