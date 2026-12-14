# What did the speaker mean?

A good answer to one interpretation can still miss the point. The brain estimates how often a reader might see **more than one valid interpretation** of an English fact question. It estimates the chance that its own answer is correct separately.

## Try a conversation

Start a fresh session with `cargo run --release --locked -- chat`. Leave the language model and library off for this example.

```text
When does the new episode of the harbor series come out?
/self confidence
/self curiosity
/think
Episode 3
/self confidence
```

The first question scores about 79% for ambiguity from wording alone and 83% with the optional MiniLM reader. The agent has no release date. When it chooses to reflect it can ask which season or episode you meant. After that request, “Episode 3” specifies **When does episode 3 of the harbor series come out?** The agent keeps the words you typed in episodic memory. It can look up the revised question in an attached library. With no evidence it can still be unsure.

You can also restate the question, for example `I meant, When did the harbor series first air on television?`. Use a complete, related question. The shortcut for numbers recognizes an explicit `episode N` or `season N` where there is a matching slot. A bare number could be a proposed answer. The shortcut only applies to the next anonymous utterance within 30 simulated minutes of the request. Clearing the question, switching speakers or discussing something else breaks the link. Neither form gives a correctness grade or grants a public lookup.

The program can ask once about an unresolved, ungraded question. An urgent need, a more useful local search or a competing action can take precedence. A real collision between two article names has its own [title selection](archive.md). Only an actual lookup can offer specific article choices. Ambiguity by itself has no effect on the confidence assigned to an answer, the reward signal from a grade or the size of a language model's prompt.

### How it changes interest

The last answer keeps its own curiosity signal. A useful clarification can separately raise interest in the question to the estimated probability of ambiguity. The larger signal wins. That increases the chance of reflecting on the question. It can also increase the salience of the original memory and the agent’s simulated feeling of interest. The additional drive to ask is spent after one request. It cannot add a positive grade, invent an observation or strengthen the original answer.

## Measurement

We used [AmbigNQ light](https://nlp.cs.washington.edu/ambigqa/) from Min, Michael, Hajishirzi and Zettlemoyer, [*AmbigQA: Answering Ambiguous Open-domain Questions*](https://arxiv.org/abs/2004.10645), 2020. The original data and annotations are [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). We transform each question's annotation types into a fraction and report aggregate measurements. No questions, answers or rewrites from the dataset are bundled with the fit.

For each question, the target was the fraction of annotations of type `multipleQAs`. Every question has equal weight. Given predicted probability `p` and target `t`, the Brier loss for a uniformly sampled annotation is `t(1−p)² + (1−t)p²`. It still counts when annotators split evenly. To measure ranking, we compare positive and negative strict majorities, exclude tied votes and count tied predictions as half a win.

We developed the models on 10,036 training questions with 10,251 annotations. Five-fold experiments compared lexical cues, word and phrase indicators, and features from different layers of the existing reader. We froze feature choices, penalties and threshold before evaluating on the 2,002 questions and 3,312 annotations of the published development set. The [Rust evaluator](../../examples/popqa/ambiguity.rs) rejects overlap by ID or normalized question. No answer alias, rewritten question, grade, citation or generated response enters either predictor.

- The wording model uses 64 features including an intercept, counts, common question words and time expressions. Logistic regression uses a ridge penalty of 10.
- With the [local reader](reader.md), a separate logistic model also uses the 384-dimensional means of the question's WordPiece states at layers three and six. It omits special tokens from the averages. Its 832 coefficients use a penalty of 1,200 after standardizing on training data. The [fitter](../../examples/popqa/ridge.rs) folds the scales and means into the coefficients. Both models leave the intercept unpenalized.
- At runtime, a deferred turn returns its action before this work. The speech worker runs at most the first half of the frozen reader on the question. The wording model works offline without any weights to download.

### Results on reserved questions

The primary comparison covers questions of 8–24 words beginning with *when*, *who*, *how*, *what*, *which* or *where*. The filter excludes selected first- and second-person pronouns, multiple question marks and inputs over 512 bytes. This left 1,656 questions. There were 124 tied votes. The observed mean fraction of multiple-interpretation annotations was 55.7%, compared with the training mean of 47.3%.

| Predictor | Brier ↓ | Majority AUROC, 95% interval | Flagged ≥ 65% | Mean estimate when flagged | Observed when flagged |
| --- | ---: | --- | ---: | ---: | ---: |
| Constant training mean | 0.2538 | 0.500 | 0 | — | — |
| Wording | 0.2342 | 0.671 [0.644, 0.698] | 132 | 69.8% | 79.2% |
| Reader and wording | **0.2254** | **0.705 [0.680, 0.731]** | 271 | 71.9% | 80.6% |

The reader reduced Brier loss by 0.0088 compared with wording alone (paired 95% interval 0.0041–0.0135). Across **all 2,002 questions**, the corresponding AUROCs were 0.712 and 0.675 for reader and wording respectively. The [full results](intent-results.json) give the counts and probability bands. Confidence intervals use DeLong placements for AUROC and a normal approximation over paired question-level loss differences. They treat the fitted parameters as fixed.

We required majority AUROC of at least 0.63, improvement over the constant forecast and a flagged group of at least 2% of eligible questions with an observed fraction at least ten percentage points above the eligible mean. Both models met those criteria. The reader had lower loss, so the runtime uses it when available.

Both models **underestimated ambiguity** on this sample. The reader's mean prediction across eligible questions was 48.1%. The annotation task asks whether several answers can be justified. It cannot tell us what one individual intended. Some clear questions will be flagged, and some ambiguous ones will be missed. A score can prompt a clarification. These results do not measure whether asking improves subsequent answers in a conversation.

## Reproduce

The experiment requires no chat server. Use `scripts/reader.sh` to install the pinned reader. The wording-only run also works without that step by omitting `--reader .local/reader`.

```sh
mkdir -p .local/ambig
curl -fL https://nlp.cs.washington.edu/ambigqa/data/ambignq_light.zip -o .local/ambig/light.zip
echo '3f5dada69dec05cef1533a64945cd7bafde1aa94b0cdd6fa9a22f881206220db  .local/ambig/light.zip' | sha256sum -c -
unzip -o .local/ambig/light.zip -d .local/ambig
cargo build --release --locked --example popqa
P=target/release/examples/popqa
T=.local/ambig/train_light.json
$P train-intent "$T"
$P train-intent "$T" --reader .local/reader
$P test-intent "$T" .local/ambig/dev_light.json --reader .local/reader
cargo test --locked --test intent
cargo test --release --locked --test intent -- --ignored
```

Compare the fits with [wording.json](../../calibration/wording.json) and [intent.json](../../calibration/intent.json). Small floating-point differences across CPU kernels are expected.
