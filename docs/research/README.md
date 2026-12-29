# Reasoning and access experiments

The research question is which changes let this agent use information more accurately, keep track of its own uncertainty and respond differently after different experiences. The model has a particular history, body and limited point of view. Its first-person descriptions are generated from those records. None of these experiments measures phenomenal consciousness or suffering.

[Growing useful connections](pathways.md) tests whether the brain can find the signals that matter from reward alone, and compares each part of the learning rule.

[Estimating the risk of a generated answer](token-confidence.md) measures word probabilities without an extra inference pass and separates prediction from accuracy.

[Confidence in a short factual answer](quiz.md) tests a separate forecast for the 4B model, including the effect of abstentions and a change of topic.

[When should the agent ask for a second opinion?](review.md) tests whether spending a second call on uncertain guesses improves answers within a limited budget.

[Confidence and curiosity](confidence.md) tests how an uncertain answer or a surprising correction can drive the next question.

[A familiar blank](familiarity.md) compares two agents who lack an answer. Only one remembers related details, which can prompt a reread and a request for a clue.

[Who made it?](attribution.md) checks the person, role and object in a short claim and tests whether phrasing a question differently can confirm the same words.

[Finding unexpected evidence](discovery.md) measures how expectations about a source change the simulated dopamine response and the strength of a memory after sleep.

[What is left after a week?](forgetting.md) replaces hand-set memory strengths with a forgetting curve measured in people, and shows what repetition, spacing, sleep and emotion change. It also covers why a calmed fear can return.

[What did the speaker mean?](intent.md) measures uncertainty about a question separately from uncertainty about its answer. It tests a wording model and a neural reader on 2,002 reserved questions.

[Which guess should I check first?](checking.md) compares four ways to spend a fixed number of searches and measures how often the agent obtains a correct answer that it previously missed.

[From pixels to visual features](vision.md) checks a local Rust image encoder against the reference network.

[A question that creates its own follow-up](two-questions.md) follows a partial answer across sleep and verifies two separate passages.

[Searching a local reference library](library.md) measures ranked retrieval over 4.6 million articles with separate relevance judgments.

[Finding a passage that could answer the question](passage-ranking.md) measures how often the first three passages mention an accepted answer.

[Confidence after a search](archive.md) asks whether the selected phrase actually matches an accepted answer and measures how often the agent should withhold a guess.

[Confidence without a title match](natural.md) tests whether the opening words of a question can help the reader choose a phrase from a word search.

[Is another passage worth reading?](prospects.md) compares a fixed reading budget with one that depends on the first answer and the estimated value of the remaining sources.

[Following a reference](connections.md) measures when a mention in one source can help locate a second passage.

[Exact operations](operations.md) demonstrates Unicode text tasks, Boolean evaluation, delimiter completion and navigation without inference.

[Hearing a possible feeling](tone.md) shows how a small local classifier can suggest a speaker cue when the social rules have no interpretation.

[Explaining a feeling](appraisal.md) compares the last appraisal to 255 alternatives with different inputs removed. It separates inherited state, the immediate reaction and subsequent recovery.

[Option order and effort](choices.md) compares two releases on 200 science questions. It separates better formatting from better choices, and records cases where extra inference spoiled a correct answer.

[When to ask the larger model](choices.md#results-on-the-next-200-questions) compares three policies on another 200 questions. The fast shortcut saved 75 larger calls and lost 16 correct answers.

## Run the experiments

From the repository root, with a current stable Rust toolchain, run the following commands. The first six work without weights or a running model.

```sh
cargo run --locked --release --example access
cargo run --locked --release --example sources
cargo run --locked --release --example matched
cargo run --locked --release --example matched -- --independent
cargo run --locked --release -- run < scripts/reasoning.jsonl
cargo run --locked --release -- run < scripts/access.jsonl
```

The interactive lab also runs the paired attention task. Select **Attention experiment**, adjust the mask, then **Run experiment**. The experiment clones your current state. It never trains the original brain or calls the LLM. With enough sleep pressure some copies may fall asleep. Use **New sequence** to change the simulated noise. Read the [protocol](protocol.md) for seeds, failure handling and the frozen executables.

## What changes a decision?

An external scene has one to eight simultaneous inputs. The fast policy can interrupt on any of them. The sensory competition uses only channel, magnitude, alarm, novelty, masking and available resources. One external item can pass into the workspace. The default capacity is two shared items. An internal pool competes for available space. The pool can include a retrieved memory, the bodily need with highest current intensity, goal, affect, last intention, imagery and unresolved answer. During REM the pool instead holds replayed memories.

Each candidate starts with bounded evidence `x`. Each synchronous update is `clip(x + 0.68 (1 - x) previous - 0.105 strongest_other)`. Three updates are used by default. Only candidates above the threshold, by default 0.52, can be shared. A winning input retains its text, whereas the diagnostics for other inputs carry magnitudes and origins only. A fully masked alarm can wake the agent and make it orient even if no text reaches memory. This model treats semantic identification as all-or-nothing once selected. It has no optical recognition of words.

Selected contents affect action scores, memory salience, access to long-term recall, demand for reasoning and the LLM context. The LLM also receives a separate body summary and relevant conversational history. Internal imagery can change creative drive and persist briefly. Tags keep images, replays and intended actions out of the store of observations. A tag by itself is an engineering safeguard and does not establish that the model can infer where an ambiguous recollection came from.

The attention model estimates how strongly each channel attracts attention. It predicts the next selected channel from the past attractions and prior gain. It then combines each expectation with the current presemantic magnitude. For each candidate gain up to 0.34 it estimates the probability of the target beating the strongest rival, subtracts squared effort and chooses the highest utility. Misses and recent prediction errors adjust uncertainty. This controller sees signal magnitudes. It cannot see the winning text before selection. The `report` switch controls the readout independently. Disabling reports is an engineering invariance test. Both arms still receive the same attentional goal and policy.

## Matched attention results

Each cell counts correct target selections out of 2,048 trials. Each sequence has 32 trials and alternates the target modality once. In the blocked condition difficulty alternates every eight trials. In the independent condition, difficulty is drawn again on every trial. The mask column is the center of a distribution with offsets of ±0.14 plus jitter of ±0.05, clipped to [0, 1]. The rival's mask is uniform from 0 to 0.12. The constant controller receives the adaptive controller's own *mean gain for that sequence*, retrospectively. The variance and total squared cost can still differ. It is a stronger comparator than leaving the default boost at 0.055. The test uses simulated signals throughout.

| Base mask | Adaptive, blocked | Constant, blocked | Adaptive, independent | Constant, independent |
|---:|---:|---:|---:|---:|
| 0% | 2048 | 1886 | 2029 | 1921 |
| 10% | 2048 | 1400 | 2018 | 1476 |
| 20% | 1893 | 1108 | 1875 | 1177 |
| 30% | 1037 | 1023 | 1082 | 1030 |
| 40% | 960 | 252 | 996 | 509 |
| 50% | 688 | 0 | 709 | 7 |
| 60% | 3 | 0 | 9 | 0 |

[Blocked results](matched.json) · [Independent results](matched-independent.json) · [Initial controller](matched-initial.json) · [First revision](matched-estimate.json)

At 30% masking the blocked difference was small. The adaptive controller did worse in 17 sequences, tied in 26 and did better in 21. At 60% both systems almost always missed. The first two versions spent too much control on unrecoverable inputs and missed easier targets. The final controller uses the expected benefit and cost of allocating attention. The different development runs use different seeds.

A [separate experiment](access.json) presents 2,048 scenes to five versions of the same agent. With the current controller it selected 1,998 targets, versus 535 with a fixed low boost. It retained the final target for five simulated minutes on 128 of 128 probes versus 40. Turning off report changed no selections. Removing recurrence did not change selection on this task. In the single-flash experiment, at 60% masking, all 64 flashes evoked a blink in both arms. Recurrence allowed 64 identities to reach memory versus zero after one feed-forward pass. At complete masking no identity was stored. These are consequences of the implemented dynamics. Disabling the entire broadcast trivially prevents identification, so that condition is a wiring check.

## Can it learn what its own actions feel like?

Before acting, the agent predicts six post-action values for thirst, hunger, isolation, distress, fatigue and sympathetic tension. A bounded linear model for each action learns proportional relief and an offset by normalized least mean squares. The expected change in squared need intensity enters future action selection, discounted when little evidence exists. Unexpected effects change activation and perceived control. No model-generated words supply the target. Effects include the immediate simulation only.

Each fit received 16 randomized states and was frozen during 128 additional trials. The baseline predicts no change for each of the same starting states. Entries are mean absolute errors averaged over the six unitless channels. See [raw values](access.json).

| Action | Persistence | Learned |
|---|---:|---:|
| Drink | 0.06965 | 0.00169 |
| Eat | 0.08589 | 0.00859 |
| Rest | 0.00695 | 0.00161 |
| Soothe | 0.01838 | 0.00264 |

Some channels remain unchanged in these trials, and the environmental dynamics are simple and stationary. The results are specific to this simulator. The integration tests hold the learned state constant and disable only the forward model to check that anticipated relief can actually change a choice.

## Which answers are checked?

- `arithmetic` evaluates rational expressions and verifies linear solutions by substitution. Bounds limit expression size, exponent, depth, operations and intermediate width. A private expression interpreter accepts no filesystem, network or process primitives.
- `order` computes the range of each ordinal position from a transitive closure. `logic` checks categorical statements by testing the claim and its negation for satisfiability. `all` alone implies no existence. `schedule` handles one same-day periodic service using elapsed 24-hour times and boarding at the departure minute. All three use restricted English grammars.
- `plan` performs uniform-cost search over explicit Boolean facts with positive costs. A separate set-based replay checks preconditions, final facts and cost. The service limits the search to 16,384 discovered states and bounds the frontier. A cutoff gives an unresolved result. A proof of unreachability requires exhaustion. Search never carries out a plan. Tests compare 9,216 start/goal pairs across 256 weighted graphs with Floyd–Warshall.
- The `route` grammar reads a directed list of moves with positive integer costs. For example, try “Plan puzzle: Start at the studio. The goal is the park. Walk from the studio to the plaza for 2, walk from the plaza to the park for 3, or ride from the studio to the park for 8. Which route is cheapest?” Each move requires and consumes the origin. This fixes a translation error where all prerequisites were empty and the final move could be taken from anywhere.
- With `--deep`, other requests starting with `Plan puzzle:` ask the model to translate the stated rules. Translation assumes a removed fact must be present. The typed `plan` API supports optional deletions. Inspect `turn.audit.translation`. Optimality applies to that translation. A missing or reversed rule can still spoil the answer.
- In the deep quantitative route the model can propose a program with variables and a second calculator expression without seeing the first proposal. The arithmetic is executed in Rust. Disagreement, failure to parse or an insufficient answer can trigger a separate draft and final answer. This check receives neither proposal. A very short calculation for a multi-stage story can also be challenged. Model failures, invalid JSON and missing translations are differentiated in the audit. Agreement can still mean two copies of the same mistake. The same weights generate both proposals. The ordinary language route continues to use a short candidate followed by a check for harder requests.
- A correctness grade belongs to the most recent eligible answer and can be used once. The confidence estimate for that route and evidence type is `(correct + 1) / (graded + 2)`. No accuracy estimate is displayed before the first grade. The running Brier score uses the forecast from **before** each grade, starting at 0.5. It measures prediction error. Metacognitive efficiency requires a separate experiment. Selection bias and unreliable user grades can skew every estimate.

## Papers and design decisions

The entries below identify influences. The code uses simplified engineering models. It does not reproduce neuroimaging results or establish any theory.

| Primary work | How it informed this implementation |
|---|---|
| [Butlin et al., 2023](https://arxiv.org/abs/2308.08708) and [Butlin et al., 2025, abstract](https://doi.org/10.1016/j.tics.2025.10.011) | Separate indicators for recurrent processing, broadcast, monitoring, attention, embodiment and agency. Test causal roles instead of summing features into a score. |
| [Mashour et al., 2020, abstract](https://doi.org/10.1016/j.neuron.2020.01.026) | Capacity-limited sharing and recurrent amplification. |
| [Cogitate Consortium, 2025](https://doi.org/10.1038/s41586-025-08888-1) and [the GNW response](https://doi.org/10.1093/nc/niaf037) | The adversarial study challenged predictions of both workspace and integrated information theories. Interpretations of the timing of ignition differ. No single architecture is a decisive test. |
| [Graziano & Webb, 2015](https://doi.org/10.3389/fpsyg.2015.00500) and [Wilterson & Graziano, 2021](https://doi.org/10.1073/pnas.2102421118) | Predict selection using an internal description of attention, then compare behavior with that description disabled. The simulated task here is cross-modal. |
| [Whyte, Hohwy & Smith, 2022](https://doi.org/10.1016/j.crneur.2022.100036) | Separate access, retention and reporting. Human no-report experiments can also change working-memory demands. The switch here isolates only the passive readout. |
| [Seth & Friston, 2016](https://doi.org/10.1098/rstb.2016.0007) and [In the Body’s Eye, 2022](https://doi.org/10.1371/journal.pcbi.1010490) | A forward prediction of internal consequences and an error signal distinct from reward. The code uses regressors, with no claim of exact active inference. |
| [Shenhav, Botvinick & Cohen, 2013, abstract](https://doi.org/10.1016/j.neuron.2013.07.007) | Allocate additional control based on estimated benefit and effort cost. |
| [Martín-Luengo et al.](https://doi.org/10.1002/hbm.70614) and [Fitousi, 2025](https://doi.org/10.3390/e27040353) | Distinguish source attribution, confidence and accuracy. Keep empirical correctness grades separate from reinforcement. |
| [PAL](https://arxiv.org/abs/2211.10435), [Logic-LM](https://arxiv.org/abs/2305.12295), [LLM+P](https://arxiv.org/abs/2304.11477) | Separate natural-language interpretation from checkable computation and planning. Keep the interpreted problem available for audit. |
| [Self-consistency](https://arxiv.org/abs/2203.11171), [Chain-of-Verification](https://arxiv.org/abs/2309.11495), [Huang et al.](https://arxiv.org/abs/2310.01798) and [Snell et al.](https://arxiv.org/abs/2408.03314) | Use distinct representations and a blind second derivation. Target review at disagreements and difficult tasks. Treat self-correction without independent evidence cautiously. |
| [Program of Thoughts](https://arxiv.org/abs/2211.12588), [GSM-IC](https://arxiv.org/abs/2302.00093) and [GSM-Symbolic](https://arxiv.org/abs/2410.05229) | Evaluate generated calculations in a closed interpreter. Preserve the possibility of irrelevant quantities and test how well numerical answers transfer to new wording and values. |
| [Suzgun et al.](https://arxiv.org/abs/2210.09261) | Use logical deduction from BIG-Bench Hard as a separate test of relational reasoning. |
| [Cobbe et al.](https://arxiv.org/abs/2110.14168) | Evaluate exact final numbers from a fixed public sample using a separate scorer. |

## Distinguishing a memory from an image

The [source monitor](../../src/perspective.rs) makes an estimate before it gets software provenance for scoring. Its inputs are the intensity of the experience and a fading trace of the intention to imagine the same thing. A recent similar impression can increase intensity. The estimator receives neither a source label nor the text. The trace and matching code that supply these inputs are engineered and provide a useful cue. The model may be mistaken, especially if a real input follows a matching intention. An erroneous report has no authority to turn imagination into a fact in episodic memory.

[Dijkstra and colleagues' review, abstract](https://doi.org/10.1016/j.neubiorev.2022.104557) describes how multiple sensory and cognitive cues might inform source monitoring. [Dijkstra & Fleming, 2023](https://doi.org/10.1038/s41467-023-37322-1) compared intention-based accounts with the mixing of imagined and perceived signals. Their experiment favored a mixed-strength threshold account. We use a strength-only ablation alongside a logistic observer with an intention cue. The simulator makes this cue particularly informative, so an advantage for it here does not override their human results.

During NREM, delayed software labels update three bounded observer weights. The labels have no lookup keys. Earlier estimates remain fixed. The source query searches the most recent 48 impressions by normalized wording, reduces confidence with age and distinguishes conflict from absence of evidence. It can compare the agent's earliest and latest tone for that item. An ambiguous current impression can increase effort or cause a single request for another observation on a later autonomous turn.

Run `cargo run --release --locked --example sources` for the [512-trial test](sources.json). Each trained model used 320 delayed examples across four simulated nights. Half the tests were imagined, 128 were observed alone and 128 were observed after matching imagery. Training and testing used different pseudorandom streams. The selective policy abstains when estimated external probability is strictly between 0.32 and 0.68.

| Observer | Correct if forced / 512 | Brier error | Correct / selective answers | Abstentions |
|---|---:|---:|---:|---:|
| Strength only, initial | 256 | 0.351 | 193 / 413 | 99 |
| Strength only, trained | 238 | 0.287 | 69 / 161 | 351 |
| Both cues, initial | 423 | 0.123 | 356 / 408 | 104 |
| Both cues, trained | 466 | 0.065 | 441 / 459 | 53 |

The trained two-cue model correctly classified 82 of the 128 observed-after-imagery trials at the 0.5 threshold. The strength-only model had a worse binary accuracy after training, despite lower Brier error. These two measures answer different questions. There is no inference from these labels to a biological or phenomenal state.

## Checking how the model reasons

The baseline for the paired runs is the original 0.1.0 workspace executable, before the new solver and attention experiments. The [protocol](protocol.md) records its hash, model, selection rule, held-out sets and follow-up changes. Each question starts a fresh process with a new brain. The local Qwen3 4B Instruct 2507 server is shared. Training exposure to public problems is unknown. These measurements include process startup. CPU load, prompt caching and some concurrent compilation affect wall time. The files below omit prompts and drafts.

### Arithmetic word problems

The first candidate generated a program and a formula, then sometimes consulted a reviewer who saw both. It cut median time, but lost one correct answer overall and increased tail latency. All three regressions had conflicting answers and no usable review. Of 32 cases with matching calculations, 30 were correct. Shared mistakes included a trip that doubled back and a payment split with an implicit participant. A correct calculation alone cannot catch them.

| GSM8K sample | Correct | Median | 95th percentile |
|---|---:|---:|---:|
| First 48, [baseline](gsm/baseline-gsm.jsonl) | 42/48 | 27.32 s | 42.68 s |
| First 48, [first candidate](gsm/cg-revised.jsonl) | 41/48 | 11.53 s | 53.29 s |
| Next 96, [baseline](gsm/heldout-baseline.jsonl) | 79/96 | 25.57 s | 41.05 s |
| Next 96, [revised candidate](gsm/heldout-hybrid.jsonl) | 82/96 | 16.45 s | 65.23 s |

The [paired results](gsm/cg-scores.json) count two gains, three losses and four shared errors. The two-sided exact McNemar p-value was 1.0. Removing the one pair with an explicit connection warning gives 42/47 and 41/47. A warning-free answer could still hide a failed internal calculation or review in the first candidate. See `checks` in each row. These questions subsequently became development data.

The [frozen follow-up](gsm/heldout-scores.json) alternated the order of both programs over 96 unused questions. Both succeeded on 78 and failed on 13. There were four gains and one regression, two-sided exact McNemar p = 0.375. Both arms completed without an explicit connection warning. Three baseline replies and two revised replies did not parse as numbers and counted as wrong. Mean latency fell from 26.45 to 22.54 seconds and median latency fell by 36%. The 95th percentile rose by 24.19 seconds. The small number of changes in correctness leaves the accuracy effect unresolved.

The revised version reached 58/61 when its two calculations agreed and 18/28 when they disagreed. Median latency in those groups was 12.09 and 36.90 seconds respectively. Six further cases used review and all were correct. The one remaining question was routed to the small model and missed. This illustrates two different failure modes. Agreement can reflect a shared misinterpretation. Extra effort can still leave an unresolved disagreement.

The [calibration replay](gsm/heldout-calibration.json) scored each forecast before revealing its answer. On the same 96 records, the Brier score was 0.118 for separate evidence classes versus 0.131 for a pooled rate. ROC AUC was 0.679 versus 0.377. This is a retrospective simulation of receiving a grade after every answer. No labels were fed back during the paired model runs. The ordering and sample size matter, especially for forecasting rare errors. The two rounds used different candidates and question sets and should not be pooled.

To rerun either candidate, supply the [public GSM8K test JSONL](https://github.com/openai/grade-school-math/tree/master/grade_school_math/data) and local binaries. Keep the two model servers running. A single binary emits one row per prompt. The two-binary command emits paired records in alternating order of execution. The scorer accepts two files in matching row order. The published rows can be rescored without a model or dataset.

```sh
cargo run --release --locked --example score -- docs/research/gsm/{baseline-gsm,cg-revised}.jsonl
cargo run --release --locked --example score -- docs/research/gsm/{heldout-baseline,heldout-hybrid}.jsonl
cargo run --release --locked --example calibrate -- docs/research/gsm/heldout-hybrid.jsonl
cargo run --release --locked --example paired -- --data test.jsonl --binary "$OLD" --against "$NEW" --start 48 --count 96 > pairs.jsonl
jq -c .baseline pairs.jsonl > baseline.jsonl
jq -c .revised pairs.jsonl > revised.jsonl
cargo run --release --locked --example score -- baseline.jsonl revised.jsonl
```

### Relational reasoning

The [ranking solver](../../src/ordering.rs) uses distinct positions. A nonempty set of admissible orders must support an answer unanimously for it to be necessary. The solver reports the number of orders supporting each choice, handles conflicting or incomplete evidence and rejects unsupported sentences. It can compare spatial order, prices, ages, heights and race ranks. Each problem needs a declared list of items and a single coherent axis. The lower-level API accepts fixed or forbidden positions, precedence, gaps and betweenness. A finite search budget bounds work. Tests compare 500 generated problems with a separate enumeration of assignments.

The first eight rows of each of three BIG-Bench Hard logical deduction sets were available to develop the controlled language parser. The frozen offline evaluator processed every other row. It produced the correct option on **242/242** three-object, **242/242** five-object and **242/242** seven-object questions. Median in-process time for the 726 questions was 61 µs on this machine. The solver uses the regular language of these tasks. This score does not predict performance on arbitrary English or on other BIG-Bench Hard tasks.

Download the three `logical_deduction_*_objects.json` files from the [specified revision](https://github.com/suzgunmirac/BIG-Bench-Hard/tree/9ee07bd481feebf959a6b59d61ea57bdcf30964d/bbh). Name them `bbh3.json`, `bbh5.json` and `bbh7.json` in a directory called `data`.

```sh
cargo build --release --locked --example ordering_eval --bin brain
target/release/examples/ordering_eval --data data --all > orders.jsonl
target/release/examples/ordering_eval --data data --binary target/release/brain > paired-orders.jsonl
```

For the paired comparison, the original model answered 28/36 correctly and returned no recognizable option twice. The revised CLI answered 36/36 correctly. The [paired totals](ordering/results.json) show eight wins and no regressions with a descriptive two-sided exact McNemar p-value of 0.0078125. Three-object cases went from 10 to 12 correct, five-object from 11 to 12, and seven-object from 7 to 12. The [original](ordering/baseline.jsonl) and [revised](ordering/revised.jsonl) processes took medians of 36.69 s and 2.79 ms, respectively. These runs were sequential. The new path uses no model when the grammar matches. This is an end-to-end comparison including process startup, not a comparison of neural throughput.

## Tracking other viewpoints

[Le, Boureau & Nickel (2019)](https://aclanthology.org/D19-1598/) found that some simple shortcuts can pass earlier false-belief benchmarks. Following their joint scoring design, the evaluator supplies each story six times with one question each. The answers concern the initial and current locations, two individual beliefs and two beliefs about somebody else's beliefs. Score the complete story only if all six hold. The [Rust evaluator](../../examples/viewpoints.rs) strips the labels and line numbers, retains distractors, withholds the trace and does not supply the other questions. The [symbolic model](../../src/belief.rs) executes a controlled language over indexed observations. It has no LLM fallback in the study.

Everyone in the same room sees a placement or a move. On entry, the entrant and those already in the room see the contents together. Each person updates their own view and their estimate of each co-witness's view. Information outside the room does not propagate automatically. With several rooms, an unqualified placement refers to a unique occupied room or the unique room shared by a group. Specify the room for ambiguous cases. A known location can be wrong from a particular perspective. Missing evidence stays unknown. A single unsupported event invalidates an update. This does not model uncertain vision within the story, deception detection, beliefs beyond two levels, or the range of human social cognition.

The [generator](https://github.com/facebookresearch/ToMi/tree/dea2bca9b366c41cdab0bd717353cc02453e193e) is distributed separately under CC BY-NC 4.0. No examples or generator code are included here. From a separate checkout of that generator with NumPy and tqdm installed, run `PYTHONHASHSEED=0 python3 main.py -n 999 -s 71341 -o trials`. Our run used a no-op progress display. Then in this repository run

```sh
cargo run --locked --release --example viewpoints -- /path/to/trials/test.txt
cargo test --locked --test belief
```

An initial development run on 384 training stories solved 318 completely. Twenty stories were rejected because a character's location was stated without an explicit entry verb. After adding that form, all 999 training stories parsed and 874 had all six answers correct. Some labels were in tension with our visibility assumption. For example, on the training split we found cases where an unrelated third person entered, and the expected second-order answers reflected a move that one of the two queried characters had missed. The tests require that substituting an uninvolved witness cannot inform an absent person. We keep disagreements with the supplied labels as errors.

### Held-out results

The generated test file had SHA-256 `1b859d75d67c7d714cede2e2eb196db00d441515ade3a8f83c70d99b9a038dee`. All 999 stories parsed. The first-location and current-location controls each scored 999/999 in every condition. [Full counts](viewpoints.json) include cases whose first- or second-order label differs from the current location.

| Information available | Individual beliefs / 1,998 | Nested beliefs / 1,998 | All questions / 5,994 | Complete stories / 999 |
|---|---:|---:|---:|---:|
| Every change shared with everyone | 1,569 | 1,184 | 4,751 | 474 |
| Each person projects their own view onto others | 1,991 | 1,378 | 5,367 | 471 |
| Each person tracks what the others witnessed | 1,991 | 1,756 | 5,745 | 874 |

There were 525 stories with at least one belief answer different from the current location. The witness model solved 403 completely and both controls solved zero. Across the full set the witness model matched all 1,243 individual belief answers that differed from the current location. That last statistic is conditional on the supplied labels. It does not cover mistaken predictions that somebody had missed a change.

**Post-hoc label check.** We investigated the remaining discrepancies without changing the solver. The [separate analysis](../../examples/story_audit.rs) can see the labels. It first normalizes character, room and container names by role or first mention, removes preference sentences and preserves the order of events. Four of 510 groups have more than one six-answer vector. With uninvolved bystanders removed as well and statements of presence treated as entries, there are 24 groups, seven of which contain different answer vectors. Summing the frequency of the most common answer vector in each of those 24 groups gives 874. This is an upper bound for a predictor restricted to that grouping, not for one that uses the entire input. It depends on post-hoc assumptions about which differences matter. The raw test result still counts all errors. See [counts](story-audit.json) or run `cargo run --locked --example story_audit -- /path/to/trials/test.txt`.

## What moved my hand?

The agent makes three distinct judgments. Do the visible and felt positions seem to describe the same hand? Does the movement look self-caused? Did the agent reach its intended target? An external observer can vary these separately. The lab shows the predicted, felt, visible and inferred positions and the command chosen using prior experience. The agent receives observations without the rig parameters or true causes.

The implementation in [motor.rs](../../src/motor.rs) takes inspiration from several distinct experiments and models.

* [Uncertainty-based inference of a common cause for body ownership](https://doi.org/10.7554/eLife.77221) and [research on the timing of multisensory evidence](https://doi.org/10.1523/JNEUROSCI.0656-22.2022) motivated likelihoods based on sensory uncertainty and timing. A common source with noisy observations competes with an alternative with additional position and time variability. The model averages a precision-weighted position and a proprioceptive estimate using the resulting common-source probability.
* [Schreiner et al. on goal achievement](https://doi.org/10.1016/j.isci.2025.112583) and [work on learning an internal model](https://doi.org/10.1038/s44271-025-00240-7) motivated separate outputs for goal match and estimated control. The former uses target error. The latter uses the prediction error, predictive variance and movement delay. Their configurable average influences felt agency in the simulation. The weight is a design choice. A good outcome can occur with very low estimated control.
* [Heald, Lengyel & Wolpert on contextual inference](https://doi.org/10.1038/s41586-021-04129-3) prompted us to let explanations of a movement compete. [Adams & MacKay on online changepoint detection](https://arxiv.org/abs/0710.3742) supplied the idea of filtering possible change times. On each measurement a new affine mapping competes against the continuing ones. A passive displacement term can absorb outliers. A local, uncertainty-weighted regression updates each candidate according to its inferred responsibility. Only six candidates survive. Predictions use posterior means and covariance, including disagreement between mappings. This bounded approximation cannot retrieve an arbitrarily old discarded skill.

A good or bad outcome relative to prior expectation also changes a simulated dopamine signal, mastery and valence. Unexpected movements can enter the workspace as body events. These state changes and descriptions are functional analogues. They provide no evidence that software experiences a sensation. The units, priors and timing widths are illustrative. Human psychophysical data were not fitted.

```sh
cargo run --locked --release --example reaching -- --original
cargo run --locked --release --example reaching
cargo run --locked --release -- run < scripts/reaching.jsonl
```

The [first experiment](reaching-initial.json) used 4,096 fresh agents. Common-source inference gave position mean absolute error **0.0578** versus 0.1361 for mandatory fusion and 0.0652 for ignoring sight. It classified common source correctly on 3,836/4,096, but rejected only 178/304 unrelated images within 80 ms of touch. Control classification was 3,671/4,096. Its Brier error of 0.0801 was slightly worse than 0.0796 without vision. In 217 cases goal match exceeded 0.7 despite control below 0.3. The reverse occurred 113 times.

The original single mapping learner failed to recover reliably when the mapping changed halfway through 128 sessions of 48 trials. It initially reduced physical error from 0.0691 to 0.0255 but discounted large discrepancies. Across all trials its error of 0.0965 was worse than 0.0909 with learning off. The [follow-up](reaching-followup.json) uses a new seed, 256 sessions per condition and an unpredictable change time. Values below measure mean absolute target miss in physical positions. Smaller is better.

| Controller | Stable | Changed | First 4 after change | Final 8 after change |
|---|---:|---:|---:|---:|
| Competing mappings | 0.0306 | 0.0454 | 0.1542 | 0.0256 |
| Original single mapping | 0.0301 | 0.0939 | 0.2216 | 0.1131 |
| Competing mappings, always combine | 0.0349 | 0.0534 | 0.1672 | 0.0346 |
| Competing mappings, ignore sight | 0.0328 | 0.0478 | 0.1556 | 0.0275 |
| Fixed initial mapping | 0.0898 | 0.0893 | 0.0893 | 0.0883 |

Compared with the single mapping, session error decreased in all 256 changed sessions, with paired mean difference −0.04849 and standard error 0.00197. Error **increased** on stable sessions by 0.00047 with standard error 0.000046. A fixed controller still performed better in the first four trials just after a change. The new learner changes both the hypothesis set and the treatment of passive motion, so this comparison does not isolate one ingredient. See the [protocol](protocol.md#simulated-reaching-and-causal-inference) for the environment, controls and sampling unit.

## Multi-step deduction and missing evidence

The [Rust prover](../../src/proof/mod.rs) separates statement interpretation, deduction, certificate checking and hypothesis search. It implements a finite variant of Datalog with explicit negation and no functions. It takes inspiration from [Tafjord, Dalvi & Clark’s ProofWriter](https://arxiv.org/abs/2012.13048) and the [selection and inference framework](https://arxiv.org/abs/2205.09712). The proof is built from the decisions that produced the answer. A separate checker uses the original premises and rule patterns to replay the proof. It verifies bindings, argument order, sign, references, depth, target and dependence on any proposed assumption.

The engine grounds up to 8,192 rule instances over at most 64 named individuals. Each rule can contain up to three variables and eight premises. It propagates the consequences of each new fact through indexed rules, reaching a fixed point even in cycles. The two signs of a literal are independent. A claim can be supported, refuted, unknown or both. A contradiction does not make other claims true. An exhausted budget is reported as a failed computation.

For missing-fact inference the solver works backward from the goal to form a set of unestablished premises, then evaluates each separately. It excludes the original question and assumptions that introduce new contradictions. The limit is 256 candidates. Proofs are bounded to 512 steps each and proposed explanations together to 2,048 steps. On voluntary review of an unresolved problem, the agent can test both possible outcomes. It favors a question whose two answers would settle the issue, then a direct observation over another rule conclusion. The first implementation favored the shortest proof and asked for an intermediate conclusion even when a more basic observation was available. The agent can ask for evidence without supplying any of its own.

### Results on ProofWriter

Use the [official dataset](https://allenai.org/data/proofwriter) V2020.12.3 and the [frozen protocol](protocol.md#multi-step-open-world-inference). After extracting the archive set `P` to its `OWA/depth-5` directory.

```sh
cargo run --release --locked --example proofwriter -- "$P/meta-test.jsonl" "$P/meta-abduct-test.jsonl"
cargo test --locked --test proof
```

[Full test results](proofwriter.json) cover every question in 948 test theories. Each baseline uses the same interpretation, but stops after zero or one rule step. All unsolved queries return Unknown. A missing parse would count as an error. The prover saw English statements and a single query. Machine forms, answer keys, proof paths and depths were withheld. No LLM or training on test labels was involved.

| Expected result | Questions | Facts alone | One step | Full closure |
|---|---:|---:|---:|---:|
| Supported | 5,688 | 948 | 1,896 | 5,688 |
| Refuted | 5,688 | 948 | 1,896 | 5,688 |
| Unknown | 8,654 | 8,654 | 8,654 | 8,654 |
| **Total correct** | **20,030** | **10,550** | **12,446** | **20,030** |

All 11,376 proofs passed replay, with 43,725 steps. The longest required five rule levels. Dataset depth for unknown queries can describe a failed search and can be higher. The separate missing-fact test had 7,181 queries across 868 theories. Exact set matches were 7,181, including all 5,011 nonempty sets. Returning the empty set would match 2,170. All 8,109 proposed facts matched reference answers and each had a verified proof, up to 11 levels deep. We separately checked reachability on every directed three-node graph without initial self loops against an independent transitive closure implementation.

These are synthetic, highly structured statements. This tests correctness of a specific reasoning procedure and its parser. It cannot establish how well an LLM understands arbitrary natural language, whether the premises are true in the world, or how the system compares with human reasoning.

## Interpreting paraphrased rules

The [reader](../../src/semantics.rs) learns which mentioned property follows from the others. It masks properties and names before scoring each candidate. Features encode position and which words lie between properties. The initial model averages integer perceptron weights over 12 shuffled passes through [66 original examples](../../calibration/relations.txt). Training compares the intended property with its best competitor and requires a four-unit margin. The average is scaled by 16 and rounded for deterministic scoring. The design draws on [Collins, section 2.5](https://aclanthology.org/W02-1001/) and [Weinberger et al. on feature hashing](https://arxiv.org/abs/0902.2206).

A separate bank of 16,384 signed hash bins allows a user to teach a new word in at most 16 updates. Each stored weight is bounded to ±2,048. A failed lesson leaves the model intact. An answer grade alone cannot establish which phrase the reader misunderstood. Training requires an explicit rule and its intended conclusion. Corrections never rewrite past premises. The checked proof depends on the proposed reading, which is separately visible in the audit. Unknown and conflicting answers remain unresolved.

### Human-written descriptions

The [protocol](protocol.md#paraphrases-and-rule-direction) uses ProofWriter OWA/NatLang. An example provides sentence boundaries and a shared vocabulary of eight names and ten properties from training. The [evaluator](../../examples/notes.rs) supplies only the human-written premises to the reader, then asks one controlled-language question at a time. This setting includes only positive unary facts and rules. Named descriptions are treated as facts, and unnamed descriptions as one rule per sentence. A rejected sentence prevents solving that theory. Rejections count as misses.

The [initial development run](reader-initial.json) scored 1,542/4,004. On that split, keeping ordinary filler words separate from learned connectives, increasing the score margin and revising the scope checks gave [2,154/4,004](reader-dev.json). Crowd descriptions can mention negation or alternatives even when the source annotations use positive statements. The reader rejects many such sentences. It also misses some ambiguous or conditional phrasing. The simpler baseline always treats the last property as the conclusion, a regularity in all the training rules we inspected.

| Frozen test set | Questions | Attempted | Last property correct | Learned correct |
|---|---:|---:|---:|---:|
| Original | 8,008 | 6,184 | 6,184 | 5,964 |
| Rename all names and properties | 8,008 | 6,184 | 6,184 | 5,964 |
| Affected theories before rephrasing | 1,476 | 1,184 | 1,184 | 1,166 |
| Same theories with the conclusion before “if” | 1,476 | 1,184 | 1,055 | 1,166 |

The [full results](reader-test.json) show a **220-question disadvantage** for the learned reader on the original data. It got 318/482 entire theories right, versus 373/482 for the baseline. Among 3,203 missing-premise questions it recovered 2,285 exact sets, with 97.8% micro precision and 69.4% recall. The baseline recovered 2,455, with 100% precision and 75.3% recall. In the phrasing control just 92 sentences in 89 theories could be reversed, of which 74 were in accepted theories. The learned reader gained 111 correct answers over the baseline after this transformation. These comparisons reuse the same questions. Rephrasings can sound unnatural, and the direction model cannot guarantee equivalence. They do not establish an advantage on unrestricted English.

### Learning a new convention

In the [first lesson experiment](reader-first-lessons.json), 251/256 invented connectives transferred to new properties after one example each. Five earlier lessons did not survive. Requiring a gap of one update unit brought accuracy on the **same** sequence to 256/256. With shuffled teaching labels the final reader got 120/256, versus 128/256 with no lessons. All eight familiar checks still passed. This was development work.

The [follow-up](reader-capacity.json) used eight fresh random sequences with balanced labels, a new filler phrase and new properties. Columns count correctly interpreted rules. All updates succeeded, yet interference grew with vocabulary size. At 1,024 links, individual sequences ranged from 864 to 1,020 correct. The three rows are nested measurements. These tests measure learning the direction of an expression with two arguments.

| Lessons per sequence | Questions | No lessons | Random labels | Taught |
|---|---:|---:|---:|---:|
| 64 | 512 | 256 | 256 | 512 |
| 256 | 2,048 | 1,024 | 1,043 | 2,042 |
| 1,024 | 8,192 | 4,096 | 4,131 | 7,678 |

For reproduction, set `P` to `OWA/NatLang` in the same archive as the controlled language experiment. The second command needs no external data.

```sh
cargo run --release --locked --example notes -- "$P/meta-train.jsonl" "$P/meta-test.jsonl" "$P/meta-abduct-test.jsonl"
cargo run --release --locked --example lexicon
cargo test --locked --test semantics
```

## Reading a causal problem

On 2,735 reserved synthetic questions, the [controlled English reader](causal-reading.md) matched 2,589 keys using the text alone. A separate comparison supplying the full structural model matched 2,671. The [breakdown](causal-reading.md#results-on-seven-reserved-fictional-worlds) includes rejections and questions the reader could not resolve.

## Learning through intervention

[The Rust solver](../../src/causal/mod.rs) implements small acyclic structural models using the intervention and unit-level counterfactual definitions in [Pearl, Causal inference in statistics, sections 3–5](https://doi.org/10.1214/09-SS057). [Jin et al.](https://arxiv.org/abs/2312.04350) distinguish associational, interventional and counterfactual questions. The simulation reports those results separately. It never fits a causal graph to raw correlation.

A variable is true when an independent uniform background variable is below its conditional threshold. To intervene, replace the variable's equation with a constant. For counterfactuals the actual and alternative worlds share the same background variables. Each pair of thresholds partitions a uniform draw into at most three intervals. Recursing over those intervals gives the joint distribution in at most 59,049 leaves for ten nodes. Probabilities use floating point. The solver checks conservation of mass. Conditional tables do not uniquely identify this cross-world dependence. It is an explicit assumption of the simulator.

The graph tests conditional independence by connecting co-parents within the ancestral graph of the question and evidence, then removing conditioned vertices. For back-door adjustment, exclude descendants of the treatment and check independence after cutting outgoing arrows from the treatment. The output lists all minimal eligible sets. The empty set means no adjustment is needed. An empty list means none was found. Direct and indirect effects use the untreated outcome as the reference and transfer mediator values from one world to the other. They need not sum to the total effect for nonlinear mechanisms.

[Tests](../../tests/causal.rs) compare 96 five-node models against independently replaying all 1,024 combinations of four equally likely latent values per node. They cover prior probabilities, interventions, evidence, counterfactuals, and mediated effects. An additional example has a raw difference of −0.54 and a population effect of +0.10. Conditioning on a shared effect or its descendant can also create a misleading association.

### Choosing the next observation

[The experiment selector](../../src/causal/experiment.rs) uses the one-step information objective in [Houlsby et al., equations 1–2](https://arxiv.org/abs/1112.5745). For a binary result it subtracts the average entropy under individual explanations from the entropy of the mixed prediction. A completely random sensor with no informative differences scores zero. The brain compares only specified virtual tests and calculates the exact finite sum. It has no access to the true simulation probabilities during selection. The operator can inspect the separate fixture in the checkpoint. Only the current belief and recent reading enter the language context.

A measurement updates the distribution over hypotheses by Bayes' rule. The divergence of the new distribution from the old one gives a bounded novelty reward after transformation. It can influence dopamine and future action preferences. A surprising observation can also disprove every candidate. That halts the study and preserves the previous distribution for inspection. The mechanism assumes fresh samples and a stationary world. A fixed hidden cause is included among the hypotheses in this benchmark. The learner cannot automatically recover a missing mechanism.

[Protocol](protocol.md#choosing-informative-interventions) · [All scores](experiments.json) · [Evaluator](../../examples/experiments.rs)

Each cell counts correct switch identifications out of 512 after **12** trials. All switches move together naturally. The hypotheses agree on all passive readings. The fixed controller cycles through a deliberately useful set of three binary partitions. The random controller samples from the same intervention menu. The selector can stop if expected gain vanishes.

| Probability of flipped reading | Passive | Random intervention | Fixed rotation | Information gain |
|---|---:|---:|---:|---:|
| 0% | 64 | 512 | 512 | 512 |
| 15% | 64 | 462 | 437 | 486 |
| 30% | 64 | 265 | 235 | 285 |

With no noise the fixed and adaptive policies each found the answer within three readings in every world. The adaptive selector then stopped. At 15% noise both chose the correct switch 311 times after three readings. After six the adaptive policy reached 407 compared with 322 for the fixed rotation. After 12 the adaptive, random, fixed and passive multiclass Brier scores were 0.068, 0.146, 0.164 and 0.875. More noise weakened every intervention policy. This evaluates active discrimination between a few known hypotheses.

```sh
cargo test --locked --test causal
cargo run --locked --release --example experiments
```

## Finding a source and assessing a passage

The first part of looking for an answer is identifying a relevant document. The [inverted index](../../src/research/index.rs) retains separate term counts for titles and body text. It ranks with BM25, boosting title matches, discounting common terms and controlling for document length. The comparator counts distinct shared content words with the same tokenizer. Tie breaks use corpus order. [BEIR](https://arxiv.org/abs/2104.08663) provides [SciFact](https://aclanthology.org/2020.emnlp-main.609/) claims and judged paper IDs. The text used for ranking excludes document IDs, relevance judgments and previous model answers.

The index includes all 5,183 papers. The [development split](rank-dev.json) provided 809 judged training queries. The [test split](rank-test.json) includes all 300 judged test queries. Recall averages the fraction of relevant papers retrieved per query. MRR weights the first relevant rank. nDCG rewards putting relevant sources early. See the [protocol](protocol.md#seeking-evidence-and-estimating-knowledge-gaps) for the archive and frozen files.

| Test ranker | Recall @1 | Recall @5 | Recall @10 | MRR @10 | nDCG @10 |
|---|---:|---:|---:|---:|---:|
| Shared terms | 0.397 | 0.571 | 0.638 | 0.489 | 0.517 |
| BM25 with title weights | 0.548 | 0.722 | 0.796 | 0.646 | 0.678 |

The second part is estimating whether a passage actually helps answer the question. [The lexical estimator](../../src/research/support.rs) compares a question with a paragraph and selects a verbatim sentence. Its features include content coverage, matching names, quantities, consecutive phrases and negation. The [fit results](support-fit.json) show how little high-confidence evidence this can produce. On 7,990 training questions there were only five scores of at least 0.8. This is a weak indicator of answerability. A returned paper can contradict the claim, and a sentence with matching words can omit the answer.

To repeat the ranking result set `D` to the extracted `scifact` directory. No language model or remote inference is involved.

```sh
cargo run --release --locked --example evidence -- rank "$D/corpus.jsonl" "$D/queries.jsonl" "$D/qrels/test.tsv"
cargo test --locked --test retrieval
```

The [extractive reader](reader.md) includes the model attribution, CPU implementation checks, calibration and reproduction commands.

### Reading the held-out articles

The [test questions](protocol.md) come from 12 articles, all 3,883 questions including 2,037 deliberately unanswerable ones. There were 4,048 inference windows and no truncated items. The calibration and primary decision rule were frozen before accessing these annotations. The underlying model was pretrained and fine-tuned by others on SQuAD 2.0 and previously evaluated on the public development set. The holdout applies to this project's engineering and calibration.

| Answerability estimator | AUROC | Brier | Precision at 0.80 | Coverage at 0.80 |
|---|---:|---:|---:|---:|
| Development frequency | 0.500 | 0.251 | — | 0% |
| [Lexical features](support-test.json) | 0.683 | 0.224 | 1/4 | 0.1% |
| [MiniLM margin](minilm-test.json) | 0.938 | 0.102 | 1,432/1,606 | 41.4% |

The reader's **positive-margin** answer rule scored 3,010/3,883 exact matches (77.5%) and 80.5% token F1. Always abstaining scored 52.5% on both measures. Always returning the highest-scoring span scored 40.7% exact match and 43.9% F1. Correct abstentions count in these comparisons.

The **probability of a correct span** is a separate, harder forecast with AUROC 0.918 and Brier 0.115. At the live threshold of 0.80 it offered 995 extracts, 860 correct, for 86.4% precision at 25.6% coverage. At 0.90 the reader offered only 253 extracts, 235 correct. This is a precision and coverage tradeoff. The other questions need more evidence or a different method. An independent scorer re-read UTF-8 spans and reproduced both splits' exact, F1 and 0.80 extraction counts. The held-out prediction file has SHA-256 `49ac81d34d36061f0e9978b80691896affe96e560cbd22680818ccfdb0e25e37`.

These results assume the supplied paragraph. They do not measure the whole search pipeline, the trustworthiness of a source, or performance on autonomous research goals.
