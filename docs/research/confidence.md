# When uncertainty turns into curiosity

Ask a question, then try `How sure are you?`, `What are you curious about?` and `/think`. The first two reports leave the answer, time and grade eligibility alone. The third gives the agent an opportunity to act.

One source of uncertainty is the [meaning of the question](intent.md). When several interpretations seem plausible, even a blank answer can prompt a specific request for clarification. The answer's own score stays separate.

Another is [partial recall](familiarity.md). When familiar cues bring other details to mind but leave the answer inaccessible, the brain can try the observation again and ask for a clue.

With the fast model server and reader installed, try the following from a fresh session.

```sh
target/release/brain --llm --reader .local/reader run < scripts/confidence.jsonl
cargo test --locked --test confidence --test agenda --test self_model
```

The example supplies a passage after the first thought. Inspect `assessment`, `brain.self_model.latest.assessment` and `brain.notebook.gaps` in the output. The first field describes the current assessment. The second keeps the initial judgment. In the lab, open **Self-awareness & research** for the two meters and open questions.

## Why a partial answer gets attention

[Ten et al.](https://doi.org/10.1162/opmi.a.41) review accounts of why intermediate knowledge can elicit more curiosity than a blank or a familiar answer. [Recht and Yeung](https://doi.org/10.1016/j.cognition.2026.106626) report an association between the availability of candidate answers, confidence, curiosity and learning on trivia tasks. [Vogl et al.](https://doi.org/10.1037/emo0000578) relate high-confidence errors to surprise and exploration. These results motivate the controls below. The coefficients are engineering choices. The experiments here test the simulator's behavior.

| Assessment | Basis | Curiosity |
| --- | --- | --- |
| Unknown | No candidate, including a template or a recognized abstention | 0.14 |
| Partial | A related passage with no supported answer | 0.42 to 0.80, using passage answerability |
| Doubtful, tentative, likely, strong | A candidate with score `p`. Boundaries are 0.30, 0.65 and 0.85 | `4p(1 − p)` |
| Conflicted | Inconsistent decisions or sources | 0.94 |
| Checked | A verified computation under its assumptions | 0 |
| Rejected | Negative correctness grade | `0.48 + 0.52p`, using zero if there was no candidate |
| Accepted | Positive correctness grade | 0 |

The curve is normalized Bernoulli variance. A tentative candidate at 0.5 reaches peak curiosity. A blank has no score. A supported passage uses the reader's estimate of extracting the right span. These numbers say nothing about the trustworthiness of the author. A checked score of 1 applies only to the calculation with the given inputs. Grade endpoints describe the operator's decision. An accepted abstention still has no answer score.

For the bundled fast model on short, single-pass factual questions the brain uses a [calibrated estimate from the reply tokens](token-confidence.md). It can learn a personal correction from correctness grades while preserving differences between individual answers. This forecast concerns the chance of matching a listed answer on questions similar to the study. It can transfer poorly to other topics.

The [brief 4B mode](quiz.md) estimates the same kind of match for a different prompt. It uses both the minimum and the average log probability. The agent keeps separate corrections for these two profiles so that a grade for a detailed model's short guess cannot change the learned correction for the fast model.

The optional [second opinion](review.md) uses the uncertainty of the first guess to decide whether to ask the other model. The chosen estimate survives unchanged and only the chosen method receives a correctness grade.

Without an applicable model measurement the starting scores for unchecked, reviewed, agreeing or translated, and recalled candidates are 0.50, 0.60, 0.68 and 0.84 respectively. The agent moves toward the [smoothed historical estimate](self-model.md) by `n / (n + 4)` for `n` previous grades. It uses the method and evidence record when available, otherwise the task record. Adding both histories would count many grades twice. An explicit hedge can limit the estimate to 0.60. This simple language heuristic can miss an abstention or mistake a disclaimer for one.

Treat these numbers as **subjective control signals**. They are distinct from the measured grade histories, lexical similarity, logit gaps, preference rewards and the reader's calibration on another dataset. Only correctness grades train the accuracy records. Unchecked answers never enter the index of evidence. A report can change after a new finding while the original forecast and grade target remain intact.

## What changes

The most intriguing question can be a poor use of a limited search. Once the agent has consulted an attached library, it learns which question openings have tended to yield support. This can change [which guess it checks first](checking.md). Both the original assessment and the uncertainty the agent feels remain available for inspection.

* An unverified factual answer can leave an open question even when the model sounds certain. A repeated question gets up to 0.34 additional difficulty at default gain, scaled by its priority. Explicit brief requests and resource limits still apply.
* A sufficiently interesting unverified candidate can prompt one [check of prior observations](seeking.md#checking-a-tentative-answer-against-memory). Without a matching observation, a candidate or lead can elicit one request for evidence during autonomous reflection. The agent cannot grant itself a public lookup. Asking, rehearsing or rephrasing a question earns no novelty reward and supplies no new observation.
* A new matching reference allows a local check. A relevant statement in ordinary chat after a request for evidence can trigger one too. The priority of a ready question is `(curiosity + correction bonus) / (1 + 0.45 × checks)`. The bonus is 0.08 for mistakes and conflicts. Older questions break ties. Assigned research precedes spontaneous projects. A dormant question with no new evidence cannot continually restart the reader.
* The size of an unexpected grade increases surprise. An error also increases interest in proportion to the old score. Stronger surprise can coexist with a lower estimate of accuracy.

## Does a question feel interesting?

There are two time scales. The notebook can hold a question for days. A separate, brief response in [experience](../../src/experience.rs) describes how strongly that gap in knowledge affects the agent now. Asking for a report cannot refresh it.

* A newly delivered answer with an open question produces an activation of `0.7 × clamp(curiosity × gain × control × (1 − alarm))`. The largest recent activation persists, losing a twelfth each simulated minute. A second model response to a superseded turn cannot set it.
* Curiosity in the emotional blend combines this activity with surprise about outcomes. Both depend on perceived agency and fall with negative valence. Two agents can give the same candidate the same confidence and experience different intensities of curiosity.
* The question and a matching observation in reply to a request for evidence compete more strongly for retention. Each gets at most 42% of the remaining distance to maximal salience, reduced by the same state variables. Multiple questions cannot stack bonuses on a single observation. The change affects which texts can be recalled. It has no influence on a source's truth value or the grade of an answer. Generating a guess supplies no reward.

[Gruber et al.](https://doi.org/10.1016/j.neuron.2014.08.060) studied how curiosity affects later memory. [Gruber and Ranganath](https://pmc.ncbi.nlm.nih.gov/articles/PMC6891259/) describe a role for appraisal in deciding whether to explore. The findings for incidental material depend on the task. [Murphy et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7812865/) found a timing effect for unrelated faces, while [Keller et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10948872/) found poorer retention of unrelated school facts during high curiosity. The simulator limits the explicit memory effect to the question and matching information. The coefficients and time constant are design choices.

To reproduce the retention test, run `cargo test --locked --test confidence curiosity_selectively -- --nocapture`. The test sweeps the salience of 128 distinct competing observations from 0 through 1 in steps of 0.01. Each item of interest competes separately. Both arms receive the same question, a scripted tentative guess and the same opportunity to request evidence. The foreground action is held at Respond. A different preceding action can itself change interest.

| Observation retained after compaction | Gain 0 | Gain 1 |
| --- | ---: | ---: |
| Question about who designed the copper barometer | 32 | 44 |
| Unrelated statement about cleaning a yellow barometer | 17 | 17 |
| Statement naming the designer of the copper barometer | 17 | 31 |

Counts give the number of interference levels at which that memory survived, out of 101. The levels are deterministic conditions on the same examples. This tests the simulator's bounded memory policy. It cannot predict human recall rates.
* The REPL exposes `confidence` for the latest scored response and `curiosity` for the question in focus. A missing score gives zero activation. Try `:signals` or `:link curiosity reflect 0.2`. The limbic `curiosity_gain` scales the urge to ask and invest more effort. Physical interrupts and urgent needs still take priority.

The integration tests transfer only graded histories between otherwise identical agents. They compare effort on matching and unrelated questions, hold reward separate from accuracy, and make two questions eligible after sleep. They also test a delayed response arriving after another question, a high-confidence error, reduced curiosity gain, urgent thirst, one-time requests and old saved states.

## Was I too confident?

`/self calibration` compares the score issued **before feedback** with the correctness grade on the same response. Suppose one answer received a score of 0.5 and was wrong, then a checked calculation scored 1 and was right. The mean confidence was 75%, one of two answers was correct, and the mean squared probability error (the Brier score) was 0.125. Lower errors are better. A later source check, reward, thought or self-report cannot change which original score gets graded.

The [record](../../src/confidence/record.rs) stores four running totals for each domain and level. These are the number graded, number correct, sum of original scores and sum of squared errors. It can span many more examples than the twelve most recent graded attempts. No answer text is needed. Old checkpoints start with empty totals. Missing scores, including recognized abstentions, remain outside this comparison even if they receive a grade for handling the question well.

After five scored grades the report describes a difference of at least five percentage points between mean confidence and observed accuracy. These thresholds control when to mention a pattern. They are not a test of statistical significance. The grade sample may be selective. The lab shows the individual levels because overconfidence in one group and underconfidence in another can cancel out. On a subsequent question the cortex receives an aggregate for its own domain once that domain has five scored grades.

For a structured report send `{"op":"self_report","aspect":"calibration"}` in `run` mode. The Rust API also exposes `brain.self_model.calibration.summary(Some(Domain::Knowledge))` for a single skill.
