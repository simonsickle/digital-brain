# Reasoning and access experiments

The research question is which changes let this agent use information more accurately, keep track of its own uncertainty and respond differently after different experiences. The model has a particular history, body and limited point of view. Its first-person descriptions are generated from those records. None of these experiments measures phenomenal consciousness or suffering.

## Run the experiments

From the repository root, with a current stable Rust toolchain, run the following commands. The first five work without weights or a running model.

```sh
cargo run --locked --release --example access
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
- With `--deep`, a request starting with `Plan puzzle:` asks the model to translate the stated rules. Inspect `turn.audit.translation`. Optimality applies to that translation. A missing or reversed rule can still spoil the answer.
- In the deep quantitative route the model can propose a program with variables and a second calculator expression without seeing the first proposal. The arithmetic is executed in Rust. Disagreement, failure to parse or an insufficient answer can trigger one review. Agreement can still mean two copies of the same mistake. The same weights generate both proposals. The ordinary language route continues to use a short candidate followed by a check for harder requests.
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
| [Cobbe et al.](https://arxiv.org/abs/2110.14168) | Evaluate exact final numbers from a fixed public sample using a separate scorer. |
