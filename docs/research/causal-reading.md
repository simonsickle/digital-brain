# When does changing X change Y?

A group can have a different outcome when it receives an intervention simply because the people in that group were different at the outset. The reader keeps observation, intervention and counterfactual questions separate. Its [controlled English parser](../../src/causal/reading/parse.rs) accepts a graph, supplied information and a question. The [numerical solver](../../src/causal/reading/inference.rs) only uses estimates justified by the graph and the information provided.

## Try the same problem two ways

In chat or the REPL, type the following on one line.

```text
Causal: X -> M. M -> Y. | For those who are not X, the probability of Y is 20%. For those who are X, the probability of Y is 60%. | Does X positively affect Y through M?
```

All directed paths pass through M. There is no open back-door path. The implied change is 0.40, or 40 percentage points. This is a normal turn that can be graded. Prefix the three fields with `/why-cause` in place of `Causal:` for a read-only calculation. Run `target/release/brain run < scripts/causal-text.jsonl` to compare a population effect, a deterministic counterfactual, conditioning on a common effect and an unresolved question about those actually treated.

In Rust, construct a `brain::causal::reading::Narrative` with three strings, `background`, `given` and `question`. Call `solve()` for a text-only answer or `with_model(&model)` to supply a separate full structural model. JSON uses `{"op":"causal_text","story":{...}}` with the same three fields and an optional `model` beside `story`. A finding reports the answer, its basis, a contrast interval when appropriate, an explanation and assumptions. A missing answer means the information or supported method did not establish a direction. Invalid or inconsistent inputs can also return an error.

## Language

Use 1–10 short variable names beginning with an ASCII letter, followed by letters, digits or underscores. Names are case-insensitive. Avoid grammar words as names. Separate statements with a period and a space. Either `X -> Y and M.` or `X has a direct effect on Y and M.` supplies edges. Mark hidden variables with `U is unobserved.` The graph is assumed to include all relevant causes and to be acyclic.

| Question | Quantity |
|---|---|
| Is Y more likely than not Y overall? | P(Y) minus P(not Y) |
| Is the chance of Y larger when observing X? | Difference in observed outcome rates |
| Will X increase the chance of Y? | Average effect of switching X on |
| For those who are X, would it be less likely to see Y if the individual was not X? | Treated outcome minus the same group's untreated outcome |
| If we disregard the mediation effect through M, would X positively affect Y? | Natural direct effect with M at untreated values |
| Does X positively affect Y through M? | Natural indirect effect with X held off |
| If we look at those who are Z, does the chance of Y increase when X? | Conditional rate contrast in Z |
| If we look at those who are Z, does it mean that X affects Y? | Presence of a directed path |
| To understand how X affects Y, is it more correct to use the Method 1 than Method 2? | Comparison of back-door sets |
| Would an individual be Y if not X instead of X? | Outcome under the alternative intervention |

Examples of information clauses include `The probability of X and Y is 30%.`, `For those who are not X and are Z, the probability of Y is 0.2.`, `Method 1: unadjusted. Method 2: adjust for Z.` and `Z causes X. X or Z causes Y. Observed not Z.` A deterministic rule gives the full truth function for its output. Mentioning an alternative in the question is distinct from reporting that it happened.

## What the calculations assume

* A reported rate is used at its printed precision. Tiny differences can disappear or reverse when rounding is taken into account. No sampling uncertainty model is fitted.
* For back-door adjustment, the reader verifies candidate sets of up to five observed variables. It weights within-stratum contrasts by the population proportions, or by the treated proportions for a question about treated individuals. If some weights are missing, the unassigned mass is bounded using the remaining extreme contrasts. A population prevalence alone cannot stand in for a treated prevalence. Arm consistency and adequate support are required.
* A binary front-door calculation requires an intercepting mediator and the graph's independence conditions. An exogenous instrument alone does not justify identifying the population effect by a ratio. The reader can combine consistency with bounds on unreported joint probabilities. These bounds need not be sharp.
* For a randomized treatment, the reader can isolate natural effects through a binary mediator. When one extra common cause of mediator and outcome is absent from the outcome table, each observed group constrains a weighted sum of two unknown rates. To bound the corresponding alternative group, the reader assigns outcome mass in increasing or decreasing order of the ratios of the alternative weights to the observed weights. An unobserved stratum with zero weight is unconstrained. This assumes independent structural disturbances and the stated graph.
* For deterministic questions, the solver enumerates all factual root assignments consistent with explicit observations. It reuses each assignment after the intervention. A mixture of opposing conclusions stays unresolved. A full-model query uses the [structural model](../../src/causal/mod.rs) with shared independent uniform disturbances. A complete table can settle questions left open by the visible text. The model's parent sets must agree with the text. Conditional tables determine the numerical mechanisms in this condition.

The [independent tests](../../tests/causal_reading.rs) include 512 mediation contrasts and 256 instrument contrasts generated from explicit complete worlds. The hidden-stratum calculation must cover each independently computed value and may abstain. Other tests exercise a reversal between treated and population effects, missing rates, impossible events, unsupported grammar, graph disagreement, sleep and grading. These are checks on the implemented assumptions. The system does not infer an arbitrary real-world causal graph from prose.

The design draws on [Pearl's introduction to causal inference](https://doi.org/10.1214/09-SS057), [direct and indirect effects](https://arxiv.org/abs/1301.2300), and [Jin et al., CLadder](https://arxiv.org/abs/2312.04350). The [evaluation protocol](protocol.md#causal-reasoning-and-experimentation) specifies the split and controls.

## Results on seven reserved fictional worlds

The frozen reader and scorer at [revision 9f30ae5](https://github.com/simonsickle/digital-brain/commit/9f30ae5c91c4d0ca95e16f7a2c3cdb04235e4b67) ran on 2,735 CLadder questions from 1,652 models. The worlds use invented words. Development used three different worlds. No model parameters enter the text-only solver. Both columns use the same English question parser. The full-model comparison supplies numerical mechanisms for all variables, including hidden causes. It is a test with privileged information.

| Question | Total | Text answered | Text correct | Full model answered | Full model correct |
|---|---:|---:|---:|---:|---:|
| Average effect | 382 | 336 | 334 (87.4%) | 362 | 359 (94.0%) |
| Adjustment | 406 | 406 | 406 (100%) | 406 | 406 (100%) |
| Collider bias | 34 | 34 | 34 (100%) | 34 | 34 (100%) |
| Observed association | 382 | 379 | 359 (94.0%) | 382 | 378 (99.0%) |
| Deterministic counterfactual | 492 | 492 | 477 (97.0%) | 492 | 492 (100%) |
| Effect among treated | 335 | 312 | 309 (92.2%) | 328 | 321 (95.8%) |
| Explaining away | 30 | 30 | 29 (96.7%) | 30 | 30 (100%) |
| Marginal probability | 405 | 405 | 397 (98.0%) | 405 | 399 (98.5%) |
| Natural direct effect | 54 | 48 | 48 (88.9%) | 54 | 53 (98.1%) |
| Natural indirect effect | 215 | 203 | 196 (91.2%) | 215 | 199 (92.6%) |
| **All** | **2,735** | **2,645** | **2,589 (94.7%)** | **2,708** | **2,671 (97.7%)** |

Percentages use the full row total. The text-only condition gave 56 wrong answers, 63 undetermined responses and 27 rejections. The full-model condition gave 37 wrong answers and 27 rejections. In the 27 rejected cases, a negative variable name in the question data used a different spelling from the graph. The reader did not silently equate the names. Variable renaming produced zero recorded changes to decisions or endpoints. If both versions reject a question, the check counts that as unchanged.

The text-only solver returned a nonzero-width interval on 105 questions. It could decide 45 of these, all matching the key. Sixty intervals left the sign unresolved. Three other questions lacked sufficient usable rates. Modeling assumptions, percentage rounding and wording matter. For example, one development question reports an exposure prevalence of 35% and outcome rates of 60% and 29%. Those printed numbers give 49.15% overall, while the key favors an answer above 50%. The scores retain disagreements with the key. Related questions share graphs and templates. These percentages measure a bounded task and cannot establish general intelligence.

[Counts, rejections and renaming checks](causal-results.json) are the direct release output. The evaluation executable had SHA-256 `d87585bc1bbc3b926c1d47cfe59e02a2f9d32c69376ff191f1ae73e512330f48`. The saved output had SHA-256 `07273df3b6392d03bdda3eccbe0bc161137030af7b7f70dd55d117a756c58383`.

## Reproduction

Run these commands at the frozen revision with Rust, curl, sha256sum, unzip and jq installed. The scorer accepts the three development worlds with `dev` or the seven reserved worlds with `test`. The following selects the latter.

```bash
work=$(mktemp -d)
curl -fL https://github.com/causalNLP/cladder/raw/main/data/cladder-v1.zip -o "$work/cladder.zip"
echo "9fdae052b1ebe4ee6a19fdfb3e1eb88a381c7345df394cea524bcce97e2349b3  $work/cladder.zip" | sha256sum -c -
unzip -p "$work/cladder.zip" cladder-v1-q-balanced.json |
  jq 'map(select(.meta.story_id | test("^nonsense[3-9]$")))' > "$work/questions.json"
unzip -p "$work/cladder.zip" cladder-v1-meta-models.json |
  jq 'map(select(.story_id | test("^nonsense[3-9]$")))' > "$work/models.json"
cargo run --locked --release --example causal_read -- test "$work/questions.json" "$work/models.json"
```
