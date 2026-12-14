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
