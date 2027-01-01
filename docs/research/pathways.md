# Growing useful connections

A brain should strengthen the connections that help it, without an operator choosing them. The original circuit could grow links from reward, but it connected whichever signal happened to be loudest. This experiment asks whether the brain can instead find the signal that matters, ignore the rest, change its mind when the world changes and keep what it learned.

## Try it

```sh
target/release/brain --state mine.brain live --steps 96 --minutes 15
printf ':links\n:why now\n:update\n' | target/release/brain --state mine.brain repl
cargo test --locked --test pathways
cargo run --release --locked --example pathways -- --seeds 1000..1032
```

A new brain learns by default in `chat`, `live`, `stream` and `serve`. Use `--learn off` to prevent it. `run`, `repl`, `bench` and the library start with learning off, so experiments begin from fixed wiring. A saved brain keeps its own setting.

## How it works

The [learning rule](../../src/repl/pathways.rs) predicts how much one action will pay in the present state. The prediction is added to that action's score.

* **Relative signals.** Each signal is measured against its own running mean and standard deviation, then limited to [−1, 1]. Energy is high all day and says little. A faint smell that is usually absent says a lot.
* **Prediction error.** An outcome changes the links of the chosen action by the part of the reward they failed to predict, divided by the total input power. Learning stops when the outcome is expected.
* **Usual payoff.** Each action also has a value of its own that no signal has to explain. Without it, links grow just to express that an action tends to go well.
* **Earned links.** Every missing link keeps a silent score of how consistently its signal agrees with the prediction error. A link forms at four standard errors, at most one per outcome, and starts at the strength the evidence suggests. When 64 links are in use, a new one replaces the weakest.
* **Separate places.** Conversation and autonomous thought have their own links and usual levels. Idle days do not overwrite a lesson.
* **Renewed interest.** In thought, an action gains up to 0.8 of extra score the longer it goes untried. Half of that takes 1,000 decisions. This does not apply to replies, nor while learning is off, when no decision is counted.
* **Sleep** removes links weaker than 0.02. They have to be earned again.

A link added by the operator takes precedence over automatic growth for the same pair. The rule changes the ranking of allowed actions only. Reflexes and compulsory needs come first. A model cannot name or grade a reward. One reward does depend on its text, as [described below](#a-writer-that-never-repeats-itself).

## Evaluation

The learner answers the same sentence 400 times. A sensed smell says which of two replies will earn +0.8 instead of −0.8. The other senses vary at random. The learner sees only the reward. Accuracy is the share of the last 40 trials with the right choice among all actions. The free-living runs last 60 simulated days without a teacher. Three places pay different amounts, drawn for each seed.

The mechanisms and constants were chosen on seeds 0–23. The code was then committed and evaluated on seeds 1000–1031 without further changes. The tables show those reserved seeds. Every arm sees the same trials. [All results](pathways-results.json) include each block of every task and the standard errors.

| Task, last 40 trials | No learning | Original rule | New rule |
| --- | ---: | ---: | ---: |
| One useful signal | 0.38 | 0.49 | **0.99** |
| The useful signal is the faintest | 0.38 | 0.49 | **0.99** |
| The rule is swapped halfway | 0.05 | 0.50 | **0.99** |
| After 14 idle days, without feedback | 0.21 | 0.49 | **0.99** |
| One reward in five is wrong | 0.28 | 0.48 | **0.79** |
| Two signals that only matter together | 0.22 | **0.48** | 0.40 |
| Links grown from 400 random rewards | 0 | 52.7 | **0** |
| Links grown from 3,200 random rewards | 0 | 52.8 | **0.09** |

It takes about 80–120 trials to learn the first rule. In the 40 trials after the swap accuracy falls to 0.59, then recovers to 0.89 and 0.94. It ends with 3.4 links, 88% of their weight on the useful signal. The original rule ends with 25.9 links and 18%.

| 60 days alone | No learning | Original rule | New rule |
| --- | ---: | ---: | ---: |
| Mean reward | 0.057 | 0.089 | **0.221** |
| Mean reward, days 45–60, after payoffs move on day 30 | 0.045 | 0.081 | **0.226** |
| Runs that never explored after day 45 | 88% | 53% | **0%** |
| Mean unmet need (lower is better) | **0.253** | 0.257 | 0.266 |
| Variety of actions, bits | **2.12** | 2.11 | 1.76 |
| Links | 0 | 43.1 | 4.8 |

The new rule earned more than the original in 30 of 32 paired worlds, by 0.132 ± 0.025. The size of the gain depends on the world. Where every place pays badly, all three brains earn about 0.04.

### A writer that never repeats itself

Creating a work pays 0.36 when its text differs from the last one. This reward is older than the learning rule. The program does not judge the text, but whatever writes it can earn the reward by varying the words. The runs above used the built-in templates, which often repeat. A stand-in that never repeats itself was tried on seeds 1000–1011. It raised creating from 4% to 20% of all thoughts with the new rule, 28% in the most extreme run. With the original rule it rose from 5% to 14%, without learning from 6% to 10%. Mean unmet need went from 0.258 to 0.271. No real model was tested.

### What each part contributes

| Removed or changed | Effect on the reserved seeds |
| --- | --- |
| Raw signals instead of relative ones | Faint signal 0.67, swap 0.58, unreliable rewards 0.59 |
| No usual payoff | Unreliable rewards 0.39, free-living reward 0.123 |
| Thought and conversation share links | 0.76 after idle days |
| Links start at zero | Same final accuracy, slower to learn (0.69 against 0.81 in the second block) |
| Link after every outcome, no evidence required | 49.5 links on random rewards and 0.08 just after a swap. Unreliable rewards improve to **0.88** |
| Weak links shrink 5% every sleep | 0.49 after idle days. Recovery just after a swap improves to **0.82** |
| No renewed interest | 28% of runs stop exploring. Reward is 0.225, the same within error |

### Speed

Learning happens after an action and never in the reflex path, which stays at 23 ns. After 16 simulated days with learning on, choosing an action takes 1.12 µs, against 1.46 µs with the original rule, because there are fewer links to add up. A new brain with learning on needs 0.94 µs against 0.67 µs. With learning off the choice takes 0.30 µs, as before. A complete offline turn takes about 18 µs in every case. These are medians from `brain bench` on a shared four-CPU virtual machine.

## Limits

* It cannot learn that two signals matter only in combination. Accuracy of 0.40 is below the original rule. A sum of single signals cannot express the exclusive-or, and adding pair candidates would need far more evidence and state.
* A quieter, better paid life is not a better one in every respect. The brain accepts slightly more hunger, thirst and fatigue and chooses from fewer actions. In rich worlds it spends about 80% of its thoughts exploring.
* Renewed interest keeps every run exploring occasionally. In 7 of 32 worlds that is less than 1% of late decisions.
* Four standard errors is strict. It keeps noise out and slows learning when rewards are unreliable.
* The [test tasks](../../examples/pathways.rs) are synthetic and were written for this simulator by the author of the rule. They measure its learning rule, not human learning. The random worlds share one structure.

## Research basis

[Frémaux, Sprekeler and Gerstner (2010)](https://doi.org/10.1523/JNEUROSCI.6249-09.2010) show that reward-modulated learning fails when the modulator is not centred for each task, which is the case for subtracting a prediction. [Frémaux and Gerstner (2016)](https://doi.org/10.3389/fncir.2015.00085) and [Gerstner et al. (2018)](https://doi.org/10.3389/fncir.2018.00053) review rules with a presynaptic, a postsynaptic and a global factor. [Sejnowski (1977)](https://doi.org/10.1007/BF00275079) and [Dayan and Willshaw (1991)](https://doi.org/10.1007/BF00206223) motivate measuring activity as covariance around a mean. [Elber-Dorozko and Loewenstein (2018)](https://doi.org/10.7554/eLife.34248) show how slow drift can look like a learned value, one reason for a strict threshold and the random reward control.

Growing from the unexplained error follows [cascade correlation](https://proceedings.neurips.cc/paper/1989/hash/69adc1e107f7f7d035d7baf04342e1ca-Abstract.html), and replacing the weakest link resembles [RigL (Evci et al., 2019)](https://arxiv.org/abs/1911.11134). [Xu et al. (2009)](https://doi.org/10.1038/nature08389) observed new dendritic spines forming with motor learning and lasting.

Sleep is often said to scale connections down. [De Vivo et al. (2017)](https://doi.org/10.1126/science.aah5982) report smaller synapses after sleep. [Cary and Turrigiano (2021)](https://doi.org/10.7554/eLife.66304) found no such general downscaling in cortex. Here it erased lessons that had not been practised, so it is off by default.

These studies motivate mechanisms. The constants, the linear prediction and the threshold are engineering choices, and nothing here models an actual synapse.
