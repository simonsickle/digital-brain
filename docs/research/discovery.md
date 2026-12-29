# Finding unexpected evidence

What should change when a search succeeds? A reader can find the words an answer came from, yet the source itself can be mistaken. The simulator learns how often a search produces support. It still needs a separate correctness grade to adjust the language model's confidence.

## Try it

Install the reader with `scripts/reader.sh`. Run the following from the project root with a fresh state.

```sh
cargo build --release --locked
target/release/brain --reader .local/reader run < scripts/unexpected-evidence.jsonl
```

The agent rechecks a familiar memory, asks for a clue, receives a statement and checks that statement. The first check fails to support an answer. The second succeeds. Inspect `discovery` in the stream, use `/self learning` in the REPL, or open **Learning** in the lab. A report describes the last measured search. The model sees a short signal for ten simulated minutes. It receives no saved answer, source text or previous question in this signal.

## Three predictions

* **Answer confidence** estimates whether a candidate is right. An unknown answer can be missing a score entirely.
* **Expected support** estimates whether a particular kind of search will produce a usable answer. The brain keeps separate counts for an earlier memory, a reply to a request, and a newly supplied reference.
* **Action value** estimates how rewarding a particular action tends to be. The body and external feedback already update this prediction.

Before rereading, the [search model](../../src/research/discovery.rs) captures the current interest and the relevant counts. If `s` of `n` previous checks found support, it predicts `p = (s + 1) / (n + 6)`, using the same conservative prior as the library search policy. At 512 observations it halves both counts before adding another outcome.

A new supported span counts as 1 and a measured attempt without support counts as 0. The signed information prediction error is `outcome − p`. Interest is adjusted for the curiosity setting, available control, alarm and a delay factor of `1 / (1 + minutes / 60)`. A clue can restore the original motivation to learn the answer, even after the impulse to ask has been spent.

The simulated dopamine contribution is `0.18 × adjusted interest × (outcome − p)`. Mood moves by 30% of that contribution. A positive value also makes the cited observation last longer. It raises the salience of a recent one by `1.5 × contribution × (1 − salience)`. For one already in long-term memory it multiplies the [rate of forgetting](forgetting.md) by `1 − 0.15 × 1.5 × contribution`. The text, speaker and time must still match a complete stored observation. Nothing is recreated from a worker response if the underlying memory is gone.

These constants are engineering choices. The signal changes the simulated body, source expectations and memory. It never reinforces the current action's adapter weights, gives a correctness grade or directly adjusts answer confidence.

## Keeping credit attached to the right event

Only a voluntary local check of an open question can qualify. It needs an actual reader measurement on a matching source. Quotation-only mode, model replies, imagery, assigned research, web results, indirect leads, multi-step answers and canceled work are excluded. Recent matching results in the bounded notebook are suppressed. The archive has a separate record of how often similar searches work.

A newly relevant document or a second matching reply can supersede an unfinished check. The fresh check can then consider both accounts. A different speaker's statement cannot take over a private memory check. An unrelated document leaves the outstanding search eligible. An intervening action such as drinking keeps its own reward and learning history.

## Does surprise help retention?

In the [controlled test](../../tests/discovery.rs), the agent has just received a clue about the designer of a copper barometer. The arms differ only in a counter for previous successful replies. The eight previous checks are a state intervention. They are not additional training data. Every arm receives the same statement, extracts “Lena Wren”, assigns 85.46% to that span and starts with an observation salience of 0.22060. Each simulation advances 1,500 minutes, including compaction and replay.

| Previous replies with support | Expected support | Information pulse | Salience after the check | Strength after sleep |
| --- | ---: | ---: | ---: | ---: |
| 0 of 8 | 7.14% | +0.09841 | 0.33565 | 0.33654 |
| 4 of 8 | 35.71% | +0.06813 | 0.30025 | 0.33450 |
| 8 of 8 | 64.29% | +0.03785 | 0.26485 | 0.33247 |

The advantage after one night is small because salience slows forgetting instead of adding strength. It grows with time. The result checks the causal path through this program. The numbers describe internal memory weights. This comparison does not test human recall rates or establish that the agent has a subjective experience.

```sh
cargo test --locked --test discovery
cargo test --locked --release --test discovery -- --ignored --test-threads=1 --nocapture
```

## Research basis

[Bromberg-Martin and Hikosaka (2009)](https://doi.org/10.1016/j.neuron.2009.06.009) studied macaques seeking information about future rewards. [Marvin and Shohamy (2016)](https://doi.org/10.1037/xge0000140) examined the difference between expected and received information in learning. [Brydevall and colleagues (2018)](https://doi.org/10.1038/s41598-018-24566-x) found distinct signals of information and reward prediction errors in a human EEG task. [Rüterbories and colleagues (2024)](https://doi.org/10.1162/jocn_a_02114) studied curiosity satisfaction, reward-sensitive event-related potentials and subsequent recall. These studies motivate the distinction between the signals. None supplies the coefficients used here.
