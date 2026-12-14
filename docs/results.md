# Earlier experiment log

These measurements describe the original prototype before the reasoning and access changes in 0.2. See the [new evaluation](research/README.md) for the current implementation.

Measured locally on an AMD EPYC 9V74 virtual machine, four CPU equivalents, 16 GiB RAM, Debian 13, Rust 1.100.1, llama.cpp b13171. Results depend on load, prompt, model and hardware. Timings below include scheduling outliers. This is a working prototype with synthetic tests.

## Does extra thinking help?

Two small sets of eight hand-written questions cover multistep arithmetic in words, logic, counting, ordering and calendar reasoning. A fresh brain receives each item. No answer key goes into inference. The evaluator calls each chat backend directly, bypassing the router and exact calculator. It requests one word or number, ignores case and trims surrounding punctuation. It counts “second” instead of “2” as an exact-match failure. The transfer set was written after the initial run. These are familiar types of tasks and may overlap pretraining. They are not a standardized test, a blind independent evaluation or a human comparison.

| Backend | First set, single | First set, adaptive | Transfer, single | Transfer, adaptive |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5 0.5B Q4_K_M | 0/8 | 0/8 | 0/8 | 0/8 |
| Qwen3 4B Instruct 2507 Q4_K_M | 4/8 | 8/8 | 3/8 | 7/8 |

The larger model with adaptive review scored **15/16**, versus **7/16** with one pass. The harder path took as much as 32.31 s for one answer on this CPU. The remaining miss was a train leaving every 18 minutes from 09:00. At 10:08 the next departure is 10:12, a four-minute wait. The model returned 10. The small model is useful for testing the interaction loop, prone to repetition and unreliable for reasoning. See the [questions](../examples/evaluate.rs), [initial adaptive run](data/adaptive.txt) and [paired reruns](data/paired.txt).

## Individual histories

The same neutral input, “An afternoon at Marigold”, was followed by seven rewards or seven penalties with 90-minute intervals and a final overnight interval. The probe “Marigold” contained no explicit emotion or cue. Both instances started from the same state. No LLM ran.

| Final measurement | Rewarded | Penalized |
| --- | ---: | ---: |
| Predicted value | +0.789 | −0.789 |
| Felt valence variable | +0.145 | −0.241 |
| Fear | 0.000 | 0.367 |
| Interest | 0.276 | 0.000 |
| Simulated pulse | 71.2 | 75.2 |
| Readout | curious | dejected |
| Action | respond | eat |

The negative trajectory selected eating because feedback also changed action values and the two agents developed different bodily needs. This is a whole-loop comparison. The emotional label never directly selects the action. The test establishes state-dependent behavior, without establishing that any sensation is consciously experienced.

```bash
target/release/brain run < scripts/perspective.jsonl | tail -1
sed 's/"reward":1/"reward":-1/' scripts/perspective.jsonl | target/release/brain run | tail -1
```

A second experiment copied **only** learned associations into otherwise identical fresh brains. Both ranked curiosity highest. The reward-trained one also produced contentment 0.098 and no apprehension. The penalty-trained one produced apprehension 0.029, dejection 0.124 and no contentment. Its pulse was higher. The initial hypothesis that the top label alone would flip failed. The lab now exposes all overlapping readouts. Reproduce with `cargo test --test experience association_alone -- --nocapture`.

In the overnight conversation test, a dog named Juniper was introduced before an alarm. A sleeping input was gated. On waking the larger model answered “Your dog is called Juniper.” The browser lab also exercised learning, feedback, image upload and creation on desktop and mobile layouts.

## Latency

Release build, 100,000 timed iterations after warmup for in-process stages. Pipe measurements cover 10,000 round trips from a separate Rust test process after 100 warmups. They include JSON, IPC, the stream process and the reader. The two stages share a start time. Inputs alternate pain and a greeting. The reflex is emitted before the stateful work. No biological sensing, physical movement, speech generation or network round trip is included.

| Path | Median | p99 | Maximum |
| --- | ---: | ---: | ---: |
| Reflex priority tree | 21 ns | 31 ns | 82.98 µs |
| Limbic policy on prepared state | 150 ns | 250 ns | 163.73 µs |
| Offline turn | 4.58 µs | 17.13 µs | 1.23 ms |
| Pipe to first reflex | 14.92 µs | 75.97 µs | 1.23 ms |
| Pipe through limbic event | 24.93 µs | 116.24 µs | 1.23 ms |

A separate loaded run during inference saw a **20.24 ms maximum** to the reflex, with 2 of 10,000 above 1 ms. This is not a hard real-time guarantee. A targeted live test sent a painful stimulus while an earlier utterance was generating and saw withdrawal in **0.262 ms** before either reply. The CPU backend loaded Zen 4 vector kernels. Four threads with flash attention gave the best mean of the tested configurations at about 316 prompt and 63 generated tokens/s on the small model. Rust was retained for the deterministic policies.

[Kernel sweep](data/llama-bench.md) · [In-process](data/bench.json) · [Pipe](data/pipe.txt) · [Under load](data/pipe-loaded.txt) · [Live tests](data/live.txt)

## Learning and stability

One positive feedback event changed the probability of the token “respond” on the fixed probe from 0.00091494 to 0.00130763. Rolling back restored 0.00091494. The probability test uses llama.cpp's completion endpoint with per-request scales, independent of template replies. The small magnitude and narrow target matter. A learned token preference is not a general improvement in intelligence.

The reproducible suite covers a full simulated year versus identical time chunked by day, sensory habituation, emotional conditioning and extinction, social buffering, grief reminders, autonomy, reversal of learned preferences between worlds, bounded memory, state round trips, malformed responses, CLI stream ordering, idle interrupts and changes in effort. One complete release verification ran 27 default tests and three explicitly enabled timing or live integration tests. The application is single-user, with no adversarial training or clinical validation.
