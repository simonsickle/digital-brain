# Rust brain console

Run a simulation, intervene on its action scores and compare behavior from the same starting point. The console and the plastic circuit work offline. Native Rust cells are a separate option for a trusted operator.

```bash
cargo build --locked --release
target/release/brain repl
```

In a binary bundle use `bin/brain repl`. To keep the brain between sessions, add `--state experiment.brain`. The file contains plaintext memories and inputs. Use one process per state file. The usual cortex flags work here too.

## A first experiment

Paste these lines into a fresh offline console or run [the demonstration](../scripts/repl.sh) from the project root with `bash scripts/repl.sh`.

```text
:checkpoint start
:run 1
:begin
:link internal reflect 0.9
:diff
:replay
:abort
:restore start
:learn on
:run 3 15
:why
:links
```

The first thought normally chooses Explore. In the draft, a weight of 0.9 from the internal signal raises the score for Reflect by 0.9. Replay shows the changed action on a separate copy. After discarding the draft and restoring the starting state, the three autonomous steps visit the simulated world. A rewarding visit can grow a link. A disappointing visit can reduce a weight. Compare the weights recorded in `:why` when choosing the last action with the weights in `:links` after its outcome.

For the equivalent Rust API, run `cargo run --locked --example repl` or read [examples/repl.rs](../examples/repl.rs).

## Working at the prompt

Use plain text to talk, slash commands from [chat](../README.md#rust-interface) to act, or one JSON simulation command per line. Console commands begin with `:`. Use `{"op":"say","text":":help"}` to present a literal command as text. Blank lines and lines beginning with `#` are ignored.

| Command | Effect |
| --- | --- |
| `:help`, `:quit` | Show the quick reference or exit |
| `/think`, `:run 8 15` | Think once or run eight autonomous steps spaced 15 simulated minutes apart |
| `/self feelings`, `/self choice`, `/know QUESTION` | Get a short self-report. A JSON command such as `{"op":"self_report","aspect":"feelings"}` shows all the [comparison values](research/appraisal.md). |
| `/tone TEXT` | Preview [expressed tone](research/tone.md) with a loaded `--tone-model`. The preview leaves the current turn and grade available. |
| `:show`, `:show chemistry.dopamine`, `:show /memory/working/0` | Inspect the brain, a dotted path or a JSON pointer |
| `:signals`, `:links` | List current signal values and available targets, or inspect weights |
| `:why`, `:why now` | Explain the recorded decision, or rank an autonomous action in the current state without advancing time |
| `:link fear soothe 0.7` | Add or replace a fixed link |
| `:link interest explore 0.2 plastic` | Add or replace a trainable link |
| `:unlink interest explore` | Remove a link |
| `:learn on`, `:learn off`, `:update` | Enable or freeze circuit learning, or show the last weight change |
| `:set limbic.curiosity_gain 1.4` | Edit one typed wiring field. Use `:show wiring` to find paths |
| `:replay` | Repeat the last input, scene, thought or run from its original starting state with the current circuit |
| `:begin`, `:diff`, `:commit`, `:abort` | Stage changes, inspect, publish to this brain or discard |
| `:undo`, `:redo` | Move one commit back or forward, including the whole state and trial |
| `:checkpoint A`, `:checkpoints`, `:diff A`, `:restore A`, `:drop A` | Save a named copy in memory, list names, compare, restore or forget a copy |

For social experiments, try `:link concern connect 0.5 plastic`. The circuit also exposes `social_pain`, `shame`, `grief`, `yearning` and `agency`. Test changes against [the same initial state](research/social.md) with `:checkpoint` and `:restore`.

For a [question with several possible meanings](research/intent.md), try `:link ambiguity reflect 0.3` and inspect `:why now`. The `ambiguity` signal estimates how likely a reader is to find multiple interpretations of the question in focus. It is zero when no such estimate is available. The `confidence` signal tracks the last answer's own score. The `curiosity` signal includes any additional interest in asking what the speaker meant. A link can influence a decision. It cannot change the assessment or supply evidence.

A run is one reversible edit. It accepts 1–128 steps and 1–1440 minutes per step, up to 30 days total. The default spacing is one minute. Sleep and hard physical needs still apply. The elapsed time includes the final step. A current ranking uses present signals. The next full thought can change them before ranking.

Replay changes no live clock, evidence, weights or history. It repeats already decoded measurements, including inputs from `/observe`. The starting snapshot supplies the wiring, memories, learned habits and adapter. The current circuit supplies its links and learning setting. Replaying with a connected model makes fresh inference requests and may produce different results. External calls cannot be undone.

## What can learn

The `familiarity` signal measures the strength of a partial recollection at the time of a failed attempt. Try the [copper barometer experiment](research/familiarity.md), then inspect `:signals` and `:link familiarity reflect 0.2`. A link can affect the next decision. It cannot supply the missing name or certify the answer.

This is a sparse linear projection into the simulator's limbic action scores. In the console it starts empty with learning off. A new brain in `chat`, `live`, `stream` or `serve` starts with learning on. Pass `--learn on` or `--learn off` to choose. The circuit and its setting persist in `--state` and follow the same brain everywhere. The separate `--plastic` flag still controls the Qwen action adapter. A grade updates answer reliability. A preference reward or measured autonomous outcome can train the circuit.

- Each link joins one normalized signal to one action. A positive weight raises the score, a negative weight lowers it. Each weight and the sum of contributions to one action are limited to [−1, 1]. `internal` and `external` indicate a thought or an incoming observation.
- Reflexes and compulsory alarm, thirst, hunger and fatigue decisions precede competition. Orient is reserved. The model still has to choose an allowed action.
- With learning on, the circuit retains the selected action's inputs **before** acting. A measured autonomous outcome and one subsequent `/reward` can each update that action. After a `connect`, in thought or in conversation, the friendly or hostile tone of the next message is an outcome of it and updates it too, under either growth rule. Other speech supplies no reward. A new selection replaces the trace. Editing a link or toggling learning clears it.
- `:links` lists grown links apart from yours, for conversation and for thought. A grown link acts on the signal relative to its usual level, so `:why` can show a negative activation. `usual payoff` is what the action earns whatever the signals say. `untried` is the growing pull of an action that has not been chosen for a while. It is absent while learning is off and under the original growth rule.
- A grown link changes by `0.3 × error × signal / power`, where the error is the reward minus what the links and usual payoff predicted. A missing link appears once its signal has agreed with the error by four standard errors. Each mode holds at most 64 grown links. Sleep removes those below 0.02. See [how it was tested](research/pathways.md).
- Your own `plastic` links follow the original rule. The signed dopamine pulse is derived from reward prediction error and bounded to [−0.4, 0.6]. The increment is `0.2 × pulse × activation / max(1, sum of eligible activations)`, at most 0.12 of total movement per event. Pulses below 0.01 have no effect. Fixed links never train.
- `:unlink` also removes a grown link, which can grow again. Set a fixed zero weight to keep a pair from growing.
- A brain saved by an earlier version keeps its links, and the ones it grew count as yours because they cannot be told apart. They hold their pairs and follow the original rule until you `:unlink` them.
- The constants are part of the wiring, for example `:set plasticity.threshold 5`. To restore the original growth from the strongest signal, use `:set plasticity.growth "loudest"`.

These are simulator parameters. The mechanism does not rewrite its program or train foundation model weights. Model responses, imagined content and recalled text are data and have no console authority.

## Scripts and recovery

```bash
target/release/brain repl --script scripts/demo.jsonl
target/release/brain --state trial.brain repl --script - <<'BRAIN'
:begin
:learn on
:run 3 10
:commit
:links
BRAIN
```

A script accepts the same lines as the prompt. Piped input also uses script mode. Scripts stop at the first error and report the line. A line or multiline cell is limited to 64 KiB. Wrap a batch in `:begin` and `:commit` for a single atomic state change. An error discards an open draft. Exiting with an uncommitted draft reports an error. Earlier commits stand. Read-only inspections and replay never save anything.

Each commit saves to `--state` before moving the history cursor. A new commit clears redo. A session retains 16 undo steps and up to eight named checkpoints. Names use 1–32 ASCII letters, digits, dashes or underscores. Manage checkpoints and history outside drafts. A bare `:diff` compares with the start of the draft or the previous commit and shows up to 40 changed fields. History, checkpoints and replay inputs expire when the console exits. Only the current committed brain goes to disk.

## Trusted Rust cells

**Only enable this for Rust code and scripts you trust.** Native cells compile and run as your operating system account. They can read files, use credentials, run processes or make network calls. Undo and transactions only cover the returned simulation state. They cannot reverse host side effects or stop a long-running program. Review pasted code first. Never pipe model output into a trusted console.

Use a source checkout with Cargo, the matching stable `rustc` on PATH and a linker. Keep the executable beside the library and Cargo build artifacts. The standalone binary bundle lacks these artifacts.

```bash
cargo build --locked --lib --bin brain
target/debug/brain repl --trust-rust
```

```text
:rust 6 * 7
:rust (brain.body.minute, brain.circuit.links().len())
:rust
let before = brain.body.minute;
brain.circuit.link(Link {
    from: Signal::Internal,
    to: Action::Reflect,
    weight: 0.9,
    plastic: false,
})?;
let turn = brain.execute(Command::Think, &Reflex)?.turn;
(before, turn.map(|t| t.action), brain.body.minute)
:end
:diff
:undo
```

Each cell runs in a fresh process with `brain: &mut Brain` and the library's public exports, `Reflex`, `Signal` and `Link` in scope. Use `?` for fallible operations. The final expression must implement `Debug`. Finish statements with a semicolon for a unit result. Local bindings last one cell. The brain persists across cells. State passes as serialized data separately from the source. A compile error, a panic, a failed cell or rejected output leaves the console's brain unchanged. The CLI applies its ordinary load checks plus circuit, wiring, adapter and size checks. These checks cannot establish every simulation invariant for arbitrary trusted mutations. Prefer library methods such as `brain.execute` over direct field assignments.
