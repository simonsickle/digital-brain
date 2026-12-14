# What changed the feeling?

Ask “Why did you feel that way?” after an event. The answer comes from re-running the numeric appraisal with different inputs. It works offline and does not use the language model. Try `/self feelings` in chat or run this sequence from the project root.

```sh
target/release/brain run < scripts/feelings.jsonl
cargo test --locked --test appraisal
```

In the lab, open **Self-awareness & research** after a stimulus and choose **Why that feeling?** Select a dimension to compare each input. The horizontal bars show direction and relative size within that dimension. Read the numbers to compare across dimensions.

## Reading one event

A fresh brain hears “That was so awkward.” In the default configuration its simulated social pain reaches 1.00. With the social input removed from that same appraisal, it would have reached 0.00. The repair action and one minute of recovery have already brought it down to about 0.90 by the time you ask. These are normalized model values.

The JSON path is `outcome.self_report.explanation`. Eight dimensions track valence (unpleasant to pleasant), activation, agency, social pain, shame, grief, yearning and concern for others. Valence runs from −1 to 1. The others run from 0 to 1. Four readings keep time and comparison separate.

| Reading | Meaning |
| --- | --- |
| `before` | State just before the selected input was appraised |
| `neutral` | Same starting state with all eight input groups zeroed |
| `experienced` | Appraisal using the actual inputs, before action or decay |
| `current` | State at report time, `elapsed` simulated minutes after `minute` |

The neutral comparison keeps prior feelings, belonging, self-worth, mastery, control, goal match whether the last action involved social exposure and whether the event is a disclosure without an evaluation. For example, grief can persist with every input zeroed. A familiar cue can increase yearning without creating new grief.

## Which comparisons can I make?

For each entry in `factors`, `without` answers what the model would have computed if this group alone had been absent. The signed `contribution` shares credit across interacting signals. If two influences each take a signal to its ceiling, removing either alone may change nothing. Both can still have a positive contribution.

| Group | Inputs removed together |
| --- | --- |
| Body | Current and incoming pain, sleep pressure, hunger, thirst, loneliness and sympathetic activity |
| History | Cue reward and danger, learned word associations and prior trust in the speaker |
| Mood | Background mood and affection |
| Social | Social feedback, embarrassment and [expressions by others](social.md) |
| Loss | New loss or activation of a stored reminder |
| Threat | Threat, disgust and obstruction |
| Reward | Reward and pleasantness |
| Novelty | Novelty including sensory surprise |

Every report enumerates the 256 subsets of these eight groups. For each group it averages the change when adding the group in every possible order. A subset of size *k* gets weight `1 / (8 × choose(7, k))`. For each dimension, neutral plus the eight contributions reconstructs the instantaneous reading to floating-point precision. The agent reports the largest absolute contribution and its corresponding leave-one-out comparison.

The numeric snapshot stores just the most recent admitted appraisal. It has no text, names or cue identifiers. The rest of the saved brain can contain private text. Masked inputs cannot replace this snapshot. A reflex may still affect bodily state. A later report describes the last admitted event, even if intervening actions have changed the current reading. During sleep or with reporting disabled, the agent cannot give a self-report.

## Scope and checks

The interventions start **after** sensory processing and attention. For example, removing a social signal does not undo any prior change in trust. The comparison says what influenced this simulation under a defined reference. It cannot establish what caused a person's feelings or whether a simulation has subjective experience.

The tests check all eight reconstruction identities in 128 mixed conditions, compare the social intervention to a separate actual run, condition two agents in opposite directions, and check a reminder after a loss. They also verify that requesting an explanation leaves pending speech, grading, learning, time and the stored state alone. A report reuses the same transition as a live event. Only a live event commits state or updates associations.

## Reading

- [Seth, 2013, Interoceptive inference, emotion, and the embodied self](https://doi.org/10.1016/j.tics.2013.09.007) motivates considering bodily state and learned expectations together. This simulation uses a reduced deterministic transition.
- [Lundberg and Lee, 2017, A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874) describes additive feature attribution. The calculation here uses exact Shapley values with a fixed zero reference for grouped inputs. No population distribution or fitted surrogate is involved.
- [Ochsner and Gross, 2005, The cognitive control of emotion](https://doi.org/10.1016/j.tics.2005.03.010) distinguishes strategies that change attention or interpretation. This report holds both selection and the live state fixed. Inspecting a comparison does not impose an emotion.
