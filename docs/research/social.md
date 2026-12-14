# Whose experience was it?

When someone says “I felt embarrassed”, the speaker is describing their own experience. “Your joke was embarrassing” gives the listener feedback. Confusing those situations made the agent try to repair an interaction even when the speaker needed support. The same word, “lost”, used to trigger mourning for lost keys as well as a lost relative.

Try the [social sequence](../../scripts/social.jsonl) with `target/release/brain run < scripts/social.jsonl`. For a shorter conversation, run `target/release/brain repl` and enter these lines.

```text
:checkpoint start
I lost my keys.
/self feelings
:restore start
I lost my sister.
/self feelings
:show experience.concern
:restore start
Our cat died.
:show experience.grief
```

## Recording the distinction

`say` recognizes a small set of English constructions involving reported setbacks, bereavement, separation, embarrassment, distress and celebration. It looks at the local subject and considers question forms, negation, common objects and figurative uses. It cannot reliably resolve pronouns, irony, unmarked quotations, names, events in several clauses or whether a loss is permanent. When the distinction matters, use `sense` and provide the measurements directly.

| Meaning | Stimulus fields in addition to text |
| --- | --- |
| Rowan described their own awkward moment | `"speaker":"Rowan","expression":{"subject":"speaker","situation":"embarrassment","intensity":0.8}` |
| Rowan described another person's loss | `"speaker":"Rowan","expression":{"subject":"other","situation":"bereavement","intensity":0.9}` |
| Rowan evaluated the agent's attempt | `"speaker":"Rowan","social":-0.6,"embarrassment":0.8` |
| A loss the agent experiences itself | `"loss":0.9,"cue":"winter-garden"` |

`expression.situation` accepts `setback`, `bereavement`, `separation`, `embarrassment`, `distress` or `celebration`. Intensity runs from 0 to 1. A disclosure by itself does not count as social rejection, a personal reward or a new loss. You can send both an expression and an explicit measurement in the same stimulus.

## How the reaction changes

After attention admits an event, the appraisal combines the signed intensity with its perspective, prior trust, affection, belonging and sympathetic arousal. The product yields `experience.resonance`, a short-lived signal. Negative resonance can build longer-lived `experience.concern`. A positive event can ease it. The two influence affect and the score for connecting. The action still competes against other needs. No physical pain is injected. The language model receives the estimated situation and signed response as separate inputs.

The [comparison report](appraisal.md) places the expression in the social group. Prior trust belongs to history. A contribution from history can therefore be nonzero even if the speaker offered no opinion of the agent. To test the effect of turning off resonance, restore the same starting point and enter `:set limbic.empathy_gain 0`. The default gain is 1 and its allowed range is 0–3. This changes the simulated response while preserving the cue for the language layer.

In the REPL, `:link concern connect 0.5 plastic` adds a trainable influence on social action. Only an operator-supplied reward or a measured action result can train it. An incoming expression cannot assign its own grade. The immediate physical interrupt still has priority.

## Evidence and limitations

[Decety and Jackson (2004)](https://doi.org/10.1177/1534582304267187) describe affect sharing alongside the ability to distinguish one's own feelings from those of another person. [Singer et al. (2004)](https://doi.org/10.1126/science.1093535) report partially shared responses to receiving pain and observing a signal of another person's pain. These motivate the separation of concern, bodily pain and personal loss. The model's coefficients are engineering choices. The studies did not estimate these numbers.

`cargo test --locked --test social` checks direct events, reports about others, false alarms, prior relationships, state migration, recovery, explicit inputs, circuit access and physical priority. These are controlled examples of behavior. They do not measure open-ended language understanding or actual empathy.
