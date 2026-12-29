# What is left after a week?

Hear a fact once and most of it is gone the next day. Hear it four times in four minutes and it feels secure, yet a week later four hearings on separate days would have served you better. The simulator's long-term memory now follows these patterns. Every number here comes from the program. No person was tested.

## What was wrong

A memory used to carry a strength that sleep changed by hand-picked steps. Each REM phase added 0.04 to one stored trace, a repetition added 0.13 whatever the gap, and a trace older than a day lost 3% on each entry into NREM. With few traces in store the replays won. A fact heard once, never mentioned again, rose from 0.40 after the first night to 1.00 within a week. The agent learned by sleeping, and it could not tell cramming from practice.

## How a memory fades

A trace keeps a short list of exposures. Its activation is the sum over them of `age^−d`, with age in minutes and at least 1. The [implementation](../../src/memory.rs) shows this value in `strength`, clipped to [0, 1].

* **Forgetting.** A first exposure has `d = 0.167`. That gives 0.606 after 20 minutes, 0.297 after a day and 0.167 after 31 days. The four learners tabulated by Murre and Dros, Ebbinghaus among them, saved 0.51, 0.31 and 0.18 on average.
* **Spacing.** A repetition gets `d = 0.167 + 0.232 S`, where `S` is the activation just before it. What is still fresh gains little that lasts. Unlike the cited model, `d` stops at 1.
* **Rehearsal.** When the agent chooses to reflect on a stored memory, the recall counts as an exposure with `d = 0.167 + 0.05 S`. Remembering slows forgetting more than hearing the same thing again. The observation's date and its count of hearings do not change.
* **Emotion.** The decay is multiplied by `1 − 0.15 × salience`. A moving event starts no stronger than a dull one. The gap opens with time.
* **Sleep.** A minute asleep adds 0.1 minutes to the age of a memory.
* **Dreams.** REM still picks memories for its imagery. A replay is not an exposure and leaves strength and count alone.

A trace holds eight exposures. When a ninth arrives, the second oldest is folded into the first, as a multiple of it that preserves their joint activation a month later. For thirty daily repetitions the result stays within 10% of the full sum over the next month. When more than 128 traces compete, the brain drops the ones with the least activation left a month from now. Going by current activation would let an afternoon of small talk push out everything from the day before.

There is no threshold below which a memory is lost. Word overlap still dominates retrieval, so a weak trace is found whenever it is the best match. Activation breaks ties and decides what survives a full store.

A state file from an earlier version has a count and one date per trace. It is read as that many hearings in one sitting, which assumes no benefit from spacing. Impossible histories are rejected on loading.

## Before and after

One fact, “The copper kettle belongs to Orla”, told to a fresh brain at noon. The brain sleeps every night. Strength runs from 0 to 1.

| Case | Before | Now |
| --- | ---: | ---: |
| Heard once, 1 day later | 0.40 | 0.33 |
| Heard once, 7 days later | 1.00 | 0.24 |
| Heard once, 31 days later | 1.00 | 0.19 |
| Four times in four minutes, 7 days later | 1.00 | 0.28 |
| Four times on four days, 7 days later | 1.00 | 0.51 |
| Heard at 9:00, 12 waking hours later | 0.16 | 0.34 |
| Heard at 21:00, 12 hours later with a night between | 0.40 | 0.41 |

Without any sleep the four crammed hearings lead ten minutes after the last one, 1.43 to 1.05. After a week the spaced ones lead, 0.46 to 0.24.

```sh
cargo test --locked --test forgetting
```

## Limits

* The best gap between two hearings is too long for a distant test. For a test after 350 days this rule prefers a gap of 138 days. Cepeda and colleagues found three to four weeks.
* Berres and Erdfelder found a moderate benefit of sleep, smaller after correcting for selective reporting, and argue for several causes. The factor of 0.1 expresses only shielding and applies to every memory alike. The exponent was measured over ordinary days with nights in them, so counting sleep again makes the simulator forget a little too slowly.
* The exponent comes from people who learned lists of syllables by heart and then measured how much faster they could relearn them. A sentence heard once is a different task. The scale of activation is not a probability of recall.
* The reduction for emotion and the smaller penalty for retrieval are chosen to match the direction and rough size of the reported effects. They were not fitted to a data set.
* The folded tail is approximate. After a thousand daily hearings the activation is 1.4 times the full sum a week later and 1.7 times half a year later. Either is clipped to 1.

## Research basis

[Murre and Dros (2015)](https://doi.org/10.1371/journal.pone.0120644) replicated the forgetting curve of Ebbinghaus. Pavlik and Anderson (2005) proposed that activation at the time of practice raises the decay of the new trace. [Cepeda and colleagues (2006)](https://doi.org/10.1037/0033-2909.132.3.354) reviewed distributed practice, and [their 2008 study](https://doi.org/10.1111/j.1467-9280.2008.02209.x) mapped the best gap for delays of up to a year. [Rowland (2014)](https://doi.org/10.1037/a0037559) compared testing with restudy. [Yonelinas and Ritchey (2015)](https://doi.org/10.1016/j.tics.2015.02.009) argue that emotion slows forgetting. [Berres and Erdfelder (2021)](https://doi.org/10.1037/bul0000350) reviewed sleep and episodic memory.
