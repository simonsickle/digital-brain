# A familiar blank

You can recognize the topic of a question without remembering its answer. After an unsuccessful recall, this simulator estimates how much of the question feels familiar and how many related details are still accessible. The feeling can make a search worthwhile. Only an actual answer gets an answer score.

## Try it

Use a fresh session with the built-in speaker. The [example](../../scripts/familiarity.jsonl) uses fictional people and objects.

```sh
target/release/brain run < scripts/familiarity.jsonl
scripts/reader.sh
target/release/brain --reader .local/reader run < scripts/familiarity.jsonl
cargo test --locked --test familiarity
cargo test --locked --release --test familiarity -- --ignored
```

1. The agent hears “The copper barometer stood beside the library window.” The next question asks who designed it. The agent has no candidate answer.
2. The statement contains two of the three cues in the question. The agent recognizes “copper” and “barometer”. Neither supplies the designer. Curiosity about an absent answer is 14%. The related details raise interest in pursuing this question to about 82%.
3. The first autonomous thought can reread the observation. The quote refers to the right object. It gives no name. The second thought can ask for a clue. A competing need, an available source or a request for clarification can take priority.
4. “Lena Wren designed the copper barometer.” This new statement makes another check possible. The optional reader can extract the name and cite who said it and when. The quotation path alone can show the new statement. Either path leaves the original answer ungraded.

For a control, replace “copper barometer” in the **first** statement with “brass clock”. The original answer score remains empty in both runs. Only the familiar question evokes the extra interest and request. The test also compares the felt information gap, the interest channel of affect and what can be reported to the user.

## How it works

The [recall calculation](../../src/research/familiarity.rs) runs after delivery of a factual answer with no candidate. The perceptual reflex does no memory search. In the ordinary anonymous conversation, the brain considers complete, earlier, attributed statements. It excludes its own responses, questions, imagery, unattributed events, other speakers and truncated summaries. It uses the same task and personal information filters as [observation checks](../../src/research/observations.rs).

* **Cue familiarity** is the largest fraction of distinct content words found in one eligible statement with at least one additional detail. The agent needs at least two of the question's terms in that statement and at least half of all terms. It considers questions with 2 to 16 distinct normalized terms. A small bit mask stores the positions of recognized question terms. The request for a clue can quote two of those words without disclosing unrelated parts of the memory.
* **Accessibility** uses the four most recently heard distinct content words beyond those cues, across the matching statements. Each contributes `0.25 / (1 + age_in_minutes / 2880)`. A repeated word refreshes a single contribution. A trace without a recorded speaker or with a clipped ending contributes nothing.
* **Intensity** is the square root of `cue_familiarity × (0.5 + 0.5 × accessibility)`, capped at 0.96. This is an engineering choice for a subjective scale. It has no interpretation as a probability of being correct. Accessibility of at least 0.50 and intensity of at least 0.70 can prompt a request for a clue after a preliminary check. With less access the question can still feel interesting.

The experience belongs to the failed attempt. It can increase interest and the salience of the memory of the question. A request spends the extra urge once. A relevant new statement can cue one more check, which must retrieve the actual text again. A grade or dismissal retires the signal. The stored familiarity value has no path to a correct grade, an approved network search or an increase in the probability assigned to a candidate. A familiar falsehood can attract attention too.

The wording of a clue can affect the reader. See [Who made it?](attribution.md) for a test with a year, a second question and conflicting sources.

## Research basis

[Koriat (1993)](https://doi.org/10.1037/0033-295X.100.4.609) proposed that the feeling of knowing can arise from access to pertinent information, including wrong information. [Koriat and Levy-Sadot (2001)](https://doi.org/10.1037/0278-7393.27.1.34) found that cue familiarity can gate the influence of accessible details. [Brooks, Yang and Köhler (2021)](https://doi.org/10.1080/09658211.2020.1867746) linked feelings of knowing following retrieval failures to choices about what to study again. [Brooks and Köhler (2025)](https://doi.org/10.1016/j.concog.2025.103829) also examined satisfaction after seeing the answer. [Lee et al. (2026)](https://doi.org/10.1016/j.actpsy.2026.106508) report stronger curiosity when a missing fact feels closer to retrieval.

These studies motivate a behavioral test. The word overlap, time scale and thresholds here are design choices. The tests measure changes in a simulator's actions and reports. They do not establish what a human participant would feel or whether the system has subjective experience.
