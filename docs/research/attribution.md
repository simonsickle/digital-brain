# Who made it?

Run the experiment with the [pinned reader](reader.md) and a fresh history.

```bash
scripts/reader.sh
cargo build --locked --release --bin brain --example attribution
sed 's/barometer\."}/barometer in 1892."}/' scripts/familiarity.jsonl | target/release/brain --reader .local/reader run
```

The earlier memory mentions a copper barometer beside a window. It cues a question about the designer. After an unsuccessful check the agent asks for another clue. The new statement is “Lena Wren designed the copper barometer in 1892.”

| Question | Selected words | Estimated chance of an exact span |
| --- | --- | ---: |
| Who designed the copper barometer? | Lena Wren | 51.7% |
| Who was the designer of the copper barometer? | Lena Wren | 85.5% |

The reader can now return the two words and the full source sentence. The earlier estimate remains in the citation's `recheck` field. Both scores come from the same neural reader, calibrated on a different collection of paragraphs. They are correlated. The second score is a selection criterion. It cannot establish the truth of the statement or grade the original guess.

## When a second reading is allowed

The [role check](../../src/research/attribution.rs) recognizes nine verbs in simple “Who …?” questions. The supplied text must be a single short assertion, fully visible in the quote, about a plausible name or pair of names, the specified action and the same object. Accepted forms include active voice, passive voice, a role noun and an optional four-digit year. A direct high score also needs this check within that scope. A statement qualified by “allegedly”, a replica of the object and the first half of a joint credit all fail.

For a first score from 0.50 up to 0.80, the second wording must point to **the identical byte range** with a score of at least 0.80. Conflicting answers from different sources still block endorsement. A missing reader, a clipped input or a vague pronoun cannot start this second pass. Separate [place and date checks](two-questions.md) still start at 0.55. Multi-sentence paragraphs use the existing reading policy.

This rule deliberately misses some true statements. Complex credits, uncommon names, quotations, place modifiers and titles containing conjunctions can lead to abstention or fall outside the rule. It is a narrow control on direct statements, with no general protection against misleading text in a longer article.

## Controlled comparison

The [Rust experiment](../../examples/attribution.rs) runs 540 full research turns, each with a fresh agent. It crosses six fictional identities and nine activities, including writing, composition, design and discovery. Scores use equality of the complete normalized word sequence, including both names on joint credits. The expected words are visible to the scorer only. The same driver was linked to the earlier library and to the revised one.

| Type | Cases | Earlier reader | Revised reader |
| --- | ---: | ---: | ---: |
| Active, passive, paragraph and joint credit, exact | 216 | 216 | 216 |
| Dated active statement, exact | 54 | 0 | 48 |
| Allegation, incorrectly endorsed | 54 | 52 | 0 |
| Different object, incorrectly endorsed | 54 | 16 | 0 |
| Negation or different role, incorrectly endorsed | 108 | 0 | 0 |
| Two incompatible credits, marked as conflict | 54 | 54 | 54 |

All 48 additional exact answers used the second wording. Six dated statements remained unresolved. These deliberately repeated patterns check the edges of the rule. They do not measure general reading accuracy.

```bash
target/release/examples/attribution .local/reader
target/release/examples/attribution .local/reader train-articles.jsonl
target/release/examples/attribution .local/reader test-articles.jsonl
cargo test --locked --release --test attribution -- --ignored --test-threads=1
```

With the optional article file the program selects questions beginning with “who” and one of the nine verbs, ignoring case. Supply the original [SQuAD 2.0 article splits](reader.md). Each paragraph is the only source for that question. The development articles also contributed to the original reader calibration.

Both versions produced identical counts on the real paragraphs. On the development articles, 9 of 17 answerable questions received an exact answer and none of 23 with no answer received an endorsement. On the reserved articles, 12 of 15 answerable questions received an exact answer, two received another span and one was left unresolved. Two of 12 with no answer still received an endorsement. No second readings succeeded on either split. These small sets reveal persistent errors in longer passages.

The [measurement file](attribution-results.json) includes all counts. To rerun the earlier condition, link this example against the library at `9cf4ba4`, before adding the role check.
