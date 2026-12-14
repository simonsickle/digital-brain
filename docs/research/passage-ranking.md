# Finding a passage that could answer the question

Word relevance and finding the right subject are different problems. For “Where was Marie Curie born?” several schools and organizations ranked above the biography in the [BM25 search](library.md). For “Who was the screenwriter for Mahjong?” a title lookup produced both the game and a film. The relation in the question helps decide which one merits a closer look.

```bash
scripts/library.sh
B=target/release/brain
I=.local/references/dbpedia.idx
$B find "$I" "Mahjong" --title
$B find "$I" "Who was the screenwriter for Mahjong?" --question --limit 3
```

## What the ranker sees

The [subject parser](../../src/research/library/subject.rs) extracts an optional name from a simple question. It has no access to database identifiers. It can miss possessives, unusual phrasing and titles containing pronouns. A user may quote a title to disambiguate it. The [ranker](../../src/research/library/ranking.rs) takes up to twelve name matches and ten BM25 results, merging identical articles. The first three candidates determine how much the reader could see with a budget of three articles.

It computes 21 features, including an intercept. They describe the two lookup ranks, word coverage, locations of the name, length, a parenthetical qualifier, relation cues near the name or in the opening words and interactions between these signals. The cues are a small English vocabulary. For instance, a film credit may say “written by” even though the question uses “screenwriter”. A direct title match and an explicit credit can be more informative together than either alone.

For the pinned DBpedia collection, a [logistic regression](../../examples/common/logistic.rs) estimates whether the passage body contains a listed answer. The unit L2 penalty excludes the intercept. Every candidate from each eligible question contributes one observation. An independent fit in Python agreed with the [Rust coefficients](../../calibration/library.json) to within 0.000001. The model sees no subject identifier, answer key, model reply or grading signal at inference. Other collections use a sum of reciprocal ranks, with a factor of 0.8 on the word rank. These scores have different scales.

## Test on previously unseen subjects

We used the same [PopQA population](token-confidence.md) as the one-pass confidence experiment. We first removed questions whose text already mentioned an accepted answer. This left 2,324 of 2,400 development questions and 1,167 of 1,200 evaluation questions. The fitted coefficients were frozen before collecting the evaluation candidates. All searches used the same archive. Each count is the number of questions with an accepted answer somewhere in the text of at least one retrieved article.

| Retrieval method | First article | First three | First ten |
| --- | ---: | ---: | ---: |
| BM25 | 402 | 524 | 636 |
| Name | 520 | 690 | 829 |
| Combined | 675 | 863 | 955 |

The combined method found a mention in the first three for 74.0% of questions. Relative to BM25 it gained 362 and lost 23, an increase of 29.0 percentage points. The approximate 95% paired interval spans 26.2 to 31.9 points. Against name lookup alone it gained 195 and lost 22, a 14.8 point improvement with an interval from 12.5 to 17.1 points. The intervals use the standard error of per-question differences at fixed fitted weights and assume independent subjects.

Among all candidates the answer occurred at least once for 977 of the 1,167 questions. Some answers are absent from these old abstracts, some have changed, and some correct paraphrases lack a listed alias. In the other direction a distractor can mention an answer incidentally. **These figures measure where to look.** They cannot tell us how often the brain will understand the relationship or answer correctly.

## Reproduce the experiment

Use the checked [PopQA download](token-confidence.md#reproduce-the-comparison) and the local reference installer. This experiment needs no language model or neural reader.

```bash
scripts/library.sh
cargo build --release --locked --example popqa
P=target/release/examples/popqa
R=.local/popqa
I=.local/references/dbpedia.idx
$P passages "$I" "$R/popQA.tsv" 0 2400 > "$R/passages-dev.jsonl"
$P train-ranker "$R/passages-dev.jsonl" > "$R/ranker.json"
$P passages "$I" "$R/popQA.tsv" 2400 1200 > "$R/passages-test.jsonl"
$P test-ranker "$R/passages-dev.jsonl" "$R/passages-test.jsonl"
```

The [experiment](../../examples/popqa/passages.rs) consults the aliases only after retrieving candidates. The output retains ranks, predictors, subject numbers and labels. The evaluator checks the ordering, disjoint subjects and rank bounds, refits only on the development file and checks agreement with the packaged coefficients.
