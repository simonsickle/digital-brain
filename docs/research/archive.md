# Confidence after searching a large collection

A neural reader can confidently pick a name from a passage about the wrong person. How should the agent express uncertainty after searching millions of articles? The [passage experiment](passage-ranking.md) measured whether the right name was somewhere in the first three abstracts. This experiment grades the whole phrase the brain selected.

## Try it

```sh
scripts/reader.sh
scripts/library.sh
target/release/brain --reader .local/reader --library .local/references/dbpedia.idx chat
```

```text
/research What is the capital of Connecticut?
/self confidence
/research In what city was Matt Hamilton born?
the racing driver
/self confidence
/self gaps
/research Who was the director of The Getaway?
I meant the 1994 film.
/self confidence
/research In what country is Port of Beaumont?
/self confidence
```

The archive gives a strong reading of Hartford. Two articles about Matt Hamilton lead to different places. After specifying the racing driver, the reader found a plausible lead in the biography. These examples require no language model or online search. Citations point to the historical text used at decision time. The current page at a linked site can differ.

## How it decides

[Min et al.](https://arxiv.org/abs/2004.10645) show why a single open question can have several valid interpretations. Here the brain handles a limited case, shared names. [Kamath et al.](https://arxiv.org/abs/2006.09462) study how answer selection and abstention break down under distribution shift. That motivates testing an estimate specific to retrieval and reporting the fraction of questions answered alongside precision.

The [reader](reader.md) starts with up to three passages from the [ranker](passage-ranking.md). For a search using only words it may [check one or two additional passages](prospects.md) when the first estimate leaves room for improvement. An answer must fit within the complete reader window and be a literal range of the source. The [estimator](../../src/research/library/answers.rs) looks at the rank, the reader's preference for that range over abstention, agreement between passages, the form of the question, and the shape and position of the answer. It receives neither identifiers nor accepted answers. Two literals differing only by capitalization or punctuation count as a match after word normalization. Agreement can still reflect a repeated error.

If two name matches give different answers with reader margins above six, the higher-scoring one cannot resolve the ambiguity between them. The agent asks which subject the question refers to when that ambiguity affects its selection. Otherwise it uses the following policy.

| Estimate | Response |
| --- | --- |
| Below 30% | Offer related material without asserting a candidate |
| 30% to under 80% | Label the best candidate as a lead and keep the question open |
| 80% and above | Answer with a quotation and a source |

The conversational route accepts a recognizable subject in a single question. It can also handle some [English questions without a title match](natural.md) using a separate confidence estimate. Prior local sources can already have resolved a question or exposed a conflict. The archive curves are specific to the pinned collection. Other collections retain their own passage-reading estimates. Only an explicit grade scores an earlier response. Finding a later passage cannot silently turn an old guess into a correct grade.

## Resolving a name

In the lab, choose a title under **Self-awareness & research**. In chat, give the full title, its bracketed number such as `[2]`, or a unique qualifier. A year also works if it picks out a single result. The 1972 and 1994 films called *The Getaway* lead to Sam Peckinpah and Roger Donaldson respectively. The agent evaluates a more specific question and remembers the words you actually used.

You can also choose an entry whose title has no qualifier. For example, if the choices are *Carson River* and *Carson River (Western Australia)*, reply `[1]` to choose the first. The reader keeps the competing interpretations in its confidence calculation and only reports on the chosen entry. With the reader disconnected, the agent can still quote the selected article. A choice authorizes no public search and gives no correctness feedback.

The shortcut applies to the latest unresolved lookup in the same local collection. Make the choice as the next anonymous utterance within 30 simulated minutes. If the conversation moves on, ask the full question again. Stream clients can use the titles in `clarification_titles` with the latest finding's minute and question.

```json
{"op":"clarify","minute":421,"question":"Who was the director of The Getaway?","title":"The Getaway (1994 film)"}
```

After the experiment below we added a title check for dated editions of films, books and songs. It checks up to twelve title matches before limiting the reader to three passages. It offers up to three editions and will skip a qualified answer if the reader picked an article without a title match. The table measures the original reader and ambiguity rule. It does not count any gains from the extra check or the user's reply.

## Checking the kind of place

The reader can find a real place in a relevant article and still answer the wrong question. In development it proposed “Texas” at 91% for the Port of Beaumont and “Pennsylvania” at 88% for Philadelphia. Both questions asked for a country.

The agent now checks a proposed country or city against a second entry with that exact title. If the opening definition clearly describes another kind of place, the agent withdraws the candidate, quotes both passages and reports partial knowledge without a numeric answer score. It keeps the question open. A new lead does not inherit the confidence of the withdrawn answer.

This [check](../../src/research/category.rs) recognizes a small set of English question forms and definitions. The word “state” alone is ambiguous. A U.S. state and a sovereign state have different meanings. The check skips unclear descriptions and does not resolve shared place names. The examples above are regression checks from development. The aggregate evaluation below predates this additional rule.

## Measurement

We used the same 2,400 development and 1,200 evaluation subjects as the [PopQA study](token-confidence.md). We grouped and selected questions before retrieval and kept one question per subject. We excluded 76 development questions and 33 evaluation questions containing an accepted alias. Each remaining development question supplied three candidates. We fit regularized logistic regression on those 6,972 rows. A row is positive when the entire normalized answer equals one of the accepted aliases. The ranker and answer estimator share development subjects. The evaluation subjects were reserved for testing both.

To choose the inputs, we compared 23 and 40 predictors using five folds by question position modulo five. The 40-predictor version selected 1,150 exact spans across the 2,324 development cases and had a Brier score of 0.1697, compared with 1,140 and 0.1789. The ranker was already fitted on development data, so those comparisons only guide model choice. We fixed the estimator, ambiguity check and threshold before testing on new subjects.

## Held-out results

Both methods saw the same passages. The baseline selected the span with the highest single-passage SQuAD estimate. The table includes every eligible question before the threshold or ambiguity rule. [Full results](archive-results.json) include confidence groups and uncertainty intervals.

| Selection method | Exact answers | Exact rate | Mean estimate | Brier |
| --- | ---: | ---: | ---: | ---: |
| Single-passage margin | 497 / 1,167 | 42.6% | 70.6% | 0.3238 |
| After retrieval | 541 / 1,167 | 46.4% | 47.5% | 0.1699 |

Selection changed on 301 questions, gaining 69 matches and losing 25. The resulting gain of 3.77 percentage points has an approximate 95% paired interval of 2.16 to 5.38 points, using the standard error of the differences at fixed coefficients and assuming independent subjects. The Brier scores measure the error of each method's prediction about its own selection. Part of the difference can come from changing the candidate.

| At the 80% threshold with ambiguity check | Answered | Coverage | Mean estimate | Exact rate among answers |
| --- | ---: | ---: | ---: | ---: |
| Single-passage margin | 519 | 44.5% | 87.9% | 306 / 519 (59.0%) |
| After retrieval | 197 | 16.9% | 89.3% | 174 / 197 (88.3%) |

The new estimate was more selective. It still made 23 exact-match errors at or above threshold. The Wilson 95% interval for its precision is 83.1% to 92.1%. The subject parser recognized all 197 of these questions. The model detected competing readings on another 168 questions. Below the threshold it had many useful leads. Excluding the conflicting cases, 252 of 474 candidates between 30% and 80% matched an alias.

Aliases can omit valid phrasings, alternative spellings and honorifics. Some questions have multiple reasonable readings. A match can reward a coincidental name or a stale fact. The collection and PopQA also draw on related encyclopedia material. These numbers apply to the specified extraction task on these articles. They do not estimate general knowledge, source truth, or the success of an entire conversation.

## Reproduce

Install the reader and library as above and use the [checked download](token-confidence.md#reproduce-the-comparison). Expect several minutes of CPU work. The example saves numeric predictors and labels without copying the passages into the result.

```sh
cargo build --release --locked --example popqa
P=target/release/examples/popqa
I=.local/references/dbpedia.idx
R=.local/popqa
$P read "$I" .local/reader "$R/popQA.tsv" 0 2400 > "$R/read-dev.jsonl"
$P train-answers "$R/read-dev.jsonl" > "$R/answers.json"
$P read "$I" .local/reader "$R/popQA.tsv" 2400 1200 > "$R/read-test.jsonl"
$P test-answers "$R/read-dev.jsonl" "$R/read-test.jsonl"
cargo test --locked --release --test archive -- --ignored --test-threads=1
```

The evaluator checks for disjoint subjects and refits using only development readings. Verify `matches_packaged_fit` in the report. Floating-point results can vary across CPU kernels.
