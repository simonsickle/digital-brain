# Can the fast model recognize a risky factual answer?

The bundled Qwen2.5 0.5B model can report the log probability of each token it emits. A low probability can mean an unusual name, several valid phrasings, or an unsupported guess. [Kuhn et al.](https://arxiv.org/abs/2302.09664) discuss why uncertainty over words can differ from uncertainty over meanings. [Kadavath et al.](https://arxiv.org/abs/2207.05221) study how well a language model can estimate its own correctness and how that calibration transfers. We test an inexpensive signal from one generation.

## What the harness measures

The short factual question path can request token scores with the answer. It requires the local `qwen` profile on the default loopback endpoint, constrained JSON, a single pass, at most 100 characters with a final question mark and no active adapter changes. Detailed mode, private autonomous speech, orienting actions and custom endpoints are outside this profile.

The [Rust reader](../../src/confidence/likelihood.rs) verifies the exact bytes for the complete response, including any character split across tokens. It finds the escaped text of the reply. A token counts once if it overlaps that text. JSON field names, separate delimiters and action tokens have no weight. An incomplete response, missing probabilities, unusable escaping, invalid scores or misaligned bytes give no measurement. The audit retains the count, minimum and arithmetic mean of the log probabilities in `likelihood`. Raw token arrays and alternatives do not enter the checkpoint.

## Reproduce the comparison

Use [PopQA from Mallen et al.](https://arxiv.org/abs/2212.10511), a question set that includes infrequently mentioned people and works. The downloader below pins the source by checksum. Run `scripts/model.sh fast` in one terminal and the following in a second terminal from the repository root. For a short smoke test, collect 10 questions. The full runs read 3,600 questions sequentially.

```sh
mkdir -p .local/popqa
curl -fL https://raw.githubusercontent.com/AlexTMallen/adaptive-retrieval/main/data/popQA.tsv -o .local/popqa/popQA.tsv
echo '9a5227f41bff0e4c331d4a774d946b12f95307892b58f860a9606ef356e6089b  .local/popqa/popQA.tsv' | sha256sum -c -
cargo build --locked --release --example popqa
P=target/release/examples/popqa
$P collect .local/popqa/popQA.tsv 0 2400 > .local/popqa/development.jsonl
$P fit .local/popqa/development.jsonl
$P collect .local/popqa/popQA.tsv 2400 1200 > .local/popqa/evaluation.jsonl
$P evaluate .local/popqa/development.jsonl .local/popqa/evaluation.jsonl
```

* [Population selection](../../examples/popqa/population.rs) groups identical questions, merges aliases for the same subject and removes questions that map to more than one subject. Sort on the 64-bit FNV-1a hash of the question bytes, breaking ties with the text. Retain one eligible, single-pass knowledge question per subject. This yields 11,150 cases for the source above.
* Each run starts each question in a fresh brain. Only the question goes into the model context. The scorer consults the accepted answers after the turn. It records subject ID, sample position, indicators and token aggregates. It does not store dialogue.
* Count a match when an accepted alias occurs as a contiguous sequence of whole, lowercased words in the reply. The paper uses substring matching. Our stricter primary comparison excludes a case if an alias already occurs in the question, if no token score was usable, or if the agent recognized an abstention. Report exclusions in that order. Exact word matching can miss paraphrases and can credit a wrong sentence that mentions the right name.
* [Calibration](../../examples/popqa/stats.rs) fits separate logistic curves for the minimum and the mean, each with one standardized predictor and a unit L2 penalty on the slope. The comparison baselines are the smoothed match rate on development questions and a neutral 0.5. The evaluator rejects repeated subjects, missing positions and overlapping ranges. The minimum log probability is the primary predictor selected during development.
* Brier score is the average squared error between the prediction and the 0/1 match. Smaller is better. AUROC is the chance that a randomly selected match outranks a randomly selected miss, with half credit for ties. Larger is better. The most curious fifth has predictions closest to 0.5. These are different targets. Correctly identifying uncertainty does not improve the generated answer by itself.

Expect some run-to-run variation. Even at temperature zero, CPU execution, prompt caching and batching can change a token choice. A fit on this question distribution needs fresh testing on other tasks or weights.

The report includes approximate 95% intervals for AUROC and for the improvement in Brier score over a constant trained on the same development data. The first uses the two sets of placements from [DeLong et al.](https://doi.org/10.2307/2531595) with half credit for ties. The second uses the standard error of the paired changes in squared error. The normal approximations treat subjects as independent and keep the trained curve fixed. They omit fitting uncertainty and any dependence among questions about related works. Interpret them cautiously for small groups.

## Can the fast model express high confidence?

Even when every generated token is nearly certain, the primary fit on the development sample tops out at about 79%. The highest band starts at 85%. A secondary analysis uses the log odds of the least likely token. For minimum log probability `x` the predictor is `x − log(max(0.000001, 1 − exp(x)))`. It has the same order as the original predictor and the same number of fitted parameters. It can give a very different value near certainty.

We chose this comparison on the 2,400 development questions and fixed the coefficients before inspecting held-out results. The primary test still compares the minimum log probability fit with the development base rate. For the secondary test, compare the paired squared errors to the primary fit on both the 1,200 reserved questions and the capital cities below. Require the lower bound of each approximate 95% interval on improvement to exceed zero before considering a switch. No test-set grades enter either fixed curve.

## Does a shorter factual answer help?

A small model sometimes answers a simple question with the wrong name and an elaborate biography. Compare two instructions to the local Qwen3 4B server on the same **development** questions. Use `scripts/model.sh deep` for this comparison. Run one collection at a time on a small CPU.

```sh
$P collect .local/popqa/popQA.tsv 0 96 --profile detailed > .local/popqa/detailed.jsonl
$P collect .local/popqa/popQA.tsv 0 96 --profile direct > .local/popqa/direct.jsonl
$P compare .local/popqa/detailed.jsonl .local/popqa/direct.jsonl
```

Both arms preserve the full brain context, action constraints, token budget and temperature. The [direct prompt](../../src/cortex/facts.rs) asks for the requested fact or an explicit abstention. A conservative question filter excludes requests such as definitions, explanations or personal recall. Ineligible questions retain the ordinary instructions in both arms.

The [paired comparison](../../examples/popqa/comparison.rs) requires matching subjects, sample positions and echo flags. It removes echoes, then keeps abstentions and malformed outputs in the denominator. It reports both the number of responses containing an alias and the number that consist entirely of an alias. The mean word count of replies without a match and the number reaching twelve words measure how much unverified material a user would have to check. A miss can be a paraphrase. A longer response may be perfectly accurate.

## Changing the subject

[Ovadia et al.](https://arxiv.org/abs/1906.02530) found that good calibration on an in-distribution validation set may not transfer to another distribution. We also evaluate the fixed curve on geography questions, using the [countries database by mledoze and contributors](https://github.com/mledoze/countries/tree/f25f71e68111ea6f28144aa7dd83a56685419057) under the Open Database License. Use the same model and profile as the development run.

```sh
curl -fL https://raw.githubusercontent.com/mledoze/countries/f25f71e68111ea6f28144aa7dd83a56685419057/countries.json -o .local/popqa/countries.json
test "$(git hash-object .local/popqa/countries.json)" = 024ccfbce3a573f28ddf8b8b89c2bb728bfa3d33
$P capitals .local/popqa/countries.json > .local/popqa/capitals.jsonl
$P evaluate .local/popqa/development.jsonl .local/popqa/capitals.jsonl
```

Ask “What is the capital of …?” for entries marked as UN members with exactly one capital in this database. Only that listed spelling counts, with the same whole-word normalization. The database is one source, with its own conventions for spellings, multiple seats of government and disputed capitals. The evaluation measures agreement with this source. Do not refit to the geography outcomes.

## Learning a personal correction

The [fixed curve](../../calibration/fast.json) estimates the chance that a short answer from the bundled fast model mentions a listed answer. Its input is the lowest log probability among the tokens of the reply. The model receives no list of names at prediction time. The assessment records the original curve prediction, the number of previous applicable grades and the score actually issued. A recognized abstention has no candidate and trains no correction. The question, response and original grade target remain distinct from any later findings.

[Guo et al.](https://arxiv.org/abs/1706.04599) discuss learning a mapping from neural scores to probabilities. [Herbster and Warmuth](https://doi.org/10.1023/A:1007424614876) describe sharing prediction weight across experts to adapt to change. This implementation borrows those ideas. The online rule is a design choice for this simulator. It has two predictions for the same answer.

1. The fixed forecast is `p`. For numerical stability it stays between `1e-9` and `1 − 1e-9`.
2. A second forecast `q` adds a learned offset to the log odds of `p`. An initial offset of zero gives the same result. The combined forecast is `p + w(q − p)`, where the personal correction starts at `w = 0.10`. Both forecasts preserve the ordering of items for a fixed learner state.
3. After a grade, update the weight according to how much probability the two forecasts gave to the observed result. The posterior weight is `w × likelihood(q) / likelihood(combined)`. Retain 98% of the posterior and return 2% to the starting mix. A single lucky result cannot permanently switch off either predictor.
4. Update `I = 0.98 I + q(1 − q)` and add `(grade − q) / (1 + I)` to the offset, bounded to [−4, 4]. This is a regularized online Newton step on the intercept. The correction can follow changing performance. A grade for another method, an ungraded response or a reward never trains it.

The `graded_replay` section evaluates these updates in sample order. Each forecast is recorded **before** revealing that trial's outcome. It uses the automated match as a simulated grade. It holds the recorded replies fixed. In normal use it learns from your explicit correctness grades, which may be selective or follow different criteria. The primary held-out results in `minimum` never use evaluation grades.
