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
