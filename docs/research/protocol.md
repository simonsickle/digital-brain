# Evaluation plan

Recorded before the first generation in this round. Compare the original and revised executable on the same public GSM8K test rows. Choose 48 distinct rows by (173 + 811 i) mod 1319 for i from 0 through 47. File SHA-256 3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14. Use the original deep model and model settings as baseline. Start a fresh brain per row. Send only the question and a fixed request for the final number. Score integer equality allowing the limited presentation normalization in examples/paired.rs. Count failures, abstentions and non-numeric replies as misses. Keep all rows including slow calls. Log wall time. Compare paired wins, regressions, accuracy and latency. Use training data or generated cases for development. Keep evaluation answers out of development. This small fixed sample cannot establish general intelligence, independence from model pretraining, or statistical superiority on its own.

Frozen baseline Linux binary SHA-256 db307cb2560b0e1b65f840b5cef150a80c50d2da43f9a0311268548f9d94a470.

## Attention control

The first comparison (saved in `matched-initial.json`) used seeds 0–63, blocks of 32 trials, seven mask levels, and a fixed controller retrospectively given the same mean target gain per block. At stronger masks the initial adaptive controller often lost. The revision will estimate required gain using sensory magnitudes, past channel estimates and the previous miss rate. Evaluate on fresh seeds 1000–1063 under the same schedule. Save every level and compare against both the fixed baseline and matched mean-gain control. Indicate when the gain limit prevents reliable recovery. Sequences share the same simulated plant, rule structure and distributions. They are engineering tests, with no human participants.

The second attempt (`matched-estimate.json`) increased hits for medium masks but again lost to the matched control under strong masking. A test also found that next-focus forecasts ignored the agent's previous corrective gain. For the third attempt, include prior control in that forecast. Choose gain by maximizing predicted probability of beating the competitor less a quadratic effort cost. Keep the lower and upper control limits. Use seeds 2000–2063 at every previously specified level. For a further stress condition draw masks independently each trial with new seeds and compare with the same controls.

## Frozen quantitative candidate

Before inspecting the 48 baseline outcomes, freeze the revised Linux evaluator target at SHA-256 `d6a2cd5c8dbd38cc52eebc8aa2477c57a57e82cf5ef767c34f3ce5e88c412520`. It uses the existing local Qwen3-4B-Instruct-2507 Q4_K_M. Development used the first six training rows of the corresponding permutation modulo 7473. A separate arithmetic program and calculator expression go to the closed Rust evaluator. A third request can adjudicate discrepancies or missing translations. A grade does not enter the next question. Record both programs' operational failures in the main comparison. Also report a complete-case sensitivity check that excludes explicit transport errors. That subset is post hoc and secondary. Includes overhead of starting the CLI process and serializing the resulting state. CPU scheduling and background builds can affect times. The binary predates the 0.2.0 package version change. Its recorded hash identifies the exact tested executable, not a reproducible-build guarantee.

## Source monitoring

Use a separate simulation with 512 previously unseen trials from seed 7301 per condition. Give every test agent the same rested body and transfer only the trained source observer. Randomize vividness and clarity. Half the trials request imagery and half present a visual signal. On every second visual trial, first imagine the same item and then present it after a variable delay of zero to five further minutes. All arms receive identical inputs. Compare strength alone and strength plus intention, before and after four training sessions with delayed supervision at NREM. Count misses separately, report Brier error, binary choice accuracy at 0.5, and accuracy and coverage when requiring model probability outside (0.32, 0.68). Use explicit software provenance for scoring. This tests an artificial event distribution with a deliberately informative command trace. It is not a human psychophysics replication.

## Additional comparisons after the first GSM8K sample

The initial sample of 48 is now development data. All three regressions arose on conflicting quantitative derivations with no usable review. Keep this result available. For a fresh paired check use the next 96 indices, i from 48 through 143 in the original permutation, without inspecting their questions or labels during development. Use the same baseline hash and evaluation rules. Alternate run order on successive pairs to reduce time-order bias. Test a hybrid using the original independent language path when the mathematical representations conflict or the interpretation is uncertain. Compare paired accuracy, regressions, median and 95th-percentile latency and estimated confidence. Treat multiple evaluation rounds as exploratory, including exact two-sided McNemar tests.

For broader reasoning, use BIG-Bench Hard logical deduction (three, five and seven objects) at revision `9ee07bd481feebf959a6b59d61ea57bdcf30964d`. Exclude the first eight examples of each set for format development. The solver receives the question and options only. Compare the original binary and revised executable on 12 fixed rows per set, index 8 + ((49 + 101 i) mod 242) for i from 0 through 11. Ask for a single letter, score exact matches after removing whitespace and basic punctuation, and count failures. Also report local solver coverage and accuracy across all remaining 726 rows, with unparsed examples counted as misses. These are grammar-constrained tasks. Use the evaluator only for testing. Do not copy the benchmark data into the repository.

The ranking run uses the frozen CLI at SHA-256 `6c0f1b0beea694b0ec202dd83d2db9ec0bd40094a02567ca7f33e66efdce44c2` and offline evaluator at SHA-256 `7f61384f6dcbc04dda02a35d9baa9a055a6f528672df42d07d484c23ae43ecfd`.

The next 96-question math comparison freezes the revised binary at SHA-256 `3cc911da546265669ea05a1485dabd161d298258d80e2852053f99f4685612ea`. If formulas conflict, fail or reduce a long multi-stage narrative to a single operation, it can request a blind language check with a draft and verification. When the check contradicts the formulas the answer remains provisional. A missing check preserves any viable candidate. Classify a clear lack of information as an abstention. If limited to one pass the check is skipped. Use the same local model, no training, a fresh state and the original scoring rules. A new brain has no previous grades and cannot yet report a calibrated probability. Stratify outcomes by evidence type instead. For a secondary analysis, reconstruct successive route-specific forecasts using only earlier labels, Laplace smoothing and the same update rule as the agent. Compare Brier errors with a single pooled running rate.

Before the 96-pair run, the deep server reached approximately 12 GiB resident with its default 8 GiB prompt cache. Restart the server and cap that cache at 256 MiB for both arms. Use the same GGUF, llama.cpp build, context, threads, schema and temperature. Cache and thread scheduling effects are still possible. Model-independent experiments can run at low CPU priority in the background.

## Perspective taking and false beliefs

Use [Le, Boureau & Nickel's ToMi](https://aclanthology.org/D19-1598/) generator at `dea2bca9b366c41cdab0bd717353cc02453e193e`. Use Python 3.12.14, NumPy 2.3.5, `PYTHONHASHSEED=0`, `-n 999 -s 71341`, and generate train, validation and test in sequence. Development uses the training stories only. Freeze the solver before testing. Score all 999 test stories with 6 questions per story. Report fractions for question types and for all six answers correct together. Give the solver the story and a single question at a time, with line numbering, labels and trace file withheld. Count rejected syntax and unknowns as errors. Compare with an observer who shares all moves with everyone and with an observer that stores individual views but assumes that everyone else sees that same view. All three conditions get the same event parsing and update opportunities. Test new interventions, including private messages, hidden changes and reversed names, separately. The generator's story-type tags can disagree with the actual knowledge pattern. Classify failures by question and by answer divergence from the current location, not by that tag.

The first 384 development stories exposed a grammar miss for a character whose room was stated without an entry verb. Adding that form resolved all rejected training items. The solver remains committed to witness-based propagation even when a training label conflicts with it. Freeze the Rust module at SHA-256 `a1fc34dad4dcf798f25402a44b0ba962da74f452575215e1ee648cc8a6c3d731` and scorer at `fa7c49f48c833cb8cdd1e932a9e95cb11258f39e57a9803414b31f52850481b4`. Development file SHA-256 `6cb206d8404893338f6548698c6090b6c38e3b631c72642a7a6b60f91374a9a5`.

## Simulated reaching and causal inference

Run two deterministic simulations. No human participants, tuned thresholds from human behavior or physical robots. The test environments know the actual positions and causes. The estimator receives sensory samples and declared uncertainties only. It predicts the consequence of each movement before feedback.

1. Seed 579054, 4,096 fresh agents. Balance whether motion follows the command and independently whether an image follows the hand. For commanded motion add Gaussian noise to the issued command. For other motion draw an independent position. Use variable sensory noise, uniformly distributed timing offsets and overlapping temporal contingencies. Run the identical measurements through three estimators, one inferring a common cause, one always combining positions by precision and one ignoring vision. Compare hand position mean absolute error, source accuracy and control attribution Brier error. Report failure cases for unrelated images with small timing offsets. A constant probability of 0.5 corresponds to Brier error 0.25 on either balanced task.
2. Seed 819772, 128 sessions of 48 movements. Use unknown affine mappings from command to actual position. At movement 25 switch from reduced gain to increased gain and reverse the bias. Present an unrelated image on one in four trials. Compare adaptation with frozen default mapping, mandatory fusion, and proprioception alone. The physical distance between the target and the actual hand is the outcome. Compare the first 4 and last 8 movements of each block. Match initial targets and noise across controllers even when their different responses change actual positions. Keep failures and disclose whether the integration policy beats every control.

These are engineering tests of prediction, action and self-attribution. Their labels do not measure a feeling of ownership.

### Learning after an unexpected change

The single mapping learner did worse over complete sessions than never learning. It discounted large errors as external movement. Follow up with a bounded distribution over candidate starting times of the current mapping. Each trial has a 0.025 prior probability of a new mapping, independent of its ordinal. Keep the six most likely hypotheses. Compare with the original (change probability zero), frozen, full visual fusion and proprioception conditions on identical random draws.

Use 256 new 48-movement sessions, seed 293516. Run a stable low-gain condition and a condition with the original gain and bias change after a uniformly drawn 12–35 movements. Use the same draws and window boundaries in both conditions. Score actual target miss over the session, the eight movements just before the potential change, the four immediately after, and the final eight. Use paired differences of whole-session means and their standard errors across independent sessions. Keep and report any regression in the stable condition. The change location and truth never enter the learner. Also check delayed interference and a single bad reading after practice.

## Multi-step open-world inference

Use Allen AI's [ProofWriter](https://allenai.org/data/proofwriter) archive V2020.12.3, SHA-256 `bbc5694901e8306d0bd659aa1ad53ccfd02c201864f4b320ffa3777827d1fc26`. Develop on the OWA depth-5 training and development files. Freeze the prover, English parser and scorer before accessing test contents. Score every test question and separately every single-fact abduction problem from the corresponding OWA depth-5 files.

* Parse the English theory and one English query. The missing-fact file provides the theory as separate sentence texts. The prover never sees labels, proof hints, depth, machine representations or IDs. Count malformed and over-budget items as misses.
* Score the fraction correct on True, False and Unknown, overall and by provided depth. Under the open-world semantics failure to prove does not entail the opposite. Also count entire theories correct and compare against the same parser using only directly asserted facts or at most one rule application. For every proof, independently match the source facts and cited rule applications, variable bindings and sign. Count invalid certificates separately. These checks establish validity relative to the parsed theory.
* For abduction, compare sets of single additional facts that would prove the target. Exclude the query itself. Require an independently verified proof and retain the original theory unchanged. Report exact set matches, exact matches on nonempty gold sets, micro precision and recall. A solver that always answers with the empty set is the baseline. Document any divergence between the dataset's notion of an admissible hypothesis and the agent's.
* Also test unseen names, multiple interacting variables, explicit contradictions, cycles, changing a premise, unsupported language, invalid proof references, and resource exhaustion separately. No test-derived parser changes are counted as held-out results. This is a synthetic restricted English task, without LLM calls. It does not demonstrate open-domain truth verification.

The development split scored 10,190/10,190 deductions and 3,572/3,572 exact abduction sets. Freeze these SHA-256 values before extracting the depth-5 test files.

* `mod.rs` — `cb2048a7979f08353c7cea107c70aaabf23eddd04762c6d03896e1b9a71a2e5a`
* `english.rs` — `2d23bd8530a8ce40e40bc5d8614dc674546b9f7d3582484e1f13e6fbecbd60e1`
* `proofwriter.rs` — `b2c7b8a08c19e8c0bb8fd06fbb0997eaa89d7103000e6c07a2e6703ed2f73572`
* `proofwriter` — `e56c7cc99bf55da86f73f8bc1a31c61e775945badeeca607ff59daa14c23b9fd`

## Paraphrases and rule direction

The OWA NatLang files contain human rewrites along with the original synthetic statements. Use only the provided crowdsourced sentence strings as input to the reader. A question is already in controlled language. Never supply the original rules, facts, question IDs, mappings, depths, answer labels or canonical vocabulary assignments from a test row. For this split derive the shared list of names and properties once from the canonical training statements. Supply only that vocabulary to all readers. Use each sentence as a unit, without treating a semicolon within it as an extra boundary. Include all questions, malformed examples and abstentions in the denominator. Report accuracy, coverage, precision and recall for missing premises, and all-questions-correct per theory.

During inspection of the training data, all 10,420 rule sentences had their conclusion as the final mentioned property. This makes an always-last reader a necessary control. Compare it with the averaged perceptron trained on the project's own small set of contrasting phrase examples. A rule contains no recognized name and two or more properties. A sentence about a recognized individual asserts its mentioned properties. This specific task includes positive unary premises only. Mark unsupported inputs as rejected. Do not silently drop a sentence from a theory.

Run two controls on the same test rows. First replace every name and property with a fresh opaque symbol while supplying the corresponding vocabulary. Second, generate meaning-preserving inversions by taking the independently recognizable clauses of sentences beginning with “if” separated by “then” and placing the consequent first, separated from the condition by “if”. Apply transformations using only input text. Score the affected theories separately. If the number of usable if-then inversions is small, report it. Do not count these variations as independent observations. Keep the test labels untouched. Evaluate learning from user-supplied rule corrections separately using novel link words and new properties.

A separate correction experiment uses 256 invented link words. A local convention makes the first property the conclusion for half of the words, and the last property the conclusion for the rest. Each receives one lesson with the same pair of training properties. Present the links in a fixed shuffled order, then assess direction with fresh properties and an unseen filler phrase. Score the initial reader, the reader taught the correct convention and a reader taught a shuffled convention. Measure retention of a small fixed set of familiar connectives before and after teaching. No answer grades, vocabulary entries from the test split or language model requests take part in this experiment.

There were 2,154 correct answers out of 4,004 development questions with 2,160 attempted. In the development lesson sequence, a minimal winning score led to 251/256 correct. Requiring a gap of 16 score units after teaching led to 256/256 on that same sequence. Freeze the reader and the NatLang evaluation now. Keep the underlying prover and claim parser from the preceding experiment. SHA-256 of the frozen files follows.

* `src/semantics.rs` — `d15fa14411713af4c022d23c12ae134ef8a8d6cfecf6d04acea50b47031668ae`
* `examples/notes.rs` — `d830a2dbba21fb93bae9118e415891147035b28618afae1553771d280ee317e7`
* `calibration/relations.txt` — `abcfc54b9eda96e0a885152c83e4d89419a66f2f592e0016430f934d898a1862`
* `target/debug/examples/notes` — `a7cfe9caad4532d4c29e4da57f3e625baf39ed9b406f2409874cb87a69cae04c`

Also assess the frozen correction algorithm independently on eight fresh, balanced sequences of 1,024 random word strings, reporting accuracy after 64, 256 and 1,024 lessons in each sequence. Use prefixes of the same sequence. Pair words with opposite conventions, randomize within each pair, and use a second, independent set of label choices as a control. Read each learned link again in a different sentence with different properties. Compare with zero lessons and report failed updates. Feature collisions and shared filler words can interfere as the lexicon grows.

## Choosing informative interventions

Use eight simulated switches that are normally driven by the same input and a light that copies one of them with independent noise. The eight explanations differ only in which switch drives the light. Under passive observation the models are indistinguishable. Provide a passive test and 14 interventions that set all switches to a pattern or its complement. Use the seven nonconstant binary parity partitions of the eight switch positions. The world returns just the measured light state. The selector sees the candidate predictions but never the correct model.

Compare greedy information gain against passive observation, random intervention with replacement and a fixed rotation of three binary partitions. Draw 512 worlds per noise level, with each correct model used 64 times in random order and common independent noise draws across methods. Freeze seed 52781 and noise levels 0, 0.15 and 0.30. Report the fraction of correct highest-probability choices and the multiclass Brier score after 3, 6 and 12 measurements. Ties go to the last equal candidate in list order. If no test can distinguish models, retain the current posterior. These are controlled experiments where the true mechanism is among the hypotheses. Test impossible observations and invalid model sets separately.

## Seeking evidence and estimating knowledge gaps

Use the [BEIR SciFact archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip), SHA-256 `536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165`. All 5,183 articles form the index. Use only the training qrels for development. Rank for each test claim using title and abstract text. Do not supply article IDs, grades or query metadata to the ranker. Score all queries with judgments, with a simple count of distinct matching content words as the control. Report recall at 1, 5 and 10, nDCG at 10, and reciprocal rank truncated at 10. Retrieval of the cited article does not decide whether a claim is true.

Use the [SQuAD 2.0 public development file](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json), SHA-256 `80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8`, for a separate estimate of whether one passage addresses a question. This project uses its own split of the public development data. Count articles from zero. Hold out every third article beginning with index zero. Fit a small classifier on the remaining articles. The reader sees only the question and paragraph. Training can use the answerability flag. Test answer texts, offsets, flags and other annotations are for scoring only. Compare with the constant training frequency. Report Brier score, AUROC, balanced accuracy, precision and coverage at thresholds 0.5 and 0.8, and how often selected quotations contain a reference answer. Count missing and unsupported passages. Finding a string in a quotation does not show that the question has been answered correctly. Keep the two benchmarks separate, without tuning on held-out results, remote search or LLM inference.

Development on the 809 judged training claims gave 0.689 nDCG@10 for BM25 and 0.537 for overlap. The lexical support classifier achieved 0.660 AUROC on the 7,990 fit questions, only five forecasts above 0.8. Freeze the two lexical estimators and scorers at these SHA-256 values before accessing any held-out labels.

* `src/research/index.rs` — `367275fe9472529ce9569806239cea6e766bd830c61ffaca2ed7df5ed18b134f`
* `src/research/support.rs` — `fe94570b1c48ac62255f3ceedc81dc4f90079c7e0374b05eb206bedceee1c6ba`
* `examples/evidence.rs` — `59e97bfebd6989e5262d7664dc5a9351abb910787cb4c96f32c296b721c99613`
* `calibration/support.json` — `763e002a7d8c151b22074e63dcafd5f1121552867d195ec488422adf09e1b455`
* `target/release/examples/evidence` — `fcfac5746305381106b52a685ac9cf06bf8447d5f6b3418c4273203ed87a5541`

Add a separately evaluated pretrained extractive reader, [deepset/minilm-uncased-squad2](https://huggingface.co/deepset/minilm-uncased-squad2) revision `934656cdda79824eabf503ed56e15c01ddbdbe3f`. It was trained for this dataset and the public validation split was used by its authors for evaluation. The article split here isolates our calibration and runtime engineering. It cannot guarantee prior model independence. Verify the inference implementation against another implementation using only fit examples and unrelated questions. Fit any probability scaling on the 23 development articles. Count every question in the 12 reserved articles. Use a maximum of 30 answer tokens, the difference between span score and the no-answer score, and public SQuAD normalization for exact match and token F1. Report the number of truncated inputs and present the no-answer baseline. Never send these test questions to external services.

Use positive margin for the primary neural exact match and F1, and fit separate logistic curves for answerability and span correctness. Report precision and coverage at 0.5, 0.8 and 0.9 for both. Count missed questions as errors. Freeze the inference executable used for both splits (SHA-256 `cea284d09eeb5512005fbddc024d47dc9ba4f6e8d6f7f9091e8d5f46bb314bdd`) and the [scoring code](../../examples/extract/score.rs) (SHA-256 `51296099a822fcaad4e858be2451954ac68204717d12ee7d48de453b3cd61335`). The executable predates the separate scoring subcommands and a style change to the progress meter. [Reader details and reproduction](reader.md).

Before scoring any of the 12 held-out articles, freeze the [two calibration curves](../../calibration/reader.json) (SHA-256 `c8424de1e5392871b06ac55c234aa040bbfc5ac9adeb7cc7bbed050f91a2e9b9`), scorer executable (`89a08d2897a356c90dfc5197829ffb0b08bcaf4f98e84ae8b237d9f9353eb574`) and development predictions (`3a73ff96dccd3c6d1d27d299b78a84a809d7f0950ee92cb105e8fdaf799b81e1`). The [development split](reader-fit.json) gave 75.57% exact match and 79.08% token F1 at positive margin. Use 0.80 predicted exact match as the higher threshold for offering a direct extract in the live agent. This gave 87.21% precision at 20.75% coverage on the fit data. Continue to report all three preselected cuts and positive-margin benchmark results on the test data. Live mode additionally requires complete windows, extracts of at most 200 characters and no detected conflict. These extra checks are outside the single-passage benchmark.

## Sensitivity to option position

Use the [AI2 ARC dataset](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453). Development used only the first 36 ARC-Easy training examples. Freeze the parser, scoring, eligibility and stopping threshold before obtaining any validation rows. Evaluate the first 100 validation rows from ARC-Easy and the first 100 from ARC-Challenge in dataset order. These samples test adaptation of the harness. The training exposure of the language model is unknown.

Run the same local Qwen2.5-0.5B model in both conditions. Use temperature zero, `--llm --plastic run` and a fresh process with no state or grade for every question. Alternate which configuration runs first. Use the generic chat router at commit `1f60ec7271702870fcb21b49b3d899118879acc9` as baseline. Preserve the question, order, labels and option wording, trim surrounding whitespace, and request only the label. The candidate can internally use one-token selection on eligible questions. It can rotate eligible choices under the [fixed policy](choices.md). Keep both errors and unsupported questions in the denominator. Do not substitute another attempt when the model is wrong.

Report three metrics separately. Exact accuracy requires the trimmed response to equal the reference label. A secondary, liberal score accepts a leading label followed by punctuation or whitespace. Count well-formed responses independently of accuracy. To estimate the effect of repeating the test, compare the candidate's first decision with its final decision, using the unchanged reply for cases that never enter the selection path. Report transitions, procedure coverage, rates of disagreement and measured end-to-end median and 95th percentile times. Report paired two-sided exact sign tests on discordant examples as descriptive comparisons. No independence between variants of one question is assumed.

Frozen inputs before the validation run (SHA-256)

* `src/choice.rs` — `c5a30061bce3794d5959e5c25dee2a671f0d3cb5f62713dccfc3d6eecaa94654`
* `examples/choices.rs` — `f9af94a1d98ed0f03af6f7794f90b11d1e7eb215e4cee7463df7081516e5ea64`
* Baseline release binary — `aadbdfb3d1522b629f18954326007ee6beb3ca2de4210ba174198d421d5445f4`

## Causal reasoning and experimentation

Use [Jin et al., CLadder](https://arxiv.org/abs/2312.04350) release v1, ZIP SHA-256 `9fdae052b1ebe4ee6a19fdfb3e1eb88a381c7345df394cea524bcce97e2349b3`. Use the `cladder-v1-q-balanced.json` split and associated backgrounds. Focus on the synthetic nonsense stories, which remove ordinary real-world word associations. Develop on nonsense0, nonsense1 and nonsense2 only. Reserve all seven remaining nonsense worlds for a single final run. Split by story before reading questions, answers or model contents. The ten query types and sizes from the public metadata were available before this split. Freeze the reasoning procedure and scorer before scoring reserved questions. Do not select by success.

Use separate experiments for numerical model access and understanding English when both are possible. An agent with the structural graph and conditional probability tables knows more than a reader of the riddle. Never compare a score using oracle structure to a text-only score without specifying that difference. No answer, proof, verbal rationale, previously computed probability, query ID or story ID belongs in the solver input. Keep keys only in the scorer. Include all failed or ambiguous cases in the denominator. Report per-query-type coverage and accuracy. Check the direction of interventions by comparing with ordinary conditioning on the same model where appropriate. Verify that changing symbol names leaves conclusions unchanged. Related queries sharing a world are dependent.


The restricted reader may use only the causal background, visible information and question. The full-model condition adds only the parent lists, binary tables and their variable-name mapping. Explicit observations constrain the factual world. A comparison of two interventions supplies no extra observation. The reading grammar interprets causal conjunctions as complete truth functions. When two back-door sets work and one is strictly smaller, prefer the smaller set and say that both are sufficient. Hidden variables needed for an adjustment must be disclosed.

Count every input, including parse errors, as an opportunity. Count an unresolved interval as undetermined. A positive or negative contrast inside a valid one-sided bound can support a decision. Use the same rules on all worlds. Rounding warnings do not remove a response from the score. Reverse the lexical ordering of the variable names on a second pass and count changes in interpretation basis, polarity or numerical endpoints beyond 1e-9.

The SHA-256 of `examples/causal_read.rs` is `2f06588df97ddf3fcac5d7237486d134e67eb7e82af702a3d060ca2ec374d385`. The output of `LC_ALL=C sha256sum src/causal/reading/*.rs src/causal/graph.rs src/causal/mod.rs | sha256sum` in the development environment is `30c4c2fc1663948e2c1b26a2243e38bf7e9e020483afd52c76fa4883ee5ffd52`. The development split contains 1,107 questions. All source versions are frozen before the test split is evaluated.

## When to ask the larger model

Freeze the local routing rule before evaluating **zero-based rows 100–199** from each AI2 ARC validation split. The previous comparison used rows 0–99. The new inputs are Hugging Face datasets-server responses for `allenai/ai2_arc`, `offset=100`, `length=100`. The ARC-Easy response has SHA-256 `dcdf46d2620ab117858305cc9a3f7083218b58fec497216fd20b730cb2dc4010` and ARC-Challenge has `ffece170b1fb7f81bc0e7981d03dac7521c4b14c32ac7499911e855094dc92d0`. Formatting or metadata updates can change response hashes. No prompt-specific corrections or exclusions are allowed. This tests the harness on unseen evaluation rows. The base models' training sets may overlap with public questions.

Use three policies on all 200 questions. Use fresh state, the same release executable, no prior grades, the pinned local Qwen models, the same option-format instruction and zero initial adapter scales. Compare the adaptive 0.5B model alone, the existing dual-model router and the new cascade. Keep the existing handling of interdependent options and resource limits. Disable prompt reuse for all three arms. Cycle execution order per row. Time process launch through exit, including local model calls. Do not train on answers. Include a failure as incorrect.

The development set was the first 36 ARC-Easy training questions. A single fast prediction got 23 correct and a single large prediction got 35. The following decisions were made from those 36 rows alone. For an eligible choice with adequate resources, try one fast token. Stop on a complete top-two natural log score gap of at least 3.0. Otherwise use the original larger-model policy without telling it the fast answer. Explicit extra care, retry or weak skills skip the shortcut. On the development scores this rule would have asked for 23 larger passes and answered 34 correctly. A larger margin of 5 would have requested 30. These are development estimates.

Use exact labels as the primary outcome. For each arm report accuracy, invalid labels, failures, total model calls, median, mean and nearest-rank 95th percentile end-to-end latency. Count larger-model requests and questions sent to that model separately. Report the paired gains and losses of the cascade against each comparator, with descriptive two-sided exact binomial tests on discordant pairs. Separately inspect the error rate where the fast exit was taken. Report any execution discrepancies. A nonsignificant difference does not establish equivalence.

Frozen source hashes (SHA-256) follow.

* `src/choice.rs` — `1cc467beef3ac035f0a389d3d3a59aa1235970bd05c9d6b36c58fa0861e4d5d0`
* `src/choice/screen.rs` — `12dff104bb75f65ae316d2603cd3bbeda9e61b894b31779e6d497d5722e35168`
* `src/reason.rs` — `132aa9e35b03992c828640b12901d960ae6440f9beb653e7d5a1cd7462cf8ac2`
* `examples/choices.rs` — `47dafa8581411d9932835d49b0382dab5ba87605d1177288a2f896060a3c27d3`

## Expressed tone accuracy

Use the [GoEmotions agreement-filtered split](https://github.com/google-research/google-research/tree/2adf640a14f11025ae5a9d0ec493b78530d276d3/goemotions/data) and the authors' positive, negative and ambiguous groups. Collapse labels to positive when at least one positive and no negative label occurs. Use the symmetric rule for negative. Group missing signs, ambiguous labels alone, neutral alone and mixed signs as unclear. A neutral or ambiguous annotation alongside exactly one sign leaves the sign intact. Use only text for prediction. The IDs and annotations are never features.

Train on 43,410 rows, select a single output temperature by minimum multiclass log loss on 5,426 development rows and reserve the 5,427 test rows for final evaluation. Use all rows in the three-way scores. The cached test file has only been used for download integrity checks before this protocol. Do not update the policy after scoring test. This is a classification study of text, with no LLM and no preceding conversation. It cannot validate a person's inner state or the quality of the agent's response.

The model uses 262,144 signed buckets per class and six fixed-seed epochs of sparse AdaGrad. Try temperatures 0.5 to 2.5 inclusive in 0.05 steps. The model may propose a speaker cue only for eligible messages with positive or negative probability of at least 0.75. Use the same intensity (0.48) for every accepted prediction. The English statements eligible for new cues must begin with a first-person pronoun, lack an existing affect measurement and pass the exclusions in [tone.rs](../../src/social/tone.rs). These include common questions, specific instructions, conditional phrases and quotations. Set these choices before evaluating the test file.

Report three-class accuracy and unweighted mean of the per-class F1 scores for the highest probability prediction, original lexical signals and combined decisions. For the lexical comparator use the signed sum in [train.rs](../../src/social/train.rs). The simulator's lexical signals have several purposes, so this is an operational comparator. It is not a trained classifier. Report multiclass Brier score (sum over classes averaged over messages), mean natural log loss, counts and precision when a sign is predicted. Report the effect of the threshold alone over all rows and its effect within the eligible subset. Distinguish an abstention from a confident sign. Count a sign prediction on an unclear example as an error. Report new cues, correct signs, reversed signs and unclear references among them. Do not drop low-confidence or difficult examples.

Frozen SHA-256 digests follow. Dataset file digests are pinned in the script.

* `src/social/tone.rs` — `9477475f4e86348d67f465c3d504702d4e6b9f84ebb858d3c4e491173bf00543`
* `src/social/train.rs` — `6c88800a58dc87b5f576db22c88a54ebd77adaa5247685ce15071b89f2458b2c`
* `src/social.rs` — `86367fead44df38a333d26b1e36a28178e010815fc39f034e9d0823c078e275f`
* `src/affect.rs` — `2785fd39d670b609488b9521dd29d02a652c300a14b681dcb4e8bb579aedbfa0`
* `scripts/tone.sh` — `8890c638f40389a4acf5562a5f5051e4ce2dd96fefa251ff6b880032c8c93627`
* Fitted weights including output temperature — `84adc434724239cc431d1108e99954d6e65af8c34f3d0ced12d67cb6b1ffea4d`

## Literal reasoning through the offline interface

Use five tasks from [Suzgun et al., BIG-Bench Hard](https://github.com/suzgunmirac/BIG-Bench-Hard/tree/9ee07bd481feebf959a6b59d61ea57bdcf30964d/bbh) at revision `9ee07bd481feebf959a6b59d61ea57bdcf30964d`. The selected files cover Boolean expressions, bracket completion, multi-step arithmetic, navigation and word sorting. These tasks have fixed, public input formats. The first five examples of each task are for parser development. Reserve zero-based rows 5 through 249 of each for a final comparison. Report every row including any missed parse, interrupt, missing turn or execution error. The total evaluation set is 1,225 questions.

Use [the offline executable at 6fe16a8](https://github.com/simonsickle/digital-brain/commit/6fe16a8) as the baseline. The treatment adds deterministic operations and accepts a trailing blank equals sign on an explicit arithmetic expression. Both receive one ordinary Say command per fresh process with the original input. Use no model, prior state, argument indicating task identity, task-specific instructions, hints, grades or training. Compare trimmed replies to trimmed reference answers, case and internal whitespace intact. Record the source, exact-route count, wrong exact answers, calls, failures, gains and losses. Grade both binaries with the same scorer. This is a test of deterministic tools in the ordinary path on known formats. No claim about unassisted language models or general intelligence follows from it.

Check the components independently. Simulate 512 paths using Cartesian unit vectors. Enumerate 4,680 delimiter prefixes of length one through four and search for a completing suffix with an independent string reduction. Compare truth values to native Rust Boolean operations, including nested negation and malformed expressions. Check grapheme clusters, normalization, repeated letters, stable sorting, malformed ordinals and the distinction between quoted content and sensory alarms.

File SHA-256 digests follow.

* `boolean_expressions.json` — `ea6c754ec005e2d3f2d085d349a740f593b5764f32ea4638ffed4cfc0061b12a`
* `dyck_languages.json` — `3f9badedf15c2be1ce53d94fdf016299bb30ba231ef087ab9f51a7ed6d0bdc25`
* `multistep_arithmetic_two.json` — `c9d5a6433c9b78256422a15c78463949c8bec8d85607aa28b52d7234ad4a8595`
* `navigate.json` — `b7944dfd3c81da5c4815bd75b00d6fa3c64140823498e78ed496f4c3d36f7f0d`
* `word_sorting.json` — `2a6132d2c99f00d0d2eb1113ac6b4a918bd969d863c48749210d969713db8d43`
* Baseline executable — `b33790440cb7ea6aba358fd1019ad826cee82f9e554173f7628f7f17e7ed6035`
* `examples/operations.rs` — `240fadd432709cc0317a3d63d3c243235f996ef57907c87b685133c14085189f`
* Result of `LC_ALL=C sha256sum src/operations.rs src/operations/*.rs src/{affect,deduction,exact,reason,self_model}.rs | sha256sum` in Bash — `5f19cfd976ada22d0cc9ad66bbf64be226f31c0c2355ee8ba77dc33e602178ca`

## Finding two sources for one question

Use [HotpotQA](https://arxiv.org/abs/1809.09600) in the distractor configuration, dataset `hotpotqa/hotpot_qa`, recorded revision `1908d6afbbead072334abe2965f91bd2709910ab`. Use rows 0–49 of train for development. Reserve rows 0–499 of validation for a single final comparison after freezing the ranker, scorer and weights. Load five datasets-server responses at offsets 0, 100, 200, 300 and 400. Include all rows and both question types. Check unique question IDs and reject incomplete downloads. No question IDs, type labels, supporting facts, sentence labels, gold answers or learned answer probabilities enter the selection process. The tool sees the question and the supplied titles and paragraphs, with each paragraph formed by concatenating its sentences. The title sets can contain repeated names in the annotations. Deduplicate these, preserve exact spelling and keep unavailable titles in the denominator.

The primary outcome is how often **all annotated supporting titles appear within three selected documents**. This measures retrieval in a small candidate set with distractors. Answering the question correctly, locating the exact supporting sentences and open-domain search are separate tasks. Also report complete sets at two, the number of individual supporting titles retrieved at both cutoffs, the number of newly linked leads hitting a reference title and all breakdowns by question type. Count three-title set changes on reversal of input order. Report paired gains and losses, with a descriptive two-sided exact binomial test among cases that switch between complete and incomplete coverage.

Compare the three policies in [paths.rs](../../src/research/paths.rs). Keep identical word processing, candidate passages and the three-quote limit. First use the existing individual BM25 order. Next compare pairs using normalized scores plus half a point per title that appears in the question and half a point times the fraction of question terms covered by the pair. Finally allow a title in the other passage to connect two documents, with a 0.7 point bonus per connected pair. A connection can bring in one otherwise ineligible document. The first individual match always fits. Keep the original policy for questions with no relevant title cues or when a personal observation is one of the original top three. Do not rank a guess from an LLM.

Development explored relative weights for these three signals. The independent, coverage and linked policies found all supporting titles within three documents for 24, 27 and 42 of the 50 development questions. Source files and input responses have the following SHA-256 digests.

* `src/research/paths.rs` — `871e5a577c6967e5714ed1e929c62c1b3786328192c3b1b199a387b82a039c46`
* `src/research/index.rs` — `367275fe9472529ce9569806239cea6e766bd830c61ffaca2ed7df5ed18b134f`
* `examples/hops.rs` — `94fa15c3d0b96e7bed3d98a422a71d542d3df1edfdc1b1b6fcb8c5e2b4bcbecc`
* Development — `47dd779eb9deab68bf1dcbcfe0967f9a40560879c8881b8212d75f7eeb27a411`
* Validation 0 — `d2d4806c1337dc8e60958ac06647c630716479695bac029336f0e8ae3ba2234b`
* Validation 100 — `442a605c314ce2e4554b8b65e4e822ccee0d27918ad9734107e33046797ca79c`
* Validation 200 — `576d3d3e67a2df3ed7b91cb4dcb962afc8787b1197855e43f5ae651f28a2d231`
* Validation 300 — `8cb9add5c8fef5ca9d6f1465c7e126b9e26b5b07324a2bebc463d2282f75729e`
* Validation 400 — `83646e9e4ffc30e7cad7b73b91ec7974b035b580dab6d181f467e43e36b70e3e`

## Adapting the source search

The first retrieval study suggested that following a mention could hurt direct comparisons. Treat the first 500 validation questions as prior evidence. Make no further claim of novelty for those rows. Use the next 500 questions (zero-based rows 500–999 of validation) for a fresh test. Retain the same candidates, input restrictions and scoring rules as [the initial trial](#finding-two-sources-for-one-question). Verify that the IDs do not overlap. Score with the previous release as well to ensure the individual, coverage and linked controls have not changed.

The decision uses only words in the question. Use the coverage policy for an explicit comparison or alternatives and the linked policy otherwise. The rule looks for “both”, “either”, “or”, “versus”, “vs”, “compare”, “comparing” or “than”. It also accepts “and” together with a shared-property or difference cue. Full code is in `paths::strategy`. No task type is supplied to the policy. On the original 50 development questions this chose coverage for 14 cases, including all 12 labeled comparisons. It gained one complete set at three and lost one against always following links.

The primary comparison is the number of full support sets within the first three passages for the adaptive rule versus using links every time. Report paired changes at three and two with the same test as before. Also report both prior controls, reversal sensitivity and the strategy choices per question type. Independently implement the routing flags and verify the counts. Preserve failures in the report.

* `src/research/paths.rs` — `7f623740438d478990e9c16561e84c144020efb3e143dca147e077b8b538dd61`
* `src/research/assess.rs` — `3eaa7cad5c13d80bb112e11d47b3872d916a23b8791560c14eb85ea4e499dd97`
* `examples/hops.rs` — `f7b72ea13e2e45fec5e110d64107e676bcf647710251c376166f0d3b5578333c`
* Validation 500 — `5236429db4456260c23f9c322178a6ef390b612a7aa0050e434247ff69c62960`
* Validation 600 — `bb0317bdbfd42353105f3fb5329726e5426360912738d7fbd854d6ea4da362dd`
* Validation 700 — `fc3f50bb5d468eece4c2d7495a08ec7d71eea69e2f4760ef5e9dbd4a2823cc56`
* Validation 800 — `b0010dfb6ae1f19b948dff7d00dbd428451f71c4e7e2f4e7f90e8de793aa9ab3`
* Validation 900 — `4d4e237a1e7940ef16790b57e6ae0e8d1f5df1e77b8648decfc89102416adb3d`
