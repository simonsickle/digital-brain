# Digital Brain

A Rust 2024 cognitive simulator and local LLM harness. The agent can sense, remember, predict the consequences of its actions, sleep, create and make decisions without a prompt. Its body, reflexes, affect, learning and symbolic reasoning work offline. Two optional Qwen models handle conversation and harder questions.

[Research and measurements](docs/research/README.md) · [Architecture](docs/design.md) · [Rust REPL](docs/repl.md) · [Research tools](docs/research/seeking.md) · [Interactive lab](#start) · [Rust examples](examples)

The first-person reports describe a simulated internal state. This project measures behavior and information flow. It makes no claim of subjective suffering, biological fidelity, human-level intelligence or phenomenal consciousness. The body, social interactions and descendants are simulated.

## Start

On x86-64 Linux with Bash, curl, tar and sha256sum, run from this directory. The source checkout also needs current stable Rust and a C toolchain. The Linux bundle includes an executable.

```bash
scripts/lab.sh
```

Open **http://127.0.0.1:3030** on the machine running the lab. The first run downloads about 3 GB of checksum-pinned GGUF weights, a 133 MB extractive reader and a CPU build of llama.cpp. Each server caps its prompt cache at 256 MiB. Allow about 5 GB free disk for a binary install. The tested machine had 16 GiB RAM. Model logs go to `.local/fast.log` and `.local/deep.log`. Ctrl+C stops the services this launcher started. It reuses already running compatible servers.

| Command | What runs |
| --- | --- |
| `scripts/lab.sh` | Qwen2.5 0.5B for fast responses and Qwen3 4B Instruct 2507 for deeper work, with fast-model plasticity |
| `BRAIN_BRIEF_FACTS=1 scripts/lab.sh` | Ask the 4B model for short factual answers with a [separate confidence estimate](docs/research/quiz.md) |
| `BRAIN_REVIEW_FACTS=1 scripts/lab.sh` | Let an uncertain fast answer trigger [one second opinion](docs/research/review.md) from the 4B model |
| `scripts/lab.sh fast` | The 0.5B language model and reader, about 625 MB of weights |
| `scripts/lab.sh offline` | Simulation, templates, arithmetic and quotation search without model downloads |
| `BRAIN_READER=0 scripts/lab.sh fast` | Only the fast language model |
| `BRAIN_VISION=1 scripts/lab.sh offline` | Learn labels from your pictures with a 10 MB local image encoder |
| `BRAIN_WEB=1 scripts/lab.sh` | Also allow Wikipedia and Europe PMC searches for approved topics |
| `BRAIN_STATE=.local/second.brain LAB_PORT=3031 scripts/lab.sh` | A separate history and lab |

The lab is single-user and loopback-only. Use a different state file for each independent process. State is local **plaintext** and includes user text, learned associations and works. There is no authentication on the local model ports. Do not expose them publicly. No external messages, accounts, files or processes are created by simulated actions. The launcher and explicit save commands perform local setup and persistence.

For a first run without model downloads, use `scripts/lab.sh offline`. A terminal-only session is available with `cargo run --release --locked -- chat`. The source checkout needs internet access once for Rust dependencies if the Cargo cache is empty.

## Try it

1. Send “My dog is called Juniper.” Try **Alarm**, advance two hours, then try **Bell alone**. Watch the learned threat response after the original alarm subsides.
2. Try **Awkward** and **Comfort**. Compare social pain, pulse, shame, and the selected action. **Loss** starts a slower grief process. **Image or WAV** accepts PNG, JPEG, PNM and WAV. The decoder reports brightness, contrast and color or audio duration, peak and RMS. Turn on [visual learning](#teach-a-visual-category) to recognize things you show it. WAV processing does not transcribe speech.
3. Use **Think** for a single autonomous decision. **Run freely** repeats deliberation with 15 simulated minutes per cycle while the page stays open. The world supplies food, water and three places with different reinforcement. Inspect the visit counts, reward and learned adapter values. The model can write a work and pass it and estimates to a virtual descendant. Descendants are bounded records with their own exploration policy.
4. Advance to the shaded sleep period. Look for compaction, replay and suppression of ordinary input. After waking ask “What is my dog called?” Try the same sequence under bright light.
5. Compare “Quick answer” with “Think carefully” on a multistep problem. The policy panel shows the allocated budget. A second model pass can take tens of seconds on CPU. **Inspect decision & model context** shows the full pre-routing view. The fast prompt filters low-salience signals.
6. Open **Attention experiment** to compare six copies of the same agent under identical interference. **Direct attention** selects a modality in the live brain. **Masked flash** tests whether the reflex can fire without identifying the stimulus. **Imagine** uses up to 160 characters in the message box or a default image. **Ask for a report** reads the current state without advancing time.
7. In **Reasoning**, try **Equation**, **Logic** or **Plan a route**. A correctness grade teaches reliability for that reasoning method. Reward and discouragement instead change action preferences. With `--deep`, begin a small, fully specified planning problem with `Plan puzzle:` to inspect the model's formalization and the solver's result. Plans are displayed only.
8. Under **Memory and source judgments**, enter the same words you used with **Imagine**. Compare the source estimate with an actual sighting later. Uncertain impressions can prompt a request for another observation. During NREM, delayed feedback teaches the observer which cues have been useful.
9. Tell the agent an answer was wrong and press **Think**. If the question is recent, still in working memory and no more urgent need intervenes, it can revisit it once. The new answer is kept separate until you grade it correct.
10. Open **Who knows what?** in Reasoning. Compare where Mara will look for a key when she stays and when she leaves. Bring her back after Leon leaves. Her belief changes, but Leon may still think she has the old location. See [story commands](#tracking-a-story) for custom events.
11. Under **Body & attention**, open **Reach with a virtual hand**. Compare **Shifted image** with **Late shifted image**. Try **Delayed movement**. To see adaptation, select **Short reach** and alternate **Flip** and **Reach** for eight trials, then switch to **Long reach**.
12. In **Reasoning**, try **Find the missing evidence**. Check the claim, think again, then add the suggested premise. Compare the certificate before and after the new evidence.
13. In **Teach a rule in your own words**, choose **Test on Iris**, teach the new expression, then retest on Iris. Inspect which property the reader now treats as the conclusion.
14. In **Self-awareness & research**, open **Reference library**, choose **Fill example** and **Save source**. Compare **Estimate skill** with **Search now**. Ask **Why that choice?** and **Confidence**. Change the question to “When was the telescope built?”, choose **Queue for later** and click **Think**. The evidence panel highlights extracts. Add a second source with a different date and repeat the search.

With a model connected, **Live reactions** is on by default. The local policy commits each action before a worker generates the words. Try sending a question and pressing **Alarm** while the response is pending. You can still act, inspect signals and use the exact solvers. Older replies appear with their original inputs. Only the latest eligible answer can be graded. Turn off **Live reactions** after the queue drains to let the model choose from the allowed actions. That mode waits for each response.

The browser measures a different path from a reflex. It includes HTTP, a forecast, layout and drawing. For latency-sensitive input use the newline-delimited stream interface.

## Let it look for evidence

```bash
scripts/reader.sh
target/release/brain --reader .local/reader run < scripts/research.jsonl
target/release/brain --reader .local/reader run < scripts/resume.jsonl
target/release/brain --reader .local/reader --state research.brain chat
```

Use `/read Observatory log | The telescope was built in Marseille in 1924.` and `/pursue Where was the telescope built?`. Then use `/think` to let the agent decide when to investigate. For an immediate query try `/research When was the telescope built?`. The optional 133 MB reader extracts text and can abstain. Without it the brain can still rank related passages.

Ask “What are you curious about?” to see which question, experiment or place the agent wants to investigate. An unanswered question can survive sleep. New material that matches it can prompt a fresh attempt on a later autonomous turn. Use `/dismiss Where was the telescope built?` to remove the intention. Try the second example above to see it find Marseille after a simulated night.

Public search requires `--web` and an approved topic. Try `/wiki Rainbow | What causes a rainbow?` or `/papers sleep | What changes during sleep?`. Only the approved topic is sent to the search provider. See [search, citations, privacy and limits](docs/research/seeking.md).

For larger collections, build a [searchable offline library](docs/research/library.md) from your own newline-delimited JSON. The index is separate from the brain's memories. The optional `scripts/library.sh` installer downloads a historical collection of English DBpedia abstracts once. Searches stay on your computer.

```bash
mkdir -p .local
echo '{"title":"Observatory log","text":"The telescope was built in Marseille in 1924."}' |
  target/release/brain index .local/observatory.idx
target/release/brain find .local/observatory.idx "Where was the telescope built?" --limit 1
target/release/brain --reader .local/reader --library .local/observatory.idx repl
```

In the REPL, try `/research Where was the telescope built?`, then `/self confidence`. To attach the same collection in the lab, use `BRAIN_LIBRARY=.local/observatory.idx BRAIN_READER=1 scripts/lab.sh offline`. When a factual answer is uncertain, a later `/think` can [check the collection independently](docs/research/seeking.md#checking-an-attached-library). A quotation and the question may become part of the saved conversation.

With `scripts/library.sh` installed, compare `brain find .local/references/dbpedia.idx "Where was Marie Curie born?"` with the same command plus `--question`. The second form [combines article names with word matches](docs/research/passage-ranking.md). A document score controls reading order. It cannot establish a fact.

To try [confidence after searching](docs/research/archive.md), run `target/release/brain --reader .local/reader --library .local/references/dbpedia.idx chat`. Ask `/research Who wrote Pride and Prejudice?`, then `/research In what city was Matt Hamilton born?`. The first gives a quoted answer. The second asks which person you mean. Reply `the racing driver` and try `/self confidence`. The reader has a lead, and still wants another source.

Try `/research Where does Chicago get its drinking water from?` followed by `/self confidence`. When the archive has no matching article title, the [word search experiment](docs/research/natural.md) shows how the opening words of a question help the reader decide whether to offer a name, suggest a lead or withhold a guess.

## Remember who said it

Try `target/release/brain run < scripts/personal.jsonl`. Jo and Kai use the same words for different dogs. After a simulated night the agent answers each person from their own statements. A third speaker gets an explicit gap. In a single conversation try the following.

```text
My dog's name is Luna.
What is my dog called?
My dog's name is Olive.
What is my dog called?
Actually, my dog's name is Olive.
What is my dog called?
```

The `personal` route recognizes short direct English statements about names, preferences and other attributes. The reply quotes the speaker and the audit records the simulated minute. Two conflicting statements prompt a question. An explicit correction can supersede the older ones. Only accessible, complete statements with a recorded speaker qualify. The route reads the original bounded memory, so an evicted statement is lost. It cannot infer a speaker for observations stored before attribution was added.

Set `stimulus.speaker` in `sense` or `scene` to distinguish people. Ordinary chat uses the empty speaker label. Labels support attribution. Anyone with access to the full simulation, lab, logs or saved state can read all speakers' data.

## Distinguish another person’s experience from its own

Try “I felt embarrassed at work” and “Your joke was embarrassing” from the same starting point. The first can evoke concern. The second can lead to social pain and an attempt at repair. A speaker's distress can affect how the agent feels without counting as a personal loss or a punishment. See [the social examples and controls](docs/research/social.md).

To add a small [local tone observer](docs/research/tone.md), run `scripts/tone.sh fit` once. Start `BRAIN_TONE_MODEL=.local/tone/listener.bin scripts/lab.sh offline`, type “I had a horrible day.” and click **Check tone**. The preview leaves the conversation untouched. Send it to see how the cue affects concern.

## Teach a visual category

Start `BRAIN_VISION=1 scripts/lab.sh offline` or add `BRAIN_VISION=1` to the fast or dual launcher. The first run downloads a separate, checksum-pinned encoder. Choose **Image or WAV** and show a centered photo. In **Visual memory**, enter a label such as “teapot” and press **Teach label**. Show a different view. A tentative match prompts a question. Teach a second category and try a third, unfamiliar object. **Manage labels** removes all teaching examples of a category.

The REPL uses the same memory.

```sh
scripts/vision.sh
target/release/brain --vision .local/vision --state .local/objects.brain repl
```

```text
/observe first.jpg
/label teapot
/observe second.png
/self confidence
/self curiosity
/visual-memory
/forget-label teapot
```

Use `observe first.jpg --label teapot` with the same global options for one command. Teach while that picture is still in view. A new sensory turn or sleep dismisses it. Grades update the reported performance of visual judgments. Only a label teaches the appearance. The image turn itself uses local computation and gives a deterministic response, including when live speech is on. No image is uploaded to a model service.

Use a private state file. It retains visual prototypes, duplicate fingerprints, labels and the usual conversation records. The REPL can temporarily retain a crop for replay. Forgetting a category leaves earlier dialogue and feedback intact. The [recognition experiment](docs/research/vision.md) covers confidence, recognition of unfamiliar categories and limitations.

## Ask the brain about itself

Try an experiment with [partial recall](docs/research/familiarity.md). Run `target/release/brain repl` with a fresh state and enter these lines.

```text
The copper barometer stood beside the library window.
Who designed the copper barometer?
/self confidence
/self curiosity
/think
/think
```

The agent can recognize “copper” and “barometer” without knowing the designer. The first thought rechecks its memory. The second can ask for a clue. Repeat the experiment with a brass clock in the first statement and compare what catches its attention.

With the reader installed, start `target/release/brain --reader .local/reader repl` and repeat the experiment. After the request for a clue, type “Lena Wren designed the copper barometer in 1892.”, then `/think` and `/self learning`. The agent can learn how often a new clue helps. [Finding unexpected evidence](docs/research/discovery.md) shows how that affects simulated dopamine and retention after sleep.

Try “Why did you do that?”, “How confident are you?”, “What have you learned?” and “What would change your mind?” in chat or the REPL. These read recorded state and preserve the current grade. The brain can compare its previous decision with the same scores after removing neural-link contributions. To inspect the forecast for a question before making an attempt, use `/know Where is Lima?`. A weak record in the relevant area can increase the thinking budget.

```jsonl
{"op":"know","question":"Where is Lima?"}
{"op":"self_report","aspect":"choice"}
{"op":"self_report","aspect":"confidence"}
{"op":"self_report","aspect":"calibration"}
{"op":"self_report","aspect":"learning"}
{"op":"self_report","aspect":"gaps"}
{"op":"self_report","aspect":"intent"}
{"op":"self_report","aspect":"curiosity"}
{"op":"self_report","aspect":"feelings"}
```

The same reports are available as `/self`, `/self choice`, `/self gaps` and the other aspect names. [How the self-model is tested](docs/research/self-model.md).

The lab puts the initial confidence level beside the answer. Under **Self-awareness & research**, the two meters show the current confidence and curiosity. A later grade or source check can move those meters while the initial prediction stays with its answer.

Ask “Are you overconfident?” or use `/self calibration` after grading a few answers with `/grade correct` or `/grade wrong`. The brain compares the confidence it expressed at the time with the grades you gave. In the lab, open **Self-awareness & research → Calibration** to compare the prediction and the result at each confidence level.

To see the brain return to an unfinished question after sleep, run `target/release/brain --reader .local/reader run < scripts/curious-reader.jsonl`. The [two-source example](docs/research/two-questions.md) follows a clue from an instrument catalogue to a biography.

Try “How sure are you?” and “What are you curious about?” after a factual answer. A plausible guess can prompt one request for evidence on `/think`. Add a matching passage with `/read` and let the agent think again. [Confidence and curiosity](docs/research/confidence.md) explains the scores and the difference between a lead, a checked result and a correctness grade.

With `scripts/model.sh fast` running, try `target/release/brain --llm repl`. Ask two short factual questions and follow each with `/self confidence`. The [fast model estimate](docs/research/token-confidence.md) uses how predictable the reply was, then adapts to your grades. Different answers can get different scores even before you give the first grade.

With both local models running, use `target/release/brain --brief-facts repl` and ask “Who is the author of Persuasion?”. Try `/self confidence` before giving the answer a grade. The [brief answer mode](docs/research/quiz.md) keeps its own record of your feedback. A rare name and a false guess can both be hard for a model to predict.

To let curiosity control the next model call, run `target/release/brain --review-facts repl` with both servers. Ask the same question and then “How sure are you?”. When the first guess warrants a [second opinion](docs/research/review.md), the agent shows both estimates and tells you which answer it chose. A second guess can still be wrong.

Ask “Why did you feel that way?” or use `/self feelings`. The agent can replay its last appraisal with social feedback, body signals, learned expectations and other inputs removed. It separates the reaction at that instant from how it feels now. See [how to interpret the comparisons](docs/research/appraisal.md) and [try the example](scripts/feelings.jsonl).

## Change a neural link

Start `target/release/brain repl` or `bin/brain repl`. Enter these lines to test a change on the very same decision, discard it and let the brain [grow its own connections](docs/research/pathways.md) from what happens next.

```text
:run 1
:begin
:link internal reflect 0.9
:replay
:abort
:learn on
:run 3 15
:why
:links
```

See the [REPL guide](docs/repl.md) for checkpoints, reversible edits, scripts, the learning rule and how to run native Rust from a source build. Native cells are opt-in and run with your operating system permissions. The model can learn through measured outcomes. Its replies are never treated as executable commands.

## Rust interface

From source run `cargo build --release --locked` and use `target/release/brain`. In the prebuilt bundle use `bin/brain`. The following examples assume the source build.

```bash
B=target/release/brain
$B demo
$B repl
$B --state trial.brain chat
$B --plastic --state world.brain live --steps 100 --minutes 15
$B observe picture.png
$B run < scripts/mourning.jsonl
$B run < scripts/social.jsonl
$B run < scripts/access.jsonl
$B run < scripts/reasoning.jsonl
$B run < scripts/beliefs.jsonl
$B run < scripts/reaching.jsonl
$B run < scripts/proof.jsonl
$B run < scripts/notes.jsonl
$B run < scripts/discovery.jsonl
$B run < scripts/personal.jsonl
$B run < scripts/self.jsonl
$B run < scripts/research.jsonl
$B wiring > wiring.json
$B --wiring wiring.json bench --samples 100000
```

Add `--llm` for the fast model or `--deep` for both while the lab is running. Alternatively start `scripts/model.sh` and `scripts/model.sh deep` in separate terminals. Add `--plastic` to enable bounded learning of fast-model output weights. Without it, associative learning, action feedback and [growing pathways](docs/research/pathways.md) still run. Use `--learn off` to keep a new brain's pathways fixed. A state file retains coefficients but applying them is opt-in on each launch. `--full-context` sends all signals to the fast model.

```bash
$B --deep --plastic --state awake.brain stream --idle-ms 10000
```

When an answer has an assessment and reporting is enabled, the event with the reply includes `assessment.level`, `assessment.score`, `assessment.basis` and `assessment.curiosity`. A missing candidate has a null score. Associate each prediction with its event ID. A delayed reply can still show the prediction made for that question after another turn has taken over the next grade.

Keep stdin open and send newline-delimited JSON. Each quiet interval triggers an unprompted thought. Close stdin to checkpoint this mode and drain accepted speech requests. An ordinary input emits **reflex**, then **limbic**, then optional **speech** with the same event ID. The first two stages proceed without waiting on the language model. The action is already committed when speech is requested. A queue of two waiting requests bounds memory and explicitly reports skipped speech when full. Consume stdout promptly. Blocked pipes and OS scheduling can still delay responses. The synchronous `run` mode returns one full JSON result per command and saves after each command. It allows the model to choose within the permitted action set. In streaming mode an exact solution returns with the limbic event. For asynchronous answers, wait for the speech event before grading. Only the most recent eligible answer can receive a grade. A skipped or superseded answer cannot take credit for a later grade. A completed reply fills the corresponding working-memory record if it still exists. It cannot create a new observation. The agent can revisit a disputed answer on a later autonomous turn. Its fresh response replaces the original only after a positive correctness grade.

```jsonl
{"op":"say","text":"Hello"}
{"op":"sense","stimulus":{"text":"Footsteps","speaker":"Eli","cue":"hall","senses":{"sound":0.71},"novelty":0.5}}
{"op":"sense","stimulus":{"text":"Someone winced at my joke","embarrassment":0.85,"social":-0.5}}
{"op":"feedback","reward":-0.5}
{"op":"goal","text":"Write about rain"}
{"op":"think"}
{"op":"care","action":"drink"}
{"op":"light","level":0}
{"op":"advance","minutes":480}
{"op":"light","level":null}
{"op":"attend","channel":"sound"}
{"op":"scene","items":[{"text":"Light","channel":"sight"},{"text":"Soft bell","channel":"sound","mask":0.18}]}
{"op":"report"}
{"op":"imagine","text":"An orchard under snow","vividness":0.9}
{"op":"source","text":"An orchard under snow"}
{"op":"say","text":"Racers: Jan, Enzo, Kit. Jan finished after Enzo. Kit finished last. Who finished first?"}
{"op":"say","text":"Plan puzzle: Start at A, reach C. Routes: from A to C for 9, from A to B for 2, from B to C for 3."}
{"op":"probe","mask":0.2,"seed":5}
{"op":"say","text":"Solve 2x + 7 = 25"}
{"op":"grade","correct":true}
{"op":"status"}
```

`say` uses a small English rule set. `sense` accepts explicit measurements, with omitted values neutral. Text is 1–1200 characters. `reward`, `social` and `pleasantness` range from −1 to 1. Use 0–1 for `threat`, `loss`, `embarrassment`, `obstacle`, `novelty`, `disgust`, `pain`, `urgency` and the seven senses `sight`, `sound`, `touch`, `smell`, `taste`, `imbalance`, `exertion`. Use `feedback` once per latest action. `{"op":"rollback"}` restores the previous adapter vector only. The CLI equivalents include `/think`, `/sense JSON`, `/observe FILE`, `/inspect`, `/time MIN`, `/light auto`, `/reward N` and `/rollback`.

A `scene` holds one to eight items. The `mask` value ranges from 0 for clear to 1 for hidden. The channel is inferred from the strongest sense unless set to `language`, `sight`, `sound`, `touch`, `smell`, `taste`, `balance` or `exertion`. Use `/attend auto` to clear a target. Other commands include `/scene JSON`, `/imagine TEXT`, `/source TEXT`, `/report`, `/probe 0.2`, `/plan JSON` and `/grade correct|wrong`.

The optional wiring file accepts a subset of keys. For example, `{"access":{"capacity":1,"recurrence":false}}` limits semantic access to a single item and disables recurrent amplification. See `brain wiring` for all switches. [Research notes](docs/research/README.md) describe how to interpret the effects.

For an alternative OpenAI-compatible chat endpoint set `BRAIN_ENDPOINT` to a complete HTTPS chat-completions URL or loopback HTTP URL, `BRAIN_MODEL` and optionally `BRAIN_API_KEY`. Use `--llm` and omit `--plastic`. `--plain` omits response_format but still validates JSON. A remote endpoint receives selected memories and state. The lab launcher intentionally clears these overrides for local operation. Invalid model replies or connection errors produce a visible warning and deterministic fallback.

## Compare alternatives

With the local model, try `/pick Think carefully. Which word is a color? | silk | red | horse` followed by `/self confidence`. The agent can rotate choices through every position, compare the scores for the same option across orders and explain whether its answer changed. A quick decision can use a single generated token. See [when to check the order](docs/research/choices.md) and [the JSON example](scripts/choices.jsonl).

With both local models running, `target/release/brain --cascade --plastic repl` lets the fast model handle clear-cut choices on its own. Close scores trigger a fresh check by the larger model. `/self confidence` tells you whether the answer changed. See [how the agent decides to ask for help](docs/research/choices.md#asking-a-second-model).

## Exact operations in conversation

Try “Write the word human backwards.”, “How many r's are in strawberry?” or “Do I return to the start? Take 2 steps. Turn around. Take 2 steps.” The agent checks these in Rust without waiting for a model. Read the [examples, assumptions and offline comparison](docs/research/operations.md).

## Reasoning from premises

In the lab, choose **Find the missing evidence**. Or run the following three turns in chat.

```text
Rules: Mira is trained. If someone is trained and rested then they are alert. If someone is alert then they are ready. Is Mira ready?
/think
Add premise: Mira is rested.
```

Initially neither answer follows. On reflection the agent may ask whether Mira has rested. Only an explicit new premise changes the theory. Now the agent can prove readiness in two steps. Ask `Check claim: Mira is not alert.` or provide a conflicting premise. `Rules:` starts a new case. These statements belong to an isolated problem. An unprompted review can consider hypothetical evidence without adding it.

Use one statement per sentence. Examples include `Lena is calm.`, `The owl does not see the fox.`, `All calm, rested people are ready.` and `If ?x helps ?y and ?y helps ?z then ?x supports ?z.`. There are no functions, quantified exceptions, implicit contraposition or negation by default. Forward inference checks both the claim and its explicit opposite. The user can inspect which premises and rules were used.

For full certificates use the read-only `prove` command in `run` mode, or `/prove` with the same object in chat. The optional `abduce` flag asks for every consistent single extra premise that would support the target, excluding the target itself.

```json
{"op":"prove","theory":"Kai is calm. If someone is calm and rested then they are ready.","query":"Is Kai ready?","abduce":true}
```

In Rust use `brain::proof::Theory::parse`, `parse_claim`, `Theory::solve` and `Proof::verify`. Certificate indices are zero-based. See [the controlled English evaluation](docs/research/README.md#multi-step-deduction-and-missing-evidence) for the limits.

## Teaching a reader

For positive descriptions of one person at a time, introduce names with `@` and properties with `#`. Write one fact group or one universal rule per sentence. A sentence with a name is treated as an observation. A sentence with properties alone is treated as a rule. Every property except the predicted conclusion is required. A final query uses the exact claim grammar above.

```text
Notes: @Vera feels #rested. People are #alert if they are #rested. Being #alert leads to being #focused. Query: Is Vera focused?
```

The reasoning panel displays the inferred directions, such as `rested → alert`. The margin is the winning score minus the runner-up score. The classifier can be wrong, even with a large margin. A proof establishes a result only under the displayed interpretation. The qualification remains when checking a new claim, adding a premise or thinking again. Use `Rules:` for explicit negation, relations, or precise semantics. The reader cannot reliably understand exceptions, uncertain claims or complex scope.

Teach a new convention in chat. Here the invented link word means the first property follows from the second.

```text
Notes: @Iris is #rested. #alert talek #rested. Is Iris alert?
/teach {"sentence":"#warm talek #sunny","consequence":"warm"}
Notes: @Iris is #rested. #alert talek #rested. Is Iris alert?
```

In a fresh brain the initial reading leaves the question unresolved. After teaching and resubmitting, the answer is yes. A lesson changes a bounded set of word weights across problems. A grade or reward never trains this reader. Already accepted premises remain stable. To reuse unmarked symbols, set a saved vocabulary with `/vocab {"names":["Iris"],"properties":["alert","rested"]}`. Inline symbols replace the vocabulary for that turn only. See [the JSON commands](scripts/notes.jsonl) and [paraphrase experiments](docs/research/README.md#interpreting-paraphrased-rules).

## Read a causal question

Type a graph, evidence and a question on a single line.

```text
Causal: X -> M. M -> Y. | For those who are not X, the probability of Y is 20%. For those who are X, the probability of Y is 60%. | Does X positively affect Y through M?
```

The implied increase through M is 40 percentage points. The reader can also return an interval when a group is underspecified. For a read-only answer replace `Causal:` with `/why-cause`. See the [question forms and assumptions](docs/research/causal-reading.md) and [example cases](scripts/causal-text.jsonl).

## Causal discovery

In the lab open **Discover what controls the light**, choose the hidden switch, then **Start study**. The learner gets a list of possible explanations and a fixed menu of virtual tests. Each time it chooses to explore, it selects the test with the largest expected reduction in uncertainty. Only a reading changes its beliefs. Try **Observation or intervention?** to see why observing a weather signal and forcing it can give different predictions.

Run the complete demonstration with `brain run < scripts/discovery.jsonl`. For a custom model, use `/causal` with the object inside `case`, or submit a JSON line.

```json
{"op":"causal","case":{"model":{"nodes":[{"name":"front","p":[0.5]},{"name":"wind","parents":["front"],"p":[0.1,0.9]},{"name":"rain","parents":["front"],"p":[0.1,0.9]}]},"query":{"target":"rain","observed":{"wind":true},"set":{"wind":false}},"contrast":"wind"}}
```

Each node has a table of probabilities of being true. List parents in binary order, with the first parent as the most significant bit. For two parents, the rows are 00, 01, 10 and 11. The input node order is arbitrary. The network must be acyclic and contain at most ten nodes. The four answers in this example have different meanings.

| Output | Meaning | Probability of rain |
|---|---|---:|
| `prior` | All cases | 50% |
| `observed` | Cases with wind | 82% |
| `intervened` | Set wind off across the population | 50% |
| `counterfactual` | Set wind off in the originally windy cases | 82% |

The model assumes one independent, uniformly distributed latent number per node, reused across worlds. Other structural assumptions can produce different counterfactuals from identical observational data. Impossible evidence gives null conditional estimates. The optional `contrast` compares setting a treatment on versus off, independent of the query's evidence. Specify a `mediators` list for additional direct and indirect effects.

Use `/study` with a design as in [the example](scripts/discovery.jsonl). The optional `world` is a virtual simulator. Omit it for manual observations. A `/think` action can reserve a trial. Reply once with `/result {"serial":1,"value":true}`, using the actual serial. End a study with `/end-study`. JSON commands are `study`, `think`, `trial_result` and `end_study`. A study has 2–16 hypotheses, 1–16 tests, and 1–4,096 independent measurements. Each test either observes a subpopulation or forces variables. A manual result is credited to exploration even if other actions intervened. See [methods and results](docs/research/README.md#learning-through-intervention).

## Predicting a movement

In chat, `/reach 0.45 {"gain":0.65,"bias":0.08}` predicts and simulates one reach. Omit the JSON for a standard hand. To connect your own environment, use `/predict 0.45`, read the returned command and pass the resulting measurements to `/contact`. The equivalent JSON lines for the first movement in a fresh brain are

```json
{"op":"reach","target":0.45}
{"op":"contact","observation":{"id":1,"felt":0.37,"seen":0.25,"felt_sd":0.08,"seen_sd":0.04,"asynchrony_ms":10,"delay_ms":90}}
{"op":"report"}
```

Use the returned ID. An outstanding prediction expires after three simulated minutes, an interrupt or sleep. Completed trials advance the step API one minute. All positions and commands are in [−1, 1]. Positive is rightward. `asynchrony_ms` is the offset between sensory signals. `delay_ms` is the time from command to movement. Only one reach may be pending.

A disagreement between sight and touch, an unexpected movement or a missed target can change attention, reward, affect and the agent's subsequent estimate of control. The agent learns how to compensate for the hand's gain and bias. Wiring options under `motor` include `fusion` (`infer`, `always`, `proprioception`), `adaptive`, `common_prior`, `control_prior`, `goal_weight` and `change_rate`. See [the experiments](docs/research/README.md#what-moved-my-hand) for how the learner handles a sudden change.

## Tracking a story

The simulator can answer a complete scenario in one message or track a named cast over many turns. The following session runs without weights. The English `Story:` prefix starts a new scenario and `Continue story:` adds events. Each message must pass the same attention and sleep gates as ordinary speech.

```text
Story: Mara entered the studio. Leon entered the studio. The key is in the bowl.
Continue story: Mara left the studio. Leon moved the key to the desk.
In the story, where is the key?
In the story, where will Mara look for the key?
/think
Continue story: Leon left the studio. Mara entered the studio.
In the story, where does Leon think Mara will look for the key?
```

The answers in order are **desk**, **bowl**, and **bowl**. Up to eight people and sixteen objects fit in a scenario. Use one word or an underscore for each name. A person sees the contents of a room upon entry. A private report such as “Mara told Leon that the key is in the drawer” is assumed trusted by the recipient. It cannot move the key or tell bystanders. Unknown events reject the entire update. These are assumptions of the simulated story. The agent can notice a discrepancy during `think` and name it without changing anybody’s knowledge.

## Experiments and verification

See [research, code paths and measurements](docs/research/README.md), [mechanisms and references](docs/design.md) and [the earlier prototype log](docs/results.md). The [Rust library](src/lib.rs) can be embedded directly. `Brain::execute` is the step API. `ReflexModel::decide` accepts an already validated stimulus and needs no allocation or I/O.

```bash
scripts/check.sh
cargo run --release --locked --example access
cargo run --release --locked --example matched
cargo run --release --locked --example sources
cargo test --release --test confidence a_local_model -- --ignored --nocapture
cargo test --release --test runtime pipe_roundtrip -- --ignored --nocapture
# With the two model servers started
cargo test --release --locked --test confidence --test review -- --ignored --test-threads=1 --nocapture
cargo test --release --test runtime live_ -- --ignored --test-threads=1 --nocapture
cargo run --example evaluate -- --single
cargo run --example evaluate
cargo run --example evaluate -- --single --transfer
cargo run --example evaluate -- --transfer
```
