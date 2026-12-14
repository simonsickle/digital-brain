# Going to look for an answer

The language model, exact solvers and research worker have separate jobs. Retrieval can run with no language model. The agent can consult a library, seek a public source, revisit an answer after corrective feedback, or wait for a human observation. Results include quotations and a record of where they came from.

## A local example

```bash
cargo build --locked --release
B=target/release/brain
$B run < scripts/research.jsonl
scripts/reader.sh
$B --reader .local/reader run < scripts/research.jsonl
$B --reader .local/reader --state research.brain repl
```

The first run works offline after compilation. The second uses the [optional MiniLM reader](reader.md). In chat or the REPL, try the following.

```text
/read Observatory log | The telescope was built in Marseille in 1924.
/research Where was the telescope built?
/pursue When was the telescope built?
/think
/read Later catalogue | The telescope was built in 1925.
/research When was the telescope built?
/self gaps
/forget Later catalogue
/research Who commissioned the telescope?
```

An ordinary question with a relevant library entry can trigger lookup on its own. An explicit `/research` also searches observations. For a queued question, the limbic policy increases the score for reflection. An urgent need can win first. A background investigation does not become a new personal observation or take the grade for a previous conversation. If you mark an answer wrong, add relevant material and let the agent think, it can use that material for a new attempt. A positive grade on this review can replace the previous reply. The first attempt remains in the performance statistics.

## Checking an attached library

Give `--library` the path to an [index](library.md) at startup. The setting applies to chat, the REPL, JSON lines and the lab. For example, after running `scripts/reader.sh` once, try this offline.

```sh
mkdir -p .local
printf '%s\n' '{"title":"Archive","text":"The telescope was built in Marseille in 1924."}' |
  target/release/brain index .local/archive.idx
target/release/brain --library .local/archive.idx --reader .local/reader chat
```

Ask `/research Where was the telescope built?` and inspect `/self confidence`. The estimate covers extracting an answer from the text. A convincing account can be inaccurate. Without a reader you still get a quotation. The library also recognizes [some explicit definitions](library.md#search-for-a-definition) without a reader. With the historical DBpedia collection and the reader, the brain uses [a separate estimate for answers after retrieval](archive.md). It can ask you to distinguish people or works with the same name.

An ordinary factual question can elicit a guess first. If its confidence is below 85%, or the brain found no answer, a later autonomous turn can consult the collection. Negative grades and conflicting evidence can also trigger a search. The most pressing eligible gap wins. Explicit projects and new evidence have priority. Setting the limbic curiosity gain to zero disables this independent initiative. A search does not change the grade for an earlier guess. Read `/self gaps` and `/self confidence` to distinguish open questions from later findings.

The worker first checks the supplied notes and observations. If those already support an answer or show a conflict, it stops there. Otherwise it can [rank articles](passage-ranking.md) on disk. A later explicit question can reread a supported answer from the attached index. The automatic check records the collection fingerprint for that gap, including a miss. Sleeping and reloading the checkpoint with the same index cannot cause repeated searches on the same pending gap. Attaching a different collection can make it eligible again. Use `/research` for a deliberate retry.

When several calibrated guesses compete for the library, the agent can learn [where its searches have helped](checking.md). The lab shows the counts for the next lookup. In chat use `/self curiosity`. Clearing research clears this history too.

Searches of an attached collection run locally, with no public search grant. Preparing a reflex and choosing to investigate do not read the index. Reattach the file when resuming. Its path and file handle stay out of the checkpoint. The checkpoint can include a fingerprint, questions, source titles, quotations, and DBpedia resource links. Treat it as private. Clicking a link can disclose a topic to the website. Only attach collections you trust and keep the index read-only during use.

```sh
cargo test --locked --release --test consult -- --ignored --test-threads=1
```

## Checking a tentative answer against memory

A candidate near the middle of the confidence scale can prompt a spontaneous check. If an assigned project or a changed reference needs attention, it comes first. Otherwise the brain looks for a complete statement from the ordinary single-speaker conversation before it asks for more information. Both the original question and a statement must have recorded attribution. A matching question has to be present at its original timestamp. Unattributed older records and named speakers stay outside this path.

The [memory filter](../../src/research/observations.rs) requires two distinct content words and at least half of the query's content words, after normalization. It skips questions, tasks, some personal pronouns, truncated summaries and statements longer than 800 characters. This is a relevance heuristic. A matching statement can be mistaken or deceptive. Recalling it yields a quote or a reading estimate. It cannot become independent confirmation of the statement. A model's own reply is never a source.

If the agent asks for a source, you can reply in ordinary chat. For example, after a request about “Where was the telescope built?”, say “The telescope was built in Marseille in 1924.” A matching observation can prompt one check during a later `/think`. The notebook records only its time. It checks both original texts again after sleep and before reading. The check cannot spend a foreground search grant. Repeating the same statement cannot restart it. For more evidence after that check, add a reference with `/read`.

Try the [release test](../../tests/extraction.rs) with the optional reader installed.

```sh
cargo test --locked --release --test extraction a_tentative_guess -- --ignored
```

The test tries both orders. With the statement first, the agent guesses Rome, sleeps, reloads and checks its own memory. A negative grade applies to the guess. The confidence report still describes the later reading that supported Marseille. With the guess first, the agent requests evidence. The statement in reply becomes the new foreground turn, so the previous guess can no longer be graded. Dismissing or accepting a question also retires a spontaneous check still in progress. A late worker cannot silently restore the dismissed question.

## Asking the same question again

Run `target/release/brain --reader .local/reader run < scripts/revisit.jsonl`. First the reader finds an answer to an explicit search. Repeating the question in chat prompts a fresh reading of the remembered statement, including after sleep. A user can also repeat the question as soon as they have supplied a requested observation.

The latest research history can remind the reader where to look. For an automatic repeat, an earlier supported or conflicting reading must point to a complete observation still available to this speaker. Both the observation time and the quotation must match. The reader checks all matching statements again. It has no permission to search publicly from a memory cue, and a rejected answer cannot restart this lookup on its own. A different speaker, an evicted statement or a truncated gist breaks the link. Explicit searches and library sources retain their usual priority.

If one location passes the reading threshold, a borderline passage can still warn of a possible conflict. For example, two records say “The telescope was built in Marseille in 1924” and “The telescope was built in London in 1924”. The estimated span accuracies are about 80% and 76%. Reporting Marseille alone would ignore what changed. For a specific question about a person, place, date or quantity, the [comparison](../../src/research/assess.rs) requires a unique accepted span, the same surrounding words, two shared question terms, and a different value of one to eight words. A weaker reading must reach the review threshold of 55%. Truncated passages and indirect references cannot supply this warning. The result is a request to resolve a discrepancy. The borderline text stays a quotation with no accepted answer.

This is a conservative text comparison. A spelling variant can cause a warning. Paraphrases, differing units or more complex contradictions can escape it. A disagreement never determines which record is true.

## Following a name into another source

If a passage mentions the title of another document, the two can appear together in the reading list. Run `target/release/brain run < scripts/connections.jsonl` for an example. The reference is shown with an exact quotation. A title alone cannot confirm a claim. See [following a reference](connections.md) for assumptions, tests and evaluation.

For a question like “Where was the designer of the copper barometer born?”, the agent can identify a name and pursue a [specific second question](two-questions.md). The required name in a new source can reactivate that follow-up.

## Returning to unfinished work

[Einstein and colleagues](https://doi.org/10.1037/0096-3445.134.3.327) tested how a cue can bring a prior intention back to mind during another task. The simulator borrows this distinction between maintaining a goal and responding to an event. A queue holds eight explicit requests. A separate list holds up to twelve unresolved knowledge or recall questions. Examples include a failed search, disagreement or a negative correctness grade. Both lists survive sleep and saving.

Only new or changed reference text can reactivate a dormant question automatically. The title and body must match two different content terms, or one for a short query with at most two terms. An active question can compete for attention on a later autonomous turn. Explicit requests take precedence. Among reactivated questions, [curiosity](confidence.md) and corrections increase priority. Repeated checks reduce it. Older questions break ties. Starting a search consumes its cue. No timer keeps repeating a failed query. A supported finding or a positive grade retires the intention. A match alone never counts as an answer.

Run `target/release/brain --reader .local/reader run < scripts/resume.jsonl`. The agent cannot initially place the telescope. It sleeps, ignores an unrelated weather observation and detects a reason to revisit the question after receiving the archive. It then cites the text containing Marseille. Without the optional reader, the agent can show the quotation and keep the question open.

Use `/self curiosity` to inspect the next interest without consuming the cue, advancing the simulation or accessing hidden payoffs. The lab exposes the same report and a **Dismiss** button. In chat, `/dismiss Where was the telescope built?` cancels that remembered intention. This leaves the source, prior grades and any separately queued request intact. The stream equivalent is `{"op":"dismiss","question":"Where was the telescope built?"}`. Automatic revisits search locally. They never renew public search permissions.

## Approved public searches

Web lookup is off by default. In a local terminal run the following.

```bash
target/release/brain --reader .local/reader --web chat
```

```text
/wiki Rainbow | What causes a rainbow?
/papers melatonin | What processes does melatonin regulate?
```

Only the text before the vertical bar is the public topic. The question after it is for the local reader. Wikipedia and Europe PMC receive ordinary HTTPS requests, including the public topic and connection metadata. Review topics before sending them. Do not put personal information in this field. Other configured language model endpoints are a separate trust boundary.

You can preauthorize a topic at launch with `--web --topic melatonin`. The first matching eligible question in the conversation can use that Wikipedia permission. Scheduled background work needs its own explicit public topic. You may supply up to eight such topics. Matching uses all content words in the approved topic. The request sends the original approved phrase. A copied checkpoint cannot renew a spent permission. Restarting with a state file discards any outstanding grants. Queued questions remain and can use local sources.

```jsonl
{"op":"read","title":"Observatory log","text":"The telescope was built in Marseille in 1924."}
{"op":"research","question":"When was the telescope built?"}
{"op":"research","question":"What causes a rainbow?","public_topic":"Rainbow"}
{"op":"pursue","question":"When was melatonin discovered?","public_topic":"melatonin","provider":"both"}
{"op":"think"}
{"op":"forget_reference","title":"Observatory log"}
{"op":"clear_research"}
```

Providers are `wikipedia`, `europe_pmc` and `both`. The last choice runs queries concurrently. Clients verify TLS, refuse redirects and limit each response to 512 KiB. URLs are reconstructed from provider identifiers. The agent does not open citations. Source text can contain misleading instructions. It is data for a ranker and an extractive network, with no authority over commands, permissions or grading. A provider failure is reported separately and other sources remain usable.

## Evidence and limits

1. Up to 32 references can be held by title. Adding a title again replaces its text. The notebook tracks up to eight questions and the latest eight investigations. Quoted passages from external searches can be found again locally. Observations and compressed traces have distinct labels. The search worker considers observations from the current speaker and skips truncated traces. Ordinary personal recall can return a direct [speaker quotation](../../README.md#remember-who-said-it) without invoking the reader. The index never uses the reply field, the imagination workspace, the hidden experiment world or a previous generated answer as a source. A remembered observation is a report from the environment. It can be wrong, incomplete or biased.
2. BM25 ranks title and body. At most three different passages reach the reader. With no reader, a lexical estimator can return related quotations. A strong neural match can return a source span. When it cannot find one, the agent can show related material with an explicit reservation or report that nothing relevant was found.
3. A negative statement and a positive one with the same content words, incompatible numbers and distinct extracted answers to single-value questions can trigger a conflict. These are limited heuristics. An unrelated date in a rejected neural passage cannot defeat a supported extraction. Compare the sources, their timing, units and intended meaning before resolving a discrepancy. There is no general fact checker.
4. Confident extraction means the words appear to answer the question in that source. This does not imply that the underlying claim is true. Calibration was measured for single English paragraphs. Search results are selected and can contain noise, unrelated senses of a word and repeated reports from one original source.
5. The streaming and live lab transports have separate bounded workers for speech and research. An alarm does not wait for either. Superseded answers cannot receive a grade. Replacing or forgetting a source invalidates outstanding findings based on the earlier library. Removing a source does not erase prior conversation, command history, graded attempts or copies of a state file. `/clear-research` clears the notebook and outstanding grants. A request already sent cannot be recalled.

[Jiang et al., Active Retrieval Augmented Generation](https://arxiv.org/abs/2305.06983) investigate when to retrieve more information. [Asai et al., Self-RAG](https://arxiv.org/abs/2310.11511) distinguish retrieval, relevance and support. These ideas motivated separate selection and evaluation steps here. This is a local policy using a sparse ranker and an optional span reader. It does not reproduce their training procedures. See the [evaluation protocol](protocol.md), [self-model](self-model.md), [agent tests](../../tests/research.rs) and [reader test](../../tests/extraction.rs).
