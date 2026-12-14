# Searching a local reference library

The question here is whether a relevant article can be found quickly enough to check a tentative answer. A high retrieval score only means that the words in a passage match the query. A passage may be out of date, mistaken or about someone else.

## Private articles

The indexer takes one JSON object per line on standard input. It reads `title`, `text` and an optional `id` (also accepted as `_id`). Extra metadata, links and paths receive no special treatment. Use a new output path when updating the source. Every row is a separate document, even when two rows share a title.

```bash
cargo build --release --locked
mkdir -p .local
target/release/brain index .local/notes.idx <<'ARTICLES'
{"id":"note-1","title":"Museum inventory","text":"The blue case holds a brass dial."}
{"id":"note-2","title":"Restoration","text":"Mira restored the brass dial in 2001."}
ARTICLES
target/release/brain find .local/notes.idx "Who restored the brass dial?" --limit 2
```

Use one-line titles of up to 512 characters, IDs of up to 2,048 bytes and text of up to 32,768 bytes. A line including the newline may use up to 128 KiB. Split larger documents into passages and keep a source identifier for each passage. An empty or malformed local article stops the import. Installation requires a filesystem supporting hard links. On Unix, the output is created with owner-only permissions. The text remains readable by anyone who can read the file. Keep private indexes out of Git.

## Optional historical collection

Run `scripts/library.sh` from a source checkout or Linux distribution with `curl`, `sha256sum` and `unzip`. This fetches the [BEIR DBpedia-Entity archive](https://github.com/beir-cellar/beir#beir-datasets) once. The script checks the SHA-256 digest and streams only the corpus into the indexer. It installs the completed file only after the pipeline succeeds and the document count matches. The archive and index stay under `.local/references/`. A subsequent invocation leaves an existing index in place. Use the original trusted input to rebuild a damaged file. The format validates boundaries and lengths but does not authenticate an index.

```bash
scripts/library.sh
target/release/brain find .local/references/dbpedia.idx "Marie Curie" --limit 3
target/release/brain find .local/references/dbpedia.idx "Marie Curie" --title
```

The data comes from [DBpedia-Entity v2](https://github.com/iai-group/DBpedia-Entity/) as distributed by [Thakur et al. in BEIR](https://arxiv.org/abs/2104.08663). See the [dataset card and CC BY-SA 4.0 terms](https://huggingface.co/datasets/BeIR/dbpedia-entity) and the [DBpedia attribution guidance](https://www.dbpedia.org/about/). Respect attribution and share-alike requirements when sharing excerpts or transformed data. The project does not bundle the articles. This historical collection is unsuitable for current facts.

One of the 4,635,922 input records is a partial timestamp with `#` for both title and ID. The DBpedia importer skips this placeholder, replaces control characters with spaces, uses the ID for a missing title and clips overlong fields on UTF-8 boundaries. The checked archive has SHA-256 `e4c13080b5399a19e02b04c908c485f8997ac9e265a06ef5f9f28c3f1134c472`.

## Retrieval

The [builder](../../src/research/library/build.rs) keeps compact posting lists in memory while streaming article text to disk. The final file stores UTF-8 article records, gap-encoded postings and directories for records, terms and names. Searching loads only the directories into memory. A word's complete bytes must match after a hash lookup. Phrase order, synonyms, negation and ambiguous names can all affect the result in ways this word index misses.

For a known name, `--title` checks a [separate directory](../../src/research/library/titles.rs). It compares full normalized names after looking up their hashes. Punctuation, accents and case usually do not matter. It preserves `+` and `#`. A search for “Ether” can retrieve “Ether (album)” and “Ether (film)” alongside “Ether”. Asking for “Ether (film)” restricts the lookup to that qualifier. Unqualified entries come first and the reader checks at most 128 candidates per hash. This lookup can miss aliases, conflate names or miss a rare article with many namesakes. The BM25 comparison below uses the word index alone.

The [ranker](../../src/research/library/retrieval.rs) uses the existing English tokenizer and BM25 with `k1 = 1.2`, `b = 0.65`. Title occurrences weigh 2.2 times a body occurrence. Stored frequencies saturate at three in the title and fifteen in the body. Ties follow input order. Coverage is the fraction of the query's inverse document frequency accounted for by matches. A missing word lowers coverage. Coverage and score are distinct from the probability that a suggested answer is true.

The reader accepts at most 512 characters in a query and can return at most 100 articles. It selects up to 24 distinct terms in order of increasing document frequency, stopping before the total exceeds one million postings. A very common word may therefore produce no results. Both ranking methods in the experiment get the same terms, postings and limits. The index caps are six million documents, eight million terms, 250 million postings and a 12 GiB file. Building a large collection requires enough RAM for its vocabulary and postings.

## Search for a definition

Suppose the question is “What is the capital of France?” The relevant passage might be filed under *Paris*. A search for words in the question ranked that article below the first hundred hits in this archive. You can inspect the opening statement directly.

```sh
target/release/brain find .local/references/dbpedia.idx --definition 'What is the capital of France?'
target/release/brain --library .local/references/dbpedia.idx chat
```

In chat, try `/research What is the capital of France?` and `/self confidence`. This works without a model. It also works on private articles where the title names the answer and the first sentence states the relation.

The [parser](../../src/research/library/statements.rs) recognizes simple English “Who is the … of …?” and “What is the … of …?” questions. It intersects the lists of articles containing each content word. A complete search has a budget of 24 distinct terms, a million postings, 4,096 articles and 4 MiB of article data. A JSON `null` means the question is outside this grammar or the search exceeded a budget. An empty list means the search completed without a match.

The answer must begin the source text and match its title or the title before a qualifier. The article must state the requested relation in the present tense. The parser handles some pronunciation notes and alternate names. It returns up to three distinct answers, with the text up to the end of the relation. It can miss alternative descriptions, confuse similarly named places or encounter a statement that is wrong or obsolete.

Only the capital relation can directly settle a question this way. The agent gives a unique statement its initial confidence for a cited record, 84%. This is a design choice. The neural reader's learned estimates apply only to its own extractions. When a supported extraction agrees with the statement, the old estimate stays in place. Disagreement or conflicting definitions leave the question unresolved. Other relations only suggest material to read.

### Checks on capital questions

These [counts](definitions-results.json) measure the definition search alone. We omitted questions containing an accepted answer. An exact match requires the entire extracted name to equal an accepted alias after case and punctuation normalization.

| Sample | Eligible | Completed searches | Answered | Exact |
| --- | ---: | ---: | ---: | ---: |
| PopQA development | 111 | 111 | 32 | 32 |
| PopQA reserved subjects | 37 | 37 | 8 | 8 |
| Countries | 186 | 184 | 87 | 85 |
| Countries after removing overlapping questions | 142 | 140 | 66 | 64 |

The last row removes country questions whose normalized text also appeared in the first 3,600 PopQA cases. Excluding overlap, the rule answered 46.5% and matched 97.0% of those it answered. The two spelling differences were Reykjavík versus Reykjavik and St. John's versus Saint John's. Both count as misses. Eight answers on the smaller reserved sample give limited evidence of performance. The country list also excludes some multi-capital cases. These checks do not establish the reliability of other relations or private sources.

Use the [PopQA and countries files](token-confidence.md) and the reference index installed above. The command needs no model.

```sh
cargo build --locked --release --example popqa
target/release/examples/popqa definitions .local/references/dbpedia.idx \
  .local/popqa/popQA.tsv .local/popqa/countries.json
```

## Reproduce the relevance experiment

```bash
R=.local/references
unzip -p "$R/dbpedia-entity.zip" dbpedia-entity/queries.jsonl > "$R/queries.jsonl"
cargo build --release --locked --example catalog
for split in dev test
do
  unzip -p "$R/dbpedia-entity.zip" "dbpedia-entity/qrels/$split.tsv" > "$R/$split.tsv"
  target/release/examples/catalog "$R/dbpedia.idx" "$R/queries.jsonl" "$R/$split.tsv"
done
```

[The evaluator](../../examples/catalog.rs) compares BM25 with a count of distinct overlapping words. Only the question reaches the ranker. Each query is paired across both methods. The order alternates to spread disk cache effects. Unjudged passages score zero. A hit means at least one positive relevance judgment within the cutoff. Recall divides the number of relevant results retrieved by the number of known relevant documents for that query. MRR averages the reciprocal of the first relevant rank, with zero for a miss. Normalized discounted cumulative gain uses the judgment as a linear gain divided by the base-two logarithm of one plus rank, normalized by the ideal ordering. All measures average across queries. The confidence interval resamples paired query differences 5,000 times with replacement.

## Results

| Split | Method | Hit at 1 | Hit at 10 | Recall at 10 | MRR at 10 | nDCG at 10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 67 development queries | Word overlap | 22.4% | 74.6% | 14.2% | 0.399 | 0.210 |
| 67 development queries | BM25 | 53.7% | 94.0% | 26.9% | 0.686 | 0.395 |
| 400 test queries | Word overlap | 29.3% | 65.0% | 13.0% | 0.408 | 0.210 |
| 400 test queries | BM25 | 49.8% | 81.0% | 20.6% | 0.601 | 0.326 |

BM25 placed a relevant article first on 199 of 400 test queries. It found one in the top ten for 324. The average increase in nDCG at ten was 0.116, with a paired 95% bootstrap interval from 0.092 to 0.140. An independent scoring program reproduced the means from the ranked article IDs. These metrics evaluate a document search. They do not establish that an article contains the requested fact or that the reader can identify it.

The release build produced 4,635,921 articles, 2,874,335 distinct terms and 125,300,758 postings. Two articles had a field shortened. The index used 2,184,214,316 bytes on disk with about 115 MiB of in-memory directories. With local language inference and a second import sharing four CPU cores, opening the file took 1.28 seconds for the test run. After opening, BM25 took 26.9 ms at the median and 58.6 ms at the 95th percentile for ten results. These request times include reading the articles. They exclude neural reading and any cost for starting a new process.
