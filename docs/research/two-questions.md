# A question that creates its own follow-up

A designer is known by their work. A biography describes them by name. The agent has to find and check that name before it can identify the biography.

Run `scripts/reader.sh` once, then use the local reader.

```sh
target/release/brain --reader .local/reader run < scripts/curious-reader.jsonl
cargo test --locked --test chains
cargo test --release --locked --test extraction -- --ignored --test-threads=1
```

In the lab, open **Self-awareness & research**. Save the first source under “Instrument catalogue” and ask the question. The same experiment works in the REPL.

```text
/read Instrument catalogue | The copper barometer was designed by Maren Voss.
/research Where was the designer of the copper barometer born?
/self curiosity
/think
/time 1500
/read School register | Eva Voss was born in Prague in 1952.
/read Maren Voss (engineer) | Maren Voss was born in Ghent in 1954.
/self curiosity
/think
/self confidence
```

The first reading answers “Who designed the copper barometer?” The overall assessment is **partial**, with no place to score. The agent can ask once for evidence about Maren Voss. Giving the wrong person's biography does not activate this question. Giving a source with the full name does, even after sleep. In this example the second search answers **Ghent** and cites both passages. The open question closes. The earlier response is still available to grade.

## Scope

[Press et al.](https://arxiv.org/abs/2210.03350) study decomposing a question into intermediate answers. [Trivedi et al.](https://arxiv.org/abs/2212.10509) interleave retrieval with reasoning. [MuSiQue](https://arxiv.org/abs/2108.00573) tests whether multiple steps really are necessary. Here a small Rust grammar controls two readings, with a counterexample at each step.

* The question starts with “Where was” or “When was” and ends with “born?”, or starts with “Where did” or “When did” and ends with “die?”. The subject is “the ROLE of ITEM”. Roles include author, writer, designer, architect, director, inventor, composer, creator, founder, painter and discoverer.
* The [first step](../../src/research/chain.rs) searches for a work or object, asks who was responsible and checks for a direct relation in the quoted statement. An answer needs a passing reader score, a short name and an unqualified attribution. A title match alone cannot supply a name.
* Only named references or public sources already available to the request participate. The follow-up uses the name as data for the local reader. It never operates the REPL, initiates another network request or reads personal memories. Each step can read up to three distinct passages. The final report retains up to three citations with recomputed source links.
* The second step needs another document with the full name, an appropriate event and a plausible answer in the same statement. For a direct named question with a borderline span estimate between 0.55 and 0.80, the reader may try one equivalent wording. Promotion requires the same byte span and a second estimate of at least 0.80. The assessment preserves both readings.
* A successful answer quotes its final source first and the identifying source second. If either step finds conflicting answers, the report keeps the conflict. On a partial result the agent can cite a name only as an intermediate result. A saved chain is checked against the question and quotations when loaded.
* The combined [confidence](confidence.md) subtracts both estimated reading errors from one, floored at zero. Two estimates near 0.87 thus yield about 0.74. This score allows for mistakes in either reading. It has no independent calibration for the real-world truth of a composite answer.
* Forgetting the linking passage removes dependent findings and any outstanding cue that required the derived name. The retained conversation and original grade record remain distinct from the library. The current follow-up is recoverable only while its finding is among the last eight.

This is a narrow form of composition. Misspellings, different titles, pronouns, a common name shared by two people, multiple contributors and indirect descriptions can defeat it. A prepared example tests the mechanism. Performance on general multi-step reading requires separate measurement.

## Controlled reading experiment

Run `cargo run --release --locked --example biographies` after installing the reader. The [Rust experiment](../../examples/biographies.rs) starts a fresh brain on each trial. It supplies only passages and a question. The scorer compares the final supported span with the hidden target by exact string equality. When the requested fact is absent, a correct decision requires withholding an answer. An intermediate name alone earns no credit on an answerable question.

| Trial set | Correct on 64 answerable cases | Abstained on 64 controls |
| --- | ---: | ---: |
| Named person, original reader, `6afaf7c` | 55 | 64 |
| Named person, with second wording | 64 | 64 |
| Two sources, single reading, `67384fb` | 0 | 64 |
| Two sources, two questions | 64 | 64 |
| New roles, names, cities and voice, two questions | 64 | 64 |

[Current measured counts](biographies-results.json) use the CPU reader and code at `e038d1b`. The early comparison arms used the release CLI with the same inputs. The original reader abstained on all nine missed direct answers. The next version recovered eight birthplaces and one place of death on an identical span with a second wording. The single-question reader abstained on every two-source case. The change in coverage came from actually answering both parts.

There are 16 fictional profiles per set. Each has four answerable questions about locations or dates of birth and death, then four controls. The two-source cases add a distractor biography. Controls change the action, event, person or polarity. The transfer set switches from a passive design credit to active writing, composition, directing and invention credits. The same short sentence patterns recur, so these are mechanism tests with correlated cases. They cannot estimate general factual accuracy or language coverage. In a separate inspection of the first 1,000 HotpotQA validation questions, just one matched the narrow role and event form we searched for. Its title in the question differed from the source.
