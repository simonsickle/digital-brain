# When to use an exact operation

A small language model replied “Human” to “Write the word human backwards.” Spelling and comparing characters are convenient cases where a program can do the work, verify each step and free the language model for other problems. The same mechanism handles several other bounded tasks through ordinary conversation, with or without an LLM.

Try one line at a time in the [REPL](../repl.md) or lab. The checks in the lab and the JSON audit explain the result. A JSON command such as `{"op":"say","text":"How many r's are in strawberry?"}` works in the REPL or in `brain run`.

| Message | Reply | Method |
| --- | --- | --- |
| Write the word human backwards. | namuh | Reverse grapheme clusters |
| Reverse “a👩🏽‍🚀b” | b👩🏽‍🚀a | Keep the astronaut sequence together |
| How many r's are in strawberry? | 3 | Also report positions 3, 8 and 9 |
| What is the third letter in “O'Neill”? | e | Count alphabetic graphemes from one |
| Is “A man, a plan, a canal, Panama!” a palindrome? | Yes | Ignore non-alphanumeric graphemes |
| Sort alphabetically: New York, Oslo, New Delhi | New Delhi, New York, Oslo | Keep comma-separated phrases intact |
| False or True and not False | True | Negation, then conjunction, then disjunction |
| Close brackets: ([{ | }]) | Close the most recently opened delimiter first |
| Do I return to the start? Take 2 steps. Turn around. Take 2 steps. | Yes | Compare position independently of heading |
| (4 + 2) * -3 = | -18 | Use the existing rational arithmetic parser |

## Assumptions

* The [text routines](../../src/operations/text.rs) accept one unquoted word or a quoted literal. An explicit prefix such as “the word” disambiguates “Reverse the word this.” For sorting, use commas between phrases or spaces between single words. Duplicates are preserved. Sort keys use canonical Unicode normalization and lowercase comparison, without regional collation rules.
* Characters are extended grapheme clusters as described in [Unicode Standard Annex #29](https://www.unicode.org/reports/tr29/). Letters must contain an alphabetic code point. Character counting includes spaces and punctuation. Occurrence checks compare one grapheme at a time after normalization and lowercasing. Word counts and word indexing use Unicode word boundaries. The separate “reverse the words” command reverses whitespace-separated tokens with punctuation attached.
* The [logic routines](../../src/operations/logic.rs) parse both sides of every operator, even if the first would determine the result. Nesting is limited to 48 levels. The bracket task allows four pairs and rejects prefixes that no suffix can repair.
* [Navigation](../../src/operations/walk.rs) starts at the origin facing along positive Y. Turns change heading. A step to the side does not change heading. “Always face forward” excludes turns. The trace records displacement and final heading, with at most 128 commands.
* Input is limited to 1,200 Unicode scalar values, lists to 128 entries and a reply to 800 scalar values. Unsupported input can continue to other routes, including a configured language model. A complete literal task protects its contents from being mistaken for events. An actual measured alarm can still interrupt.
* The audit marks a supported calculation as exact within its interpretation. A person may have intended a different reading. The new `text` skill keeps the grades for literal work separate from creative writing. The forecast uses words and notation before evaluation, including when a problem is malformed. Research excludes quotations embedded in these tasks from both recent and consolidated observations.

## Reproduce the offline comparison

Use the [evaluation protocol](protocol.md#literal-reasoning-through-the-offline-interface). These commands use Bash and a local checkout containing the baseline commit. Add `--development` to examine just the five initial examples per task.

```bash
work=$(mktemp -d)
mkdir "$work/before"
git archive 6fe16a8 | tar -xf - -C "$work/before"
cargo build --release --locked --manifest-path "$work/before/Cargo.toml"
cargo build --release --locked --bin brain --example operations
base=https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/9ee07bd481feebf959a6b59d61ea57bdcf30964d/bbh
for task in boolean_expressions dyck_languages multistep_arithmetic_two navigate word_sorting; do
  curl -fsSL "$base/$task.json" -o "$work/$task.json"
done
target/release/examples/operations --data "$work" \
  --before "$work/before/target/release/brain" --after target/release/brain
```
