# Extracting answers from a source

The reader is a 12-layer, 384-wide MiniLM encoder with 12 attention heads. Its two outputs score possible starts and ends of an answer inside a supplied paragraph. It reserves the classification token for the case where the passage has no answer. The returned text always comes from byte offsets in the original passage. Even an irrelevant passage will usually have a highest-scoring span, so displaying that span without the abstention decision would be misleading.

[deepset](https://huggingface.co/deepset/minilm-uncased-squad2) trained the [Microsoft MiniLM](https://arxiv.org/abs/2002.10957) model on [SQuAD 2.0](https://arxiv.org/abs/1806.03822). [The pinned checkpoint](https://huggingface.co/deepset/minilm-uncased-squad2/tree/934656cdda79824eabf503ed56e15c01ddbdbe3f) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The download script keeps the files unmodified and verifies their SHA-256 digests. The weights and benchmark articles are separate downloads. The Rust runtime repacks projection matrices in memory. It runs in float32 on one CPU thread per reader call. It selects AVX-512F, AVX2 with FMA, or the portable implementation at runtime. It has no Python, ONNX or network dependency during inference.

## Reproduction

The following assumes the two article files from the [protocol](protocol.md). Each line is one original article object, including its paragraphs, in dataset order. Use the original English text. The `run` pass deserializes only the questions and contexts. It writes predictions in the same order even when work finishes out of order. The separate scorer reads the annotations. Each file pair must refer to the same split and order.

```bash
scripts/reader.sh
cargo test --locked --release --test extraction -- --ignored
cargo build --release --locked --example extract
E=target/release/examples/extract
$E run .local/reader train-articles.jsonl --threads 3 > train-spans.jsonl
$E fit train-articles.jsonl train-spans.jsonl scale.json
$E run .local/reader test-articles.jsonl --threads 3 > test-spans.jsonl
$E score test-articles.jsonl test-spans.jsonl scale.json
```

Each input contains at most 64 question pieces and 384 pieces in total per window. Windows share 30 context pieces. There are at most four windows. A predicted answer can span at most 30 pieces. The score is the best legal start plus end score minus the sum of the two scores at the classification token in the same window. The best margin across windows wins. A positive margin triggers an answer for the exact match and token F1 comparison. Scores use lowercase, removal of ASCII punctuation and English articles, normalized spaces and multiset token overlap. A nonempty span is always an attempted answer. A normalized empty span cannot count as abstention.

We also fit two logistic curves to the margin on the development articles only. One predicts whether a passage contains any answer. The other predicts whether the selected span matches a reference after normalization. The latter is stricter. Neither curve measures source truth, domain expertise or validity after selecting the best of several documents. These articles contain many adversarial questions designed to have no answer. Numbers from this distribution may transfer poorly to short notes, web results or science abstracts. The checkpoint's authors used the public validation file for evaluation. Holding out articles here isolates our calibration and implementation only.

## Independent checks

Before article scoring, an independent NumPy implementation loaded the original projection matrices and used SciPy's `erf` and softmax. Five short unrelated questions gave margins 13.336472, −0.974056, 14.040269, −14.544467 and 16.831104. The maximum absolute difference for the Rust AVX-512F path was below 0.00004 on that check. [The regression test](../../tests/extraction.rs) covers the same spans and margins, a later window and empty input. The tokenizer preserves the original UTF-8 range for accents and trailing combining marks. It implements English uncased WordPiece with common punctuation and character ranges, not every Unicode transformation used by other BERT tokenizers. Packed matrix tests include partial tiles and an independent dot-product calculation. The `unsafe` blocks in the CPU kernels cover only the instruction intrinsics and address calculations on dimension-checked private buffers.
