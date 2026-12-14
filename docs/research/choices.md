# Testing a decision in another order

A language model can prefer one answer label even when the text moves to another slot. [Pezeshkpour and Hruschka](https://arxiv.org/abs/2308.11483) study sensitivity to option order. [Zheng and colleagues](https://arxiv.org/abs/2309.03882) describe a cyclic permutation baseline in section 3.1. The agent borrows the cyclic design. It makes an adaptive decision about repeating a question and uses a geometric mean when it has all the log probabilities. This differs from the paper’s arithmetic mean and from its learned prior correction.

## Try a question

Use the local fast model and a running server. In chat or the REPL try the following.

```text
/pick Think carefully. Which word is a color? | silk | red | horse
/self confidence
```

For a machine-readable demonstration run `target/release/brain --llm run < scripts/choices.jsonl`. The response contains `audit.selection`. Use the reply for the final label and `votes` for the label chosen on each pass, mapped back to its original position. The first gap is in natural log units. It measures preference for the leading token. Only observed grades update the reliability estimate.

## Selection policy

1. Accept a standalone question with 2–6 distinct options labeled A onward or 1 onward, one option per line, and an explicit request for just the label. The parser rejects common interdependent choices such as “A and B” and “all of the above”. Other forms use the usual language route. A user can still write a dependency this small parser misses.
2. Keep the chosen action. The local model is asked to select one token under a grammar. The stem and option text are the entire task. The mood and body affect resources and the upper limit on effort. The fast model retains its enabled adapters. A live sensory interrupt still has priority. Described events inside an explicit exercise are treated as hypothetical.
3. When resources are at least 0.48 and the budget exceeds 80 tokens, review if the first log score gap is below 2.0, scores are incomplete, the agent is retrying, the relevant past grades are poor, or careful reasoning was explicitly requested. Otherwise stop after one presentation.
4. A review cycles each alternative through every position, then compares the sum of its log probabilities. Normalizing each row over the valid labels would subtract the same constant from every total. If any score is missing, use vote counts for the whole cycle. Retain the first selection when it ties for first. An interrupted review keeps the original answer and marks it unchecked.
5. Agreement and disagreement are recorded separately. One model voting repeatedly can be consistently wrong. The procedure does not establish an answer by proof. The self-report distinguishes the number of votes from earlier correctness grades.

The specialized path uses the loopback server's grammar and token scores. `--plain` and the fast model's `--full-context` use the conventional chat path. The [evaluation plan](protocol.md#sensitivity-to-option-position) fixes the sample, controls and metrics.
