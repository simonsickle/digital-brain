# Hearing a possible feeling in someone's words

The optional listener helps the agent notice emotional language that its [social rules](social.md) miss. Try “I had a horrible day.” A negative cue can raise the agent's concern and make it more likely to reach out. Try “I had an amazing day!” from the same starting state. The cue is now positive. Compare the two replies and ask “Why did you feel that way?” to see how the simulation used the cue. The agent can also abstain.

## Try it locally

On Linux with a recent Rust toolchain, run these commands from the project root. The first downloads the official English training and development files, verifies their SHA-256 digests, fits a small classifier in Rust and keeps the weights under `.local/tone/`. The dataset includes potentially offensive comments. A language model server is optional.

```sh
scripts/tone.sh fit
target/release/brain --tone-model .local/tone/listener.bin repl
```

Use `bin/brain` in the binary distribution. The REPL accepts these lines individually.

```text
/tone I had a horrible day.
/tone I absolutely adored that concert.
/tone My morning commute took 18 minutes.
I had a horrible day.
/self feelings
:show experience.concern
```

In the browser, launch `BRAIN_TONE_MODEL=.local/tone/listener.bin scripts/lab.sh offline`. Type a message and press **Check tone** before sending it. Or run a JSON command such as `{"op":"tone","text":"I feel terrible."}` through `brain --tone-model .local/tone/listener.bin run`. The preview shows all three probabilities, whether the text was eligible and any cue that could be added. It does not advance the clock, save the message, cancel a pending thought, use a model server or consume a grade. An awake agent with reporting enabled is required.

## What changes when you send a message

1. The ordinary sensory and social rules run first. A statement of bereavement, a physical alarm or explicit sensory input takes priority.
2. Only a winning, awake, unstructured message can use the classifier. Its first word must be I, my, we or our. Further checks exclude questions, several common types of reported or hypothetical speech and messages with an existing affect signal. Simply inspecting probabilities does not guarantee that a later message will pass the attention gate.
3. A strong enough positive or negative prediction supplies one modest speaker cue. The probabilities appear in `turn.context.signals.tone_estimate` when the inference is used. A prediction cannot specify a death or injury. It cannot grade a reply or supply reward.
4. The existing appraisal uses the social situation, prior state and sensitivity to determine the reaction. The cue is an input to that process. It does not directly select an action or overwrite the agent's mood.

The listener is optional and read-only during conversations. A saved brain contains the effects of prior perceptions but omits the listener weights. Load them again on restart. Training uses only the supplied TSV files.

## Design and evidence

[Demszky et al.](https://arxiv.org/abs/2005.00547) describe the 27 emotion labels and neutral annotations in GoEmotions. We use their [sentiment groups](https://github.com/google-research/google-research/blob/2adf640a14f11025ae5a9d0ec493b78530d276d3/goemotions/data/sentiment_mapping.json) to estimate only a broad sign. These labels reflect readers' judgments of English Reddit comments. Sarcasm, context, dialect and differences among communities can all change the result.

The design draws on [Joulin et al.](https://arxiv.org/abs/1607.01759) for efficient text classification and [Weinberger et al.](https://arxiv.org/abs/0902.2206) for signed feature hashing. It is a linear softmax model with word, word pair, four-character, negation and punctuation features. Each row is normalized. Hash collisions can discard useful distinctions. Training uses [AdaGrad](https://jmlr.org/papers/v12/duchi11a.html) followed by [temperature scaling](https://arxiv.org/abs/1706.04599) on development examples. The final model is about 3 MiB. The weight file contains no vocabulary or examples. Learned weights can still reflect individual examples and corpus biases.

See the [frozen evaluation protocol](protocol.md#expressed-tone-accuracy) for label mapping, comparisons and input hashes. Run `scripts/tone.sh score` to download and score the separate test file. The classifier's highest-probability guess and the agent's much more selective use of these guesses answer different questions.

## Development check

Training used 43,410 rows. The selected temperature was 1.2. On [5,426 development comments](tone-dev.json) the most likely sign or unclear class matched 3,828 labels. Of 614 eligible messages the final policy added 125 speaker cues. Human labels agreed with 105 signs, disagreed on four and were unclear for 16. Development results include temperature selection. The held-out comparison is separate.
