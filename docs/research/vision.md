# From pixels to visual features

The optional encoder runs the [timm MobileNetV3 Small 1.0 LAMB checkpoint](https://huggingface.co/timm/mobilenetv3_small_100.lamb_in1k/tree/76b303ec28c466e9df37f4745dfb7aef20ab87ae) locally in Rust. The checkpoint is by Ross Wightman and contributors, trained on ImageNet-1k and distributed under Apache 2.0. It is downloaded separately. The implementation follows [Howard et al., 2019](https://arxiv.org/abs/1905.02244), including depthwise filters, squeeze and excitation, and hard swish. It omits the fixed 1,000-way classifier. No image content is sent to a service.

```sh
scripts/vision.sh
cargo test --locked --release --test vision -- --ignored
```

Call `brain::vision::Encoder::load` on the directory `.local/vision` once. Its `encode` method accepts an `image::RgbImage` with sides from 1 through 4096. It takes a centered square covering seven eighths of the shorter side and resizes it to 224 pixels with a Catmull–Rom filter. This crop can miss subjects near the edges. Cropping first limits intermediate memory on long thin pictures. Interpolation and edge samples can differ from a full-image resize followed by a center crop.

The output is the 1,024-dimensional vector after global average pooling, the final head projection and activation, scaled to length one. It describes similarity and carries no label. The underlying model can inherit biases from its training data. Feature vectors are sensitive information, even when the original pixels are discarded.

## Numerical check

The reference used timm 1.0.22 and CPU PyTorch 2.8.0 with the identical safetensors file. The reference ran in evaluation mode. The input after cropping is the deterministic RGB pattern in [the release test](../../tests/vision.rs). For a zero-based pixel `(x, y)`, the channels are `3x + 7y`, `x² + 17` and `floor(y/8) XOR x`, each reduced modulo 256. Convert to [0,1], subtract `[0.485,0.456,0.406]` and divide by `[0.229,0.224,0.225]` channel by channel. Run `forward_features`, then `forward_head(pre_logits=True)` and L2-normalize the result.

On the tested x86-64 machine the mean absolute difference across all coordinates was 1.13 × 10⁻⁷ and the largest was 1.08 × 10⁻⁶ or smaller. The regression test checks the norm, mean and eight coordinates, with room for different floating point instructions. The text reader and the image projection layers share a matrix kernel with portable, AVX2/FMA and AVX-512 implementations. Reflex decisions do not call the encoder.

## Learning from labeled views

[Snell, Swersky and Zemel](https://arxiv.org/abs/1703.05175) describe classification with a mean embedding for each class. [Wang et al.](https://arxiv.org/abs/1911.04623) show how feature normalization affects simple nearest-neighbor methods. Here the network is frozen. Each demonstration adds its normalized vector to a running sum for a user-named category. Recognition ranks the cosine similarity to those sums. The sum and number of views also indicate how tightly the examples cluster. No update happens when the brain just inspects a picture.

A 64-bit FNV-1a fingerprint of the 224-pixel RGB crop prevents a repeat from adding another vote. It can collide and changes if even a single pixel changes. It is a duplicate check, unsuitable for authentication. A repeated crop retrieves the observer's label with a conventional record score of 99%. This score is outside the visual calibration study. Forget the label to remove its prototype and its duplicate history. The limits are 32 categories and 64 different views per category.

## Testing recognition and uncertainty

Use the [CIFAR-10 binary version](https://www.cs.toronto.edu/~kriz/cifar.html) from Alex Krizhevsky, Vinod Nair and Geoffrey Hinton. Its 32×32 images are small enough that many objects are hard to identify. The test asks whether examples and a frozen visual representation can transfer across pictures. The ten concepts overlap the original network's training domain. This does not measure learning vision from scratch.

```bash
scripts/vision.sh
cargo build --locked --release --example visual
mkdir -p .local/vision
(
  cd .local/vision
  curl -fL --proto '=https' --proto-redir '=https' https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz -o cifar.tgz
  echo 'c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd  cifar.tgz' | sha256sum --check &&
    tar -xzf cifar.tgz cifar-10-batches-bin/{data_batch_1,data_batch_2,test_batch}.bin
)
p=target/release/examples/visual
d=.local/vision/cifar-10-batches-bin
$p fit "$d/data_batch_1.bin"
$p test "$d/data_batch_2.bin" "$d/test_batch.bin"
```

The first command estimates the coefficients. It prints the result without changing the source tree. The second uses the [frozen coefficients](../../calibration/vision.json) compiled into the program. Use `--trials path.jsonl` before the subcommand for individual predictions. Exact arithmetic can vary with CPU dispatch.

* In development, reserve the first 200 distinct central crops of each category for teaching and use the rest of batch 1 as queries. For testing, reserve fresh support from batch 2 and use only the official test batch as queries. Exclude repeated central crops within each study. Use complete groups of 32 queries in file order.
* Start each trial with a new memory. Choose 1, 2, 4 or 8 labels and 1, 2, 5 or 10 examples per label. Draw examples without replacement within a trial. For each of these 16 combinations the true category is included once and withheld once per group. A withheld category forces every candidate to be wrong. The learner sees the labeled examples and the query image. Only the evaluator knows whether the category is missing.
* The comparison method uses the mean of each RGB channel in each cell of an 8×8 grid, then nearest squared Euclidean distance to a mean grid. Both methods see the same teaching examples.
* Estimate the chance that the **highest-ranked category** matches the query. The seven logistic predictors are a constant, five times the top cosine, five times its lead over second place (zero without competition), log number of categories, log best category support count, whether a competitor exists and five times one minus concentration. Concentration is the length of the mean vector. Minimize summed log loss with half the squared norm of the six non-intercept coefficients as the penalty. Use probabilities in [0.01, 0.99], capped at 0.50 for two candidates within 0.000001 cosine. Counts above the studied range use 8 categories or 10 examples respectively.
* Below 30% the agent withholds the suggested name and asks for a label. From 30% up to 85% it offers a suggestion and asks for help. At 85% or above it reports a strong resemblance. Evaluation scores the top candidate even when the spoken response withholds it. The curiosity signal uses the same `4p(1−p)` curve as other estimates.

The test intentionally includes many unknowns. A household where most images are familiar, an unusual camera angle, unrelated categories, imbalanced example counts or depictions outside the training domain can all change how these estimates behave. The experiment reuses support images between trials, so the trial outcomes need not be independent.

## Results

The fit used 8,000 development queries. The [test results](vision-results.json) cover 9,984 other queries, half with an unfamiliar category. In 3,744 trials with a familiar category and more than one candidate, the highest-ranked label was correct **74.9%** of the time. The grid method got 40.6%. With just one candidate the familiar condition is trivial, so those trials contribute only to the overall confidence measurements below.

| Views supplied per category | Right label present, 2–8 categories | Top choice correct |
| ---: | ---: | ---: |
| 1 | 936 | 62.5% |
| 2 | 936 | 72.9% |
| 5 | 936 | 80.9% |
| 10 | 936 | 83.2% |

Each row uses different queries. These rates describe the test as a whole. An extra example can move a prototype the wrong way for an individual image.

| Initial confidence | Trials | Mean estimate | Correct top choice |
| --- | ---: | ---: | ---: |
| Doubtful | 4,337 | 16.5% | 751 (17.3%) |
| Tentative | 3,575 | 46.1% | 1,646 (46.0%) |
| Likely | 1,437 | 74.7% | 1,073 (74.7%) |
| Strong | 635 | 90.3% | 581 (91.5%) |

Overall Brier score was 0.1781, compared with 0.2411 for the constant development match rate. Strong guesses covered 6.4% of queries. They included 49 of 4,992 unfamiliar images and five mistaken choices among familiar categories. The model can make a strong mistake. A similarity score or a confident reaction does not independently confirm a label.
