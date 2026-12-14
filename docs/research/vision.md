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
