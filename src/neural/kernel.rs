//! Fixed-shape CPU matrix multiply for a batch of projections. Pack once
//! at load time. Each tile reuses a 32-wide weight strip across up to eight rows.
pub(crate) struct Dense {
    weights: Vec<[f32; 32]>,
    bias: Vec<f32>,
    input: usize,
}

impl Dense {
    pub fn new(input: usize, raw: &[f32], bias: Vec<f32>) -> Self {
        assert!(input > 0 && bias.len().is_multiple_of(32) && raw.len() == input * bias.len());
        let mut weights = vec![[0.; 32]; raw.len() / 32];
        for (o, row) in raw.chunks_exact(input).enumerate() {
            for (strip, x) in weights[(o / 32) * input..].iter_mut().zip(row) {
                strip[o % 32] = *x;
            }
        }
        Self {
            weights,
            bias,
            input,
        }
    }

    pub fn run(&self, x: &[f32]) -> Vec<f32> {
        assert!(x.len().is_multiple_of(self.input));
        let mut y = vec![0.; x.len() / self.input * self.bias.len()];
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx512f") {
            // SAFETY: dimensions were checked at construction and above.
            // The runtime CPU test precedes every call to this function.
            unsafe { self.wide(x, &mut y) };
            return y;
        }
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: same shape and dispatch checks as above.
            unsafe { self.medium(x, &mut y) };
            return y;
        }
        self.portable(x, &mut y);
        y
    }

    fn portable(&self, x: &[f32], y: &mut [f32]) {
        for (strip, weights) in self.weights.chunks_exact(self.input).enumerate() {
            let offset = strip * 32;
            for (row, out) in x
                .chunks_exact(self.input)
                .zip(y.chunks_exact_mut(self.bias.len()))
            {
                let mut tile: [f32; 32] = self.bias[offset..offset + 32].try_into().unwrap();
                for (v, w) in row.iter().zip(weights) {
                    for j in 0..32 {
                        tile[j] += v * w[j]
                    }
                }
                out[offset..offset + 32].copy_from_slice(&tile);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Dense;
    use std::arch::x86_64::*;
    // Each generated body reads two unaligned vectors, wholly inside its
    // 32-column strip. The end tile repeats its last input row for the
    // inactive lanes and stores just the real rows. Neither buffer aliases.
    macro_rules! kernel {
        ($method:ident,$features:literal,$n:literal,$lanes:literal,$load:ident,$store:ident,$splat:ident,$fma:ident) => {
            #[target_feature(enable=$features)]
            pub(super) unsafe fn $method(&self, x: &[f32], out: &mut [f32]) {
                let k = self.input;
                let m = self.bias.len();
                let rows = x.len() / k;
                for (strip, weights) in self.weights.chunks_exact(k).enumerate() {
                    for col in (0..32).step_by(2 * $lanes) {
                        let j = strip * 32 + col;
                        for row in (0..rows).step_by($n) {
                            let count = (rows - row).min($n);
                            // SAFETY: j + 2*lanes <= m and col + 2*lanes <= 32.
                            // There are rows complete inputs and matching outputs.
                            unsafe {
                                let mut a = [$load(self.bias.as_ptr().add(j)); $n];
                                let mut b = [$load(self.bias.as_ptr().add(j + $lanes)); $n];
                                let inputs: [*const f32; $n] = std::array::from_fn(|i| {
                                    x.as_ptr().add((row + i.min(count - 1)) * k)
                                });
                                for (d, ws) in weights.iter().enumerate() {
                                    let lo = $load(ws.as_ptr().add(col));
                                    let hi = $load(ws.as_ptr().add(col + $lanes));
                                    for i in 0..$n {
                                        let v = $splat(*inputs[i].add(d));
                                        a[i] = $fma(v, lo, a[i]);
                                        b[i] = $fma(v, hi, b[i]);
                                    }
                                }
                                for i in 0..count {
                                    let dest = out.as_mut_ptr().add((row + i) * m + j);
                                    $store(dest, a[i]);
                                    $store(dest.add($lanes), b[i]);
                                }
                            }
                        }
                    }
                }
            }
        };
    }
    impl Dense {
        kernel!(
            wide,
            "avx512f",
            8,
            16,
            _mm512_loadu_ps,
            _mm512_storeu_ps,
            _mm512_set1_ps,
            _mm512_fmadd_ps
        );
        kernel!(
            medium,
            "avx2,fma",
            4,
            8,
            _mm256_loadu_ps,
            _mm256_storeu_ps,
            _mm256_set1_ps,
            _mm256_fmadd_ps
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_products_match_unpacked_on_partial_tiles() {
        let w: Vec<_> = (0..64 * 23).map(|i| (i % 29) as f32 / 29.).collect();
        let b: Vec<_> = (0..64).map(|i| i as f32 / 80.).collect();
        let dense = Dense::new(23, &w, b.clone());
        for n in 0..18 {
            let x: Vec<_> = (0..n * 23).map(|i| (i % 13) as f32 / 14. - 0.5).collect();
            let expected: Vec<f32> = (0..n * 64)
                .map(|i| {
                    b[i % 64]
                        + (0..23)
                            .map(|j| w[i % 64 * 23 + j] * x[i / 64 * 23 + j])
                            .sum::<f32>()
                })
                .collect();
            let mut actual = dense.run(&x);
            let check =
                |y: &[f32]| assert!(y.iter().zip(&expected).all(|(a, e)| (a - e).abs() < 1e-5));
            check(&actual);
            dense.portable(&x, &mut actual);
            check(&actual);
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                // SAFETY: the CPU supports this path and the buffers match.
                unsafe { dense.medium(&x, &mut actual) };
                check(&actual);
            }
        }
    }
}
