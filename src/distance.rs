//! Distance kernels.
//!
//! Distance computation is ~90% of HNSW's runtime, so this is where SIMD pays
//! off. On x86_64 with AVX2 + FMA we use hand written kernels that process 32
//! floats per loop iteration with four independent accumulators (so the FMA
//! units are never waiting on the previous add). Everything else falls back
//! to a scalar version written so LLVM can auto-vectorize it.
//!
//! The kernel is picked once, at index creation, by runtime CPU detection, so
//! one binary runs fast on new CPUs and correctly on old ones.

/// Which notion of "close" the index uses. All are turned into a distance
/// where smaller means closer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    /// Squared Euclidean distance.
    L2,
    /// 1 - cosine similarity. Vectors are normalized on insert and query,
    /// so this becomes 1 - dot product.
    Cosine,
    /// Negative dot product (maximum inner product search).
    InnerProduct,
}

impl Metric {
    pub(crate) fn to_u8(self) -> u8 {
        match self {
            Metric::L2 => 0,
            Metric::Cosine => 1,
            Metric::InnerProduct => 2,
        }
    }
    pub(crate) fn from_u8(v: u8) -> Option<Metric> {
        match v {
            0 => Some(Metric::L2),
            1 => Some(Metric::Cosine),
            2 => Some(Metric::InnerProduct),
            _ => None,
        }
    }
}

pub type DistFn = fn(&[f32], &[f32]) -> f32;

/// Which implementation got selected (for logging and benchmarks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    Scalar,
    Avx2Fma,
}

pub fn best_kernel() -> Kernel {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return Kernel::Avx2Fma;
        }
    }
    Kernel::Scalar
}

pub fn distance_fn(metric: Metric, kernel: Kernel) -> DistFn {
    match (metric, kernel) {
        (Metric::L2, Kernel::Scalar) => l2_scalar,
        (Metric::Cosine, Kernel::Scalar) => cosine_scalar,
        (Metric::InnerProduct, Kernel::Scalar) => ip_scalar,
        #[cfg(target_arch = "x86_64")]
        (Metric::L2, Kernel::Avx2Fma) => l2_avx2,
        #[cfg(target_arch = "x86_64")]
        (Metric::Cosine, Kernel::Avx2Fma) => cosine_avx2,
        #[cfg(target_arch = "x86_64")]
        (Metric::InnerProduct, Kernel::Avx2Fma) => ip_avx2,
        #[allow(unreachable_patterns)]
        _ => distance_fn(metric, Kernel::Scalar),
    }
}

// ------------------------------------------------------------------ scalar

/// Eight independent partial sums let LLVM vectorize without needing
/// `-ffast-math` style reassociation.
#[inline]
pub fn l2_scalar(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0f32; 8];
    let chunks = a.len() / 8;
    for i in 0..chunks {
        for j in 0..8 {
            let d = a[i * 8 + j] - b[i * 8 + j];
            acc[j] += d * d;
        }
    }
    let mut s: f32 = acc.iter().sum();
    for i in chunks * 8..a.len() {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

#[inline]
pub fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0f32; 8];
    let chunks = a.len() / 8;
    for i in 0..chunks {
        for j in 0..8 {
            acc[j] += a[i * 8 + j] * b[i * 8 + j];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for i in chunks * 8..a.len() {
        s += a[i] * b[i];
    }
    s
}

fn ip_scalar(a: &[f32], b: &[f32]) -> f32 {
    -dot_scalar(a, b)
}

fn cosine_scalar(a: &[f32], b: &[f32]) -> f32 {
    1.0 - dot_scalar(a, b)
}

// --------------------------------------------------------------- AVX2 + FMA

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
        _mm_cvtss_f32(s)
    }

    /// # Safety
    /// Caller must ensure the CPU supports AVX2 and FMA, and a.len() == b.len().
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn l2(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 32 <= n {
            let d0 = _mm256_sub_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)));
            let d1 = _mm256_sub_ps(
                _mm256_loadu_ps(pa.add(i + 8)),
                _mm256_loadu_ps(pb.add(i + 8)),
            );
            let d2 = _mm256_sub_ps(
                _mm256_loadu_ps(pa.add(i + 16)),
                _mm256_loadu_ps(pb.add(i + 16)),
            );
            let d3 = _mm256_sub_ps(
                _mm256_loadu_ps(pa.add(i + 24)),
                _mm256_loadu_ps(pb.add(i + 24)),
            );
            acc0 = _mm256_fmadd_ps(d0, d0, acc0);
            acc1 = _mm256_fmadd_ps(d1, d1, acc1);
            acc2 = _mm256_fmadd_ps(d2, d2, acc2);
            acc3 = _mm256_fmadd_ps(d3, d3, acc3);
            i += 32;
        }
        while i + 8 <= n {
            let d = _mm256_sub_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)));
            acc0 = _mm256_fmadd_ps(d, d, acc0);
            i += 8;
        }
        let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        let mut s = hsum(acc);
        while i < n {
            let d = *pa.add(i) - *pb.add(i);
            s += d * d;
            i += 1;
        }
        s
    }

    /// # Safety
    /// Caller must ensure the CPU supports AVX2 and FMA, and a.len() == b.len().
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 32 <= n {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i + 8)),
                _mm256_loadu_ps(pb.add(i + 8)),
                acc1,
            );
            acc2 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i + 16)),
                _mm256_loadu_ps(pb.add(i + 16)),
                acc2,
            );
            acc3 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i + 24)),
                _mm256_loadu_ps(pb.add(i + 24)),
                acc3,
            );
            i += 32;
        }
        while i + 8 <= n {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
            i += 8;
        }
        let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        let mut s = hsum(acc);
        while i < n {
            s += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        s
    }
}

// These wrappers are only ever handed out by `distance_fn` after runtime
// detection confirmed AVX2 + FMA, which is what makes the unsafe calls sound.
#[cfg(target_arch = "x86_64")]
fn l2_avx2(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    unsafe { avx2::l2(a, b) }
}
#[cfg(target_arch = "x86_64")]
fn ip_avx2(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    -unsafe { avx2::dot(a, b) }
}
#[cfg(target_arch = "x86_64")]
fn cosine_avx2(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    1.0 - unsafe { avx2::dot(a, b) }
}

/// Normalize in place to unit length (no-op for the zero vector).
pub fn normalize(v: &mut [f32]) {
    let n = dot_scalar(v, v).sqrt();
    if n > 0.0 {
        for x in v {
            *x /= n;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-3 * (1.0 + a.abs().max(b.abs()))
    }

    #[test]
    fn simd_matches_scalar_for_every_length() {
        let k = best_kernel();
        let mut rng = Rng::new(1);
        // Lengths around every unroll boundary: 0..=8, 31..=33, odd sizes.
        for len in (0..=70).chain([95, 96, 97, 127, 128, 129, 768, 1536]) {
            let a: Vec<f32> = (0..len).map(|_| rng.normal()).collect();
            let b: Vec<f32> = (0..len).map(|_| rng.normal()).collect();
            for m in [Metric::L2, Metric::InnerProduct, Metric::Cosine] {
                let fast = distance_fn(m, k)(&a, &b);
                let slow = distance_fn(m, Kernel::Scalar)(&a, &b);
                assert!(close(fast, slow), "{m:?} len={len}: {fast} vs {slow}");
            }
        }
    }

    #[test]
    fn l2_basics() {
        assert_eq!(l2_scalar(&[0.0, 0.0], &[3.0, 4.0]), 25.0);
        assert_eq!(l2_scalar(&[], &[]), 0.0);
    }
}
