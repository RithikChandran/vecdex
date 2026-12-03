//! Datasets for tests and benchmarks: a synthetic generator and a reader for
//! the `.fvecs` / `.ivecs` format used by the standard ANN benchmarks
//! (SIFT1M, GIST1M from corpus-texmex.irisa.fr).

use std::fs;
use std::path::Path;

use crate::rng::Rng;

/// Row major matrix of f32.
pub struct Dataset {
    pub dim: usize,
    pub data: Vec<f32>,
}

impl Dataset {
    pub fn len(&self) -> usize {
        self.data.len() / self.dim
    }
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.dim..(i + 1) * self.dim]
    }
    pub fn rows(&self) -> impl Iterator<Item = &[f32]> {
        self.data.chunks_exact(self.dim)
    }
}

/// Gaussian clusters, which is much closer to real embedding data than
/// uniform noise (and uniform noise in high dimension is a famously
/// unrealistic worst case where every point is about equally far away).
pub fn clustered(n: usize, dim: usize, clusters: usize, spread: f32, seed: u64) -> Dataset {
    let mut rng = Rng::new(seed);
    let centers: Vec<f32> = (0..clusters * dim).map(|_| rng.normal()).collect();
    let mut data = Vec::with_capacity(n * dim);
    for _ in 0..n {
        let c = rng.below(clusters);
        for j in 0..dim {
            data.push(centers[c * dim + j] + spread * rng.normal());
        }
    }
    Dataset { dim, data }
}

/// Base vectors plus held-out queries drawn from the same clusters (like a
/// real workload, where queries look like the data).
pub fn clustered_split(
    n: usize,
    nq: usize,
    dim: usize,
    clusters: usize,
    spread: f32,
    seed: u64,
) -> (Dataset, Dataset) {
    let all = clustered(n + nq, dim, clusters, spread, seed);
    let (base, queries) = all.data.split_at(n * dim);
    (
        Dataset {
            dim,
            data: base.to_vec(),
        },
        Dataset {
            dim,
            data: queries.to_vec(),
        },
    )
}

/// Read an `.fvecs` file: each row is a little endian i32 dimension
/// followed by that many f32 values.
pub fn read_fvecs(path: impl AsRef<Path>, limit: Option<usize>) -> std::io::Result<Dataset> {
    let bytes = fs::read(path)?;
    let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
    if bytes.len() < 4 {
        return Err(bad("empty fvecs file"));
    }
    let dim = i32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
    let row = 4 + 4 * dim;
    if dim == 0 || bytes.len() % row != 0 {
        return Err(bad("fvecs size is not a multiple of the row size"));
    }
    let n = (bytes.len() / row).min(limit.unwrap_or(usize::MAX));
    let mut data = Vec::with_capacity(n * dim);
    for i in 0..n {
        let r = &bytes[i * row..(i + 1) * row];
        if i32::from_le_bytes(r[0..4].try_into().unwrap()) as usize != dim {
            return Err(bad("rows have different dimensions"));
        }
        for c in r[4..].as_chunks::<4>().0 {
            data.push(f32::from_le_bytes(*c));
        }
    }
    Ok(Dataset { dim, data })
}

/// Write a dataset as `.fvecs` (so other libraries can run on the same data).
pub fn write_fvecs(path: impl AsRef<Path>, ds: &Dataset) -> std::io::Result<()> {
    let mut out = Vec::with_capacity(ds.len() * (4 + 4 * ds.dim));
    for row in ds.rows() {
        out.extend_from_slice(&(ds.dim as i32).to_le_bytes());
        for x in row {
            out.extend_from_slice(&x.to_le_bytes());
        }
    }
    fs::write(path, out)
}

/// Read an `.ivecs` ground truth file into one Vec<u32> per query.
pub fn read_ivecs(path: impl AsRef<Path>) -> std::io::Result<Vec<Vec<u32>>> {
    let bytes = fs::read(path)?;
    let mut out = Vec::new();
    let mut pos = 0;
    while pos + 4 <= bytes.len() {
        let k = i32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        let end = pos + 4 * k;
        if end > bytes.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "truncated ivecs",
            ));
        }
        out.push(
            bytes[pos..end]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect(),
        );
        pos = end;
    }
    Ok(out)
}

/// recall@k: fraction of the true k nearest that the result contains.
pub fn recall(found: &[u32], truth: &[u32], k: usize) -> f64 {
    let truth = &truth[..k.min(truth.len())];
    let hits = found.iter().take(k).filter(|id| truth.contains(id)).count();
    hits as f64 / truth.len().max(1) as f64
}
