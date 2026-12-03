//! Hierarchical Navigable Small World graph (Malkov & Yashunin, 2016).
//!
//! The index is a stack of proximity graphs. Layer 0 holds every vector; each
//! higher layer holds an exponentially thinning random subset. A query starts
//! at the top, greedily walks toward the target on each sparse layer, then
//! does a wider beam search (`ef` candidates) on the dense bottom layer. That
//! gives roughly logarithmic search cost with high recall.
//!
//! Memory layout choices:
//! * All vectors live in one contiguous `Vec<f32>` (row major), so a vector
//!   is a slice into it and there is no per-vector allocation.
//! * Layer 0 adjacency (where almost all search time is spent) is one flat
//!   `Vec<u32>` with a fixed stride per node: `[count, n1, n2, ...]`. Reading
//!   a node's neighbors is one bounds check and one cache line or two.
//! * Upper layers, which only ~1/M of nodes have, use a small per-node vec.
//! * The "visited" set for a search is an epoch-stamped array kept in a
//!   thread local, so it is never cleared or reallocated between queries.

use std::cell::RefCell;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::fmt;

use crate::distance::{self, DistFn, Kernel, Metric};
use crate::rng::Rng;

#[derive(Clone, Debug)]
pub struct Params {
    /// Max neighbors per node on upper layers (layer 0 allows 2*M).
    pub m: usize,
    /// Beam width while building. Higher = better graph, slower build.
    pub ef_construction: usize,
    /// Seed for level assignment, so builds are reproducible.
    pub seed: u64,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            m: 16,
            ef_construction: 200,
            seed: 42,
        }
    }
}

#[derive(Debug)]
pub enum Error {
    DimensionMismatch { expected: usize, got: usize },
    Io(std::io::Error),
    Corrupt(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::DimensionMismatch { expected, got } => {
                write!(f, "vector has {got} dimensions, index expects {expected}")
            }
            Error::Io(e) => write!(f, "io: {e}"),
            Error::Corrupt(why) => write!(f, "corrupt index file: {why}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

/// A search result: vector id and its distance to the query.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Neighbor {
    pub id: u32,
    pub distance: f32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Cand {
    d: f32,
    id: u32,
}

impl PartialEq for Cand {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Cand {}
impl PartialOrd for Cand {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Cand {
    fn cmp(&self, o: &Self) -> Ordering {
        self.d.total_cmp(&o.d).then(self.id.cmp(&o.id))
    }
}

const NONE: u32 = u32::MAX;
const MAX_LEVEL: usize = 16;

thread_local! {
    // (stamp per node, current epoch). A node is visited iff stamp == epoch.
    static VISITED: RefCell<(Vec<u32>, u32)> = const { RefCell::new((Vec::new(), 0)) };
}

pub struct Index {
    pub(crate) dim: usize,
    pub(crate) metric: Metric,
    kernel: Kernel,
    dist: DistFn,
    pub(crate) m: usize,
    pub(crate) m0: usize,
    pub(crate) ef_construction: usize,
    ml: f64,
    pub(crate) vectors: Vec<f32>,
    pub(crate) levels: Vec<u8>,
    pub(crate) layer0: Vec<u32>,
    pub(crate) upper: Vec<Vec<u32>>,
    pub(crate) entry: u32,
    pub(crate) max_level: usize,
    rng: Rng,
    pub(crate) seed: u64,
}

impl Index {
    pub fn new(dim: usize, metric: Metric, params: Params) -> Index {
        Self::with_kernel(dim, metric, params, distance::best_kernel())
    }

    /// Like `new`, but force a specific distance kernel (for benchmarks).
    pub fn with_kernel(dim: usize, metric: Metric, params: Params, kernel: Kernel) -> Index {
        assert!(dim > 0, "dim must be > 0");
        assert!(params.m >= 2, "M must be >= 2");
        Index {
            dim,
            metric,
            kernel,
            dist: distance::distance_fn(metric, kernel),
            m: params.m,
            m0: params.m * 2,
            ef_construction: params.ef_construction.max(params.m),
            ml: 1.0 / (params.m as f64).ln(),
            vectors: Vec::new(),
            levels: Vec::new(),
            layer0: Vec::new(),
            upper: Vec::new(),
            entry: NONE,
            max_level: 0,
            rng: Rng::new(params.seed),
            seed: params.seed,
        }
    }

    pub fn len(&self) -> usize {
        self.levels.len()
    }
    pub fn is_empty(&self) -> bool {
        self.levels.is_empty()
    }
    pub fn dim(&self) -> usize {
        self.dim
    }
    pub fn metric(&self) -> Metric {
        self.metric
    }
    pub fn kernel(&self) -> Kernel {
        self.kernel
    }
    pub fn max_level(&self) -> usize {
        self.max_level
    }

    /// The stored (possibly normalized) vector for `id`.
    #[inline]
    pub fn vector(&self, id: u32) -> &[f32] {
        let i = id as usize * self.dim;
        &self.vectors[i..i + self.dim]
    }

    /// Approximate memory used by vectors + graph, in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.vectors.len() * 4
            + self.layer0.len() * 4
            + self.upper.iter().map(|u| u.len() * 4).sum::<usize>()
            + self.levels.len()
    }

    // ------------------------------------------------------------- graph

    #[inline]
    fn neighbors(&self, id: u32, level: usize) -> &[u32] {
        if level == 0 {
            let base = id as usize * (self.m0 + 1);
            let c = self.layer0[base] as usize;
            &self.layer0[base + 1..base + 1 + c]
        } else {
            let blk = &self.upper[id as usize];
            let base = (level - 1) * (self.m + 1);
            let c = blk[base] as usize;
            &blk[base + 1..base + 1 + c]
        }
    }

    fn set_neighbors(&mut self, id: u32, level: usize, list: &[u32]) {
        let (buf, base) = if level == 0 {
            debug_assert!(list.len() <= self.m0);
            (&mut self.layer0, id as usize * (self.m0 + 1))
        } else {
            debug_assert!(list.len() <= self.m);
            (&mut self.upper[id as usize], (level - 1) * (self.m + 1))
        };
        buf[base] = list.len() as u32;
        buf[base + 1..base + 1 + list.len()].copy_from_slice(list);
    }

    fn random_level(&mut self) -> usize {
        let u = self.rng.uniform().max(f64::MIN_POSITIVE);
        ((-u.ln() * self.ml) as usize).min(MAX_LEVEL)
    }

    #[inline]
    fn d(&self, q: &[f32], id: u32) -> f32 {
        (self.dist)(q, self.vector(id))
    }

    #[inline]
    fn prefetch(&self, id: u32) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            // A hint only: never faults, even on a bad address.
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let p = self.vectors.as_ptr().add(id as usize * self.dim) as *const i8;
            _mm_prefetch(p, _MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = id;
    }

    /// Beam search on one layer. Returns up to `ef` closest nodes, nearest
    /// first.
    fn search_layer(&self, q: &[f32], entry: &[Cand], ef: usize, level: usize) -> Vec<Cand> {
        VISITED.with(|cell| {
            let mut guard = cell.borrow_mut();
            let (stamps, epoch) = &mut *guard;
            if stamps.len() < self.len() {
                stamps.resize(self.len(), 0);
            }
            *epoch = epoch.wrapping_add(1);
            if *epoch == 0 {
                stamps.iter_mut().for_each(|s| *s = 0);
                *epoch = 1;
            }
            let epoch = *epoch;

            let mut cands: BinaryHeap<Reverse<Cand>> = BinaryHeap::with_capacity(ef * 2);
            let mut best: BinaryHeap<Cand> = BinaryHeap::with_capacity(ef + 1);
            for &c in entry {
                stamps[c.id as usize] = epoch;
                cands.push(Reverse(c));
                best.push(c);
                if best.len() > ef {
                    best.pop();
                }
            }

            while let Some(Reverse(c)) = cands.pop() {
                if best.len() >= ef && c.d > best.peek().unwrap().d {
                    break; // nothing left can improve the result set
                }
                let nbrs = self.neighbors(c.id, level);
                if let Some(&first) = nbrs.first() {
                    self.prefetch(first);
                }
                for (i, &nb) in nbrs.iter().enumerate() {
                    if let Some(&next) = nbrs.get(i + 1) {
                        self.prefetch(next);
                    }
                    let s = &mut stamps[nb as usize];
                    if *s == epoch {
                        continue;
                    }
                    *s = epoch;
                    let d = self.d(q, nb);
                    if best.len() < ef || d < best.peek().unwrap().d {
                        let cand = Cand { d, id: nb };
                        cands.push(Reverse(cand));
                        best.push(cand);
                        if best.len() > ef {
                            best.pop();
                        }
                    }
                }
            }
            best.into_sorted_vec()
        })
    }

    /// Neighbor selection heuristic (Algorithm 4 in the paper). Instead of
    /// just taking the M closest, a candidate is kept only if it is closer to
    /// the base node than to every neighbor already kept. That spreads edges
    /// in different directions, which is what keeps the graph navigable on
    /// clustered data.
    fn select_neighbors(&self, sorted: &[Cand], m: usize) -> Vec<u32> {
        let mut kept: Vec<Cand> = Vec::with_capacity(m);
        for &c in sorted {
            if kept.len() >= m {
                break;
            }
            let cv = self.vector(c.id);
            if kept
                .iter()
                .all(|k| (self.dist)(cv, self.vector(k.id)) >= c.d)
            {
                kept.push(c);
            }
        }
        kept.into_iter().map(|c| c.id).collect()
    }

    /// Add `new` to `node`'s neighbor list on `level`, shrinking the list
    /// with the heuristic if it is full.
    fn connect(&mut self, node: u32, new: u32, level: usize) {
        let cap = if level == 0 { self.m0 } else { self.m };
        let cur = self.neighbors(node, level);
        if cur.len() < cap {
            let mut v = cur.to_vec();
            v.push(new);
            self.set_neighbors(node, level, &v);
            return;
        }
        let base = self.vector(node);
        let mut cands: Vec<Cand> = cur
            .iter()
            .chain(std::iter::once(&new))
            .map(|&id| Cand {
                d: (self.dist)(base, self.vector(id)),
                id,
            })
            .collect();
        cands.sort_unstable();
        let pruned = self.select_neighbors(&cands, cap);
        self.set_neighbors(node, level, &pruned);
    }

    // --------------------------------------------------------- public API

    /// Insert a vector and return its id (ids are assigned 0, 1, 2, ...).
    pub fn add(&mut self, v: &[f32]) -> Result<u32, Error> {
        if v.len() != self.dim {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                got: v.len(),
            });
        }
        if self.len() >= NONE as usize {
            panic!("index full");
        }
        let id = self.len() as u32;
        let mut q = v.to_vec();
        if self.metric == Metric::Cosine {
            distance::normalize(&mut q);
        }

        let level = self.random_level();
        self.vectors.extend_from_slice(&q);
        self.levels.push(level as u8);
        self.layer0.resize(self.layer0.len() + self.m0 + 1, 0);
        self.upper.push(vec![0; level * (self.m + 1)]);

        if self.entry == NONE {
            self.entry = id;
            self.max_level = level;
            return Ok(id);
        }

        let mut ep = Cand {
            d: self.d(&q, self.entry),
            id: self.entry,
        };
        for lc in (level + 1..=self.max_level).rev() {
            ep = self.search_layer(&q, &[ep], 1, lc)[0];
        }
        let mut eps = vec![ep];
        for lc in (0..=level.min(self.max_level)).rev() {
            let w = self.search_layer(&q, &eps, self.ef_construction, lc);
            let chosen = self.select_neighbors(&w, self.m);
            self.set_neighbors(id, lc, &chosen);
            for &nb in &chosen {
                self.connect(nb, id, lc);
            }
            eps = w;
        }
        if level > self.max_level {
            self.max_level = level;
            self.entry = id;
        }
        Ok(id)
    }

    pub fn add_all<'a>(
        &mut self,
        vectors: impl IntoIterator<Item = &'a [f32]>,
    ) -> Result<(), Error> {
        for v in vectors {
            self.add(v)?;
        }
        Ok(())
    }

    /// Approximate k nearest neighbors. `ef` is the search beam width:
    /// higher gives better recall at lower speed (it is raised to k if
    /// smaller).
    pub fn search(&self, query: &[f32], k: usize, ef: usize) -> Result<Vec<Neighbor>, Error> {
        if query.len() != self.dim {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                got: query.len(),
            });
        }
        if self.is_empty() || k == 0 {
            return Ok(Vec::new());
        }
        let mut qbuf;
        let q = if self.metric == Metric::Cosine {
            qbuf = query.to_vec();
            distance::normalize(&mut qbuf);
            &qbuf[..]
        } else {
            query
        };

        let mut ep = Cand {
            d: self.d(q, self.entry),
            id: self.entry,
        };
        for lc in (1..=self.max_level).rev() {
            ep = self.search_layer(q, &[ep], 1, lc)[0];
        }
        let mut w = self.search_layer(q, &[ep], ef.max(k), 0);
        w.truncate(k);
        Ok(w.into_iter()
            .map(|c| Neighbor {
                id: c.id,
                distance: c.d,
            })
            .collect())
    }

    /// Search many queries (row major, `dim` floats each) on `threads`
    /// threads. The index is immutable during search, so no locking.
    pub fn search_batch(
        &self,
        queries: &[f32],
        k: usize,
        ef: usize,
        threads: usize,
    ) -> Result<Vec<Vec<Neighbor>>, Error> {
        if !queries.len().is_multiple_of(self.dim) {
            return Err(Error::DimensionMismatch {
                expected: self.dim,
                got: queries.len() % self.dim,
            });
        }
        let n = queries.len() / self.dim;
        let threads = threads.max(1).min(n.max(1));
        let per = n.div_ceil(threads);
        let mut out: Vec<Vec<Neighbor>> = vec![Vec::new(); n];
        std::thread::scope(|s| {
            for (t, chunk) in out.chunks_mut(per).enumerate() {
                s.spawn(move || {
                    for (j, slot) in chunk.iter_mut().enumerate() {
                        let qi = t * per + j;
                        let q = &queries[qi * self.dim..(qi + 1) * self.dim];
                        *slot = self.search(q, k, ef).expect("dim checked");
                    }
                });
            }
        });
        Ok(out)
    }

    /// Exact k nearest neighbors by scanning everything (for ground truth).
    pub fn brute_force(&self, query: &[f32], k: usize) -> Vec<Neighbor> {
        let mut qbuf;
        let q = if self.metric == Metric::Cosine {
            qbuf = query.to_vec();
            distance::normalize(&mut qbuf);
            &qbuf[..]
        } else {
            query
        };
        let mut heap: BinaryHeap<Cand> = BinaryHeap::with_capacity(k + 1);
        for id in 0..self.len() as u32 {
            let d = self.d(q, id);
            if heap.len() < k || d < heap.peek().unwrap().d {
                heap.push(Cand { d, id });
                if heap.len() > k {
                    heap.pop();
                }
            }
        }
        heap.into_sorted_vec()
            .into_iter()
            .map(|c| Neighbor {
                id: c.id,
                distance: c.d,
            })
            .collect()
    }

    /// Sanity checks on graph structure (used by tests).
    pub fn check_invariants(&self) -> Result<(), String> {
        for id in 0..self.len() as u32 {
            let lvl = self.levels[id as usize] as usize;
            for l in 0..=lvl {
                let cap = if l == 0 { self.m0 } else { self.m };
                let ns = self.neighbors(id, l);
                if ns.len() > cap {
                    return Err(format!(
                        "node {id} level {l}: {} neighbors > cap {cap}",
                        ns.len()
                    ));
                }
                for &n in ns {
                    if n == id {
                        return Err(format!("node {id} links to itself"));
                    }
                    if n as usize >= self.len() || (self.levels[n as usize] as usize) < l {
                        return Err(format!("node {id} level {l}: bad neighbor {n}"));
                    }
                }
            }
        }
        Ok(())
    }

    // Used by persistence.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts(
        dim: usize,
        metric: Metric,
        params: Params,
        vectors: Vec<f32>,
        levels: Vec<u8>,
        layer0: Vec<u32>,
        upper: Vec<Vec<u32>>,
        entry: u32,
        max_level: usize,
    ) -> Index {
        let mut idx = Index::new(dim, metric, params);
        let n = levels.len() as u64;
        idx.vectors = vectors;
        idx.levels = levels;
        idx.layer0 = layer0;
        idx.upper = upper;
        idx.entry = entry;
        idx.max_level = max_level;
        // Advance the RNG so inserts after a reload don't repeat levels.
        for _ in 0..n {
            idx.rng.next_u64();
        }
        idx
    }
}
