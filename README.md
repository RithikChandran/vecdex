# vecdex

A fast **approximate nearest neighbor search engine** in Rust: the core data structure inside vector databases like Pinecone, Weaviate and Milvus, and behind every RAG pipeline and embedding search. It implements **HNSW** (Hierarchical Navigable Small World graphs) from the paper, with **hand-written AVX2/FMA SIMD kernels** and **zero dependencies**.

- **98.7% recall@10 at ~12,000 queries/sec on one core** over 100k 128-dim vectors, **about 30x faster than exact search**
- **Matches hnswlib** (the reference C++ implementation) on recall to within 0.002 at every `ef`, on the exact same data
- **1M vectors: 97% recall at 63x the speed of exact search**
- **AVX2 + FMA distance kernels** (4.5x faster than scalar), selected at runtime by CPU feature detection with a portable fallback, and tested against the scalar version at every length around the unroll boundaries
- **Cache-conscious layout**: one contiguous vector arena, a fixed-stride flat adjacency array for layer 0, software prefetch of the next neighbor, and an epoch-stamped visited set that is never cleared between queries
- **L2, cosine and inner product** metrics
- **Lock-free parallel batch search** (the index is immutable during reads, so threads share it with no locks)
- **Checksummed binary format** with atomic save, validated on load so a corrupt file is an error and never undefined behavior
- **Reproducible**: builds are deterministic from a seed, byte for byte

```rust
use vecdex::{Index, Metric, Params};

let mut index = Index::new(768, Metric::Cosine, Params::default());
for emb in embeddings {
    index.add(&emb)?;
}
let hits = index.search(&query_embedding, 10, 64)?; // k = 10, ef = 64
index.save("docs.vdx")?;
```

## Benchmarks

`cargo run --release --bin vecdex-bench`, on a **2 vCPU cloud VM** (Intel Xeon @ 2.1 GHz), M=16, ef_construction=200, 100 Gaussian clusters, 128 dimensions, 1,000 held-out queries, recall measured against exact brute-force ground truth.

**100,000 vectors** (build 15.3 s, 65 MB):

| ef | recall@10 | QPS (1 thread) | p50 latency |
|---:|---:|---:|---:|
| 16 | 0.791 | 31,954 | 27 µs |
| 32 | 0.928 | 16,868 | 51 µs |
| 64 | **0.987** | **12,021** | 76 µs |
| 128 | 0.999 | 7,678 | 125 µs |
| 256 | 1.000 | 4,928 | 200 µs |

Exact brute force on the same data runs at ~370 QPS per thread.

**vs. hnswlib** (the C++ library most vector databases started from), same 100k vectors, same queries, same exact ground truth, M=16, ef_construction=200, one thread:

| ef | vecdex recall | hnswlib recall | vecdex QPS | hnswlib QPS |
|---:|---:|---:|---:|---:|
| 32 | 0.928 | 0.934 | 19,555 | 15,006 |
| 64 | 0.987 | 0.989 | 12,471 | 8,932 |
| 128 | 0.999 | 0.999 | 7,509 | 5,929 |
| 256 | 1.000 | 1.000 | 4,158 | 4,087 |

Build: vecdex 16.1 s, hnswlib 19.4 s. Recall matches to within 0.002 at every setting, which says the graph construction is right. hnswlib was called through its Python binding one query at a time, which adds a few microseconds per call, so its QPS at low `ef` is a bit understated. At ef=256, where that overhead is small, the two are about even. Reproduce with [`scripts/compare_hnswlib.py`](scripts/compare_hnswlib.py).

**1,000,000 vectors** (build 507 s single threaded, 650 MB):

| ef | recall@10 | QPS (1 thread) | p50 latency |
|---:|---:|---:|---:|
| 64 | 0.790 | 4,134 | 217 µs |
| 128 | 0.911 | 2,470 | 389 µs |
| 256 | **0.970** | **1,410** | 678 µs |

Exact search over 1M vectors runs at ~22 QPS per thread, so ef=256 gives 97% recall at **63x** the speed. This synthetic set is deliberately hard: inside each cluster the points are isotropic Gaussian noise, so the intrinsic dimension is the full 128. Real embeddings (and SIFT) have much lower intrinsic dimension, and HNSW gets higher recall on them at the same `ef`.

The `ef` knob trades speed for accuracy at query time, with no rebuild needed.

**Real datasets.** The benchmark reads the standard `.fvecs` format, so it runs on SIFT1M or GIST1M from [corpus-texmex](http://corpus-texmex.irisa.fr/):

```bash
cargo run --release --bin vecdex-bench -- --base sift_base.fvecs --query sift_query.fvecs --n 1000000
```

## How HNSW works

```mermaid
flowchart TB
    subgraph L2[layer 2: few nodes, long jumps]
        a2((A)) --- d2((D))
    end
    subgraph L1[layer 1]
        a1((A)) --- b1((B)) --- d1((D)) --- e1((E))
    end
    subgraph L0[layer 0: every vector, short local edges]
        a0((A)) --- b0((B)) --- c0((C)) --- d0((D)) --- e0((E)) --- f0((F))
    end
    q[query] -.greedy.-> a2
    d2 -.descend.-> d1
    e1 -.descend.-> e0
```

Every vector lives on layer 0. Each vector also gets a random top level from an exponential distribution, so each layer up has about 1/M as many nodes. A search starts at the top, greedily walks toward the query on each sparse layer (long jumps), drops down, and finally does a beam search of width `ef` on the dense bottom layer. Cost grows roughly with log(n), not n.

Two details matter for quality:

- **Neighbor selection heuristic** (Algorithm 4 in the paper). A new node does not just link to its M closest nodes. A candidate is kept only if it is closer to the new node than to every neighbor already chosen. This spreads edges in different directions, which keeps clustered data connected and navigable. Plain "closest M" leaves clusters as islands.
- **Pruning on overflow.** When an existing node gets more than its cap of links (M on upper layers, 2M on layer 0), its list is re-pruned with the same heuristic, so the graph stays bounded and good.

## Engineering notes

**SIMD.** Distance evaluations are ~90% of search time. The AVX2 kernel handles 32 floats per iteration with **four independent FMA accumulators**. One accumulator would make every FMA wait on the previous one, which is 4 cycles of latency per step. Four of them keep both FMA ports busy. The kernel is chosen once, when the index is created, through `is_x86_feature_detected!`, so one binary is fast on modern CPUs and still correct on old ones. The `unsafe` is contained: the `#[target_feature]` functions are only reachable through a function pointer handed out after detection succeeds.

**Memory layout.** Layer 0 adjacency is one `Vec<u32>` with stride `2M+1` per node (`[count, n1, n2, ...]`), so reading neighbors is one slice and usually one or two cache lines, with no pointer chasing. Vectors are one contiguous `Vec<f32>`. While scoring neighbor `i`, the loop prefetches neighbor `i+1`'s vector, hiding most of the cache miss latency.

**Visited set.** Each search needs a "seen" set over all nodes. Allocating or clearing an array of 1M entries per query would cost more than the search itself. Instead each thread keeps one `u32` array plus an epoch counter, and "visited" means `stamp[i] == epoch`. Starting a new query is just `epoch += 1`.

**Persistence.** The file is a flat little-endian dump with a header and an FNV-1a checksum. `save` writes a temp file, `fsync`s it, and renames it over the old one. `load` bounds-checks every length against the header, verifies the checksum, then checks every graph link points at a real node on a valid layer. A test flips single bits at different offsets and requires each one to be rejected.

## Testing

```bash
cargo test --release
```

- SIMD kernels match scalar for all three metrics at lengths 0 to 70, 95 to 97, 127 to 129, 768 and 1536 (every unroll and tail boundary)
- recall@10 above 0.97 for L2 and above 0.95 for cosine and inner product, against brute-force ground truth
- recall goes up as `ef` goes up, and reaches >0.99
- every vector finds itself as its own nearest neighbor
- deterministic builds: two builds with the same seed are byte-identical
- save/load round trip gives identical search results, and a loaded index can keep growing
- corrupt and truncated files are rejected
- parallel batch search matches single-query search
- graph invariants: no self-links, degree caps respected, links only to nodes that exist on that layer

CI runs fmt, clippy with `-D warnings`, debug tests (overflow checks on) and release tests on **Linux x86_64** (AVX2 path) and **macOS ARM** (portable path).

## What I'd build next

- Parallel index construction with per-node locks (hnswlib style); the 1M build is single threaded today
- Scalar int8 and product quantization for 4x to 32x less memory
- Filtered search (metadata predicates during graph traversal)
- Deletes with tombstones and background graph repair
- Memory-mapped loading for instant startup on huge indexes
- NEON kernels for ARM

## License

MIT
