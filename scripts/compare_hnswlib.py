"""Run hnswlib (the reference C++ HNSW) on the exact same data as vecdex.

    cargo run --release --bin vecdex-bench -- --n 100000 --dump cmp
    python3 scripts/compare_hnswlib.py cmp
    cargo run --release --bin vecdex-bench -- --base cmp/base.fvecs --query cmp/query.fvecs

Both use M=16, ef_construction=200, one thread, k=10, and the same exact
ground truth, so the recall / QPS columns are directly comparable.
"""

import sys
import time

import hnswlib
import numpy as np


def read_fvecs(path):
    raw = np.fromfile(path, dtype=np.int32)
    dim = raw[0]
    return raw.reshape(-1, dim + 1)[:, 1:].copy().view(np.float32)


def main(d):
    base = read_fvecs(f"{d}/base.fvecs")
    qs = read_fvecs(f"{d}/query.fvecs")
    k = 10

    # exact ground truth with the same squared-L2 metric
    bn = (base**2).sum(1)
    truth = []
    for i in range(0, len(qs), 100):
        q = qs[i : i + 100]
        dist = (q**2).sum(1)[:, None] - 2 * q @ base.T + bn[None, :]
        truth.append(np.argsort(dist, axis=1)[:, :k])
    truth = np.vstack(truth)

    idx = hnswlib.Index(space="l2", dim=base.shape[1])
    idx.init_index(max_elements=len(base), M=16, ef_construction=200, random_seed=1)
    idx.set_num_threads(1)
    t = time.time()
    idx.add_items(base, np.arange(len(base)))
    print(f"hnswlib build {time.time() - t:.1f} s (1 thread)")

    print(f"{'ef':>5}  {'recall@k':>9}  {'QPS 1 thread':>12}")
    for ef in [10, 16, 32, 64, 128, 256]:
        idx.set_ef(ef)
        t = time.time()
        labels = np.vstack([idx.knn_query(q, k=k)[0] for q in qs])  # one query at a time, like vecdex
        qps = len(qs) / (time.time() - t)
        rec = np.mean([len(set(labels[i]) & set(truth[i])) / k for i in range(len(qs))])
        print(f"{ef:>5}  {rec:>9.4f}  {qps:>12.0f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "cmp")
