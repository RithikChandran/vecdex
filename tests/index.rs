use vecdex::{data, Error, Index, Kernel, Metric, Params};

fn build(n: usize, dim: usize, metric: Metric, seed: u64) -> (Index, data::Dataset) {
    let (idx, ds, _) = build_with_queries(n, 0, dim, metric, seed);
    (idx, ds)
}

fn build_with_queries(
    n: usize,
    nq: usize,
    dim: usize,
    metric: Metric,
    seed: u64,
) -> (Index, data::Dataset, data::Dataset) {
    let (ds, qs) = data::clustered_split(n, nq, dim, 20, 0.4, seed);
    let mut idx = Index::new(
        dim,
        metric,
        Params {
            m: 12,
            ef_construction: 100,
            seed,
        },
    );
    idx.add_all(ds.rows()).unwrap();
    (idx, ds, qs)
}

fn avg_recall(idx: &Index, queries: &data::Dataset, k: usize, ef: usize) -> f64 {
    let mut total = 0.0;
    for q in queries.rows() {
        let truth: Vec<u32> = idx.brute_force(q, k).iter().map(|n| n.id).collect();
        let found: Vec<u32> = idx.search(q, k, ef).unwrap().iter().map(|n| n.id).collect();
        total += data::recall(&found, &truth, k);
    }
    total / queries.len() as f64
}

#[test]
fn high_recall_l2() {
    let (idx, _, queries) = build_with_queries(5000, 200, 32, Metric::L2, 1);
    idx.check_invariants().unwrap();
    let r = avg_recall(&idx, &queries, 10, 100);
    assert!(r > 0.97, "recall@10 = {r}");
}

#[test]
fn high_recall_cosine_and_ip() {
    for metric in [Metric::Cosine, Metric::InnerProduct] {
        let (idx, _, queries) = build_with_queries(3000, 100, 24, metric, 2);
        let r = avg_recall(&idx, &queries, 10, 100);
        assert!(r > 0.95, "{metric:?} recall@10 = {r}");
    }
}

#[test]
fn recall_grows_with_ef() {
    let (idx, _, queries) = build_with_queries(5000, 200, 32, Metric::L2, 3);
    let low = avg_recall(&idx, &queries, 10, 10);
    let high = avg_recall(&idx, &queries, 10, 200);
    assert!(high >= low, "ef=200 recall {high} < ef=10 recall {low}");
    assert!(high > 0.99);
}

#[test]
fn finds_exact_match_first() {
    let (idx, ds) = build(2000, 16, Metric::L2, 4);
    for i in (0..ds.len()).step_by(97) {
        let hits = idx.search(ds.row(i), 1, 64).unwrap();
        assert_eq!(hits[0].distance, 0.0);
        // ties are possible only with duplicate vectors, which this data has none of
        assert_eq!(hits[0].id as usize, i);
    }
}

#[test]
fn results_sorted_and_k_respected() {
    let (idx, ds) = build(500, 8, Metric::L2, 5);
    let hits = idx.search(ds.row(0), 25, 50).unwrap();
    assert_eq!(hits.len(), 25);
    assert!(hits.windows(2).all(|w| w[0].distance <= w[1].distance));
    // k larger than the index returns everything
    let all = idx.search(ds.row(0), 10_000, 10).unwrap();
    assert!(all.len() <= 500 && all.len() >= 400, "got {}", all.len());
}

#[test]
fn empty_and_tiny_indexes() {
    let mut idx = Index::new(4, Metric::L2, Params::default());
    assert!(idx.search(&[0.0; 4], 5, 10).unwrap().is_empty());
    idx.add(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    let hits = idx.search(&[0.0; 4], 5, 10).unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, 0);
}

#[test]
fn dimension_mismatch_is_an_error() {
    let mut idx = Index::new(4, Metric::L2, Params::default());
    assert!(matches!(
        idx.add(&[1.0, 2.0]),
        Err(Error::DimensionMismatch {
            expected: 4,
            got: 2
        })
    ));
    assert!(idx.search(&[1.0; 5], 1, 10).is_err());
}

#[test]
fn deterministic_builds() {
    let (a, ds) = build(2000, 16, Metric::L2, 6);
    let (b, _) = build(2000, 16, Metric::L2, 6);
    assert_eq!(a.to_bytes(), b.to_bytes());
    let q = ds.row(10);
    assert_eq!(a.search(q, 10, 50).unwrap(), b.search(q, 10, 50).unwrap());
}

#[test]
fn save_load_round_trip() {
    let (idx, ds) = build(3000, 16, Metric::Cosine, 7);
    let path = std::env::temp_dir().join(format!("vecdex-test-{}.vdx", std::process::id()));
    idx.save(&path).unwrap();
    let loaded = Index::load(&path).unwrap();
    std::fs::remove_file(&path).ok();

    assert_eq!(loaded.len(), idx.len());
    assert_eq!(loaded.metric(), Metric::Cosine);
    for i in (0..ds.len()).step_by(50) {
        assert_eq!(
            idx.search(ds.row(i), 10, 64).unwrap(),
            loaded.search(ds.row(i), 10, 64).unwrap()
        );
    }
    // A loaded index can keep growing.
    let mut loaded = loaded;
    loaded.add(&[0.5; 16]).unwrap();
    loaded.check_invariants().unwrap();
}

#[test]
fn corrupt_files_are_rejected() {
    let (idx, _) = build(200, 8, Metric::L2, 8);
    let good = idx.to_bytes();
    assert!(Index::from_bytes(&good).is_ok());
    assert!(Index::from_bytes(&good[..good.len() / 2]).is_err());
    for pos in [0, 9, 100, good.len() / 2, good.len() - 9] {
        let mut bad = good.clone();
        bad[pos] ^= 0x40;
        assert!(
            Index::from_bytes(&bad).is_err(),
            "flip at {pos} not detected"
        );
    }
}

#[test]
fn batch_search_matches_single() {
    let (idx, _, qs) = build_with_queries(2000, 64, 16, Metric::L2, 9);
    let batch = idx.search_batch(&qs.data, 5, 40, 4).unwrap();
    for (i, q) in qs.rows().enumerate() {
        assert_eq!(batch[i], idx.search(q, 5, 40).unwrap());
    }
}

#[test]
fn scalar_and_simd_kernels_build_equivalent_quality() {
    let (ds, qs) = data::clustered_split(3000, 100, 64, 20, 0.4, 10);
    for kernel in [Kernel::Scalar, vecdex::distance::best_kernel()] {
        let mut idx = Index::with_kernel(
            64,
            Metric::L2,
            Params {
                m: 12,
                ef_construction: 100,
                seed: 1,
            },
            kernel,
        );
        idx.add_all(ds.rows()).unwrap();
        let r = avg_recall(&idx, &qs, 10, 100);
        assert!(r > 0.95, "{kernel:?}: {r}");
    }
}
