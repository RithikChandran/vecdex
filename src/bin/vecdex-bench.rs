//! Recall / throughput benchmark.
//!
//!   vecdex-bench [--n 100000] [--dim 128] [--queries 1000] [--k 10]
//!                [--m 16] [--efc 200] [--threads N]
//!                [--base sift_base.fvecs --query sift_query.fvecs] [--dump DIR]
//!
//! With --base/--query it runs on a real dataset such as SIFT1M
//! (http://corpus-texmex.irisa.fr). Otherwise it generates clustered data.

use std::time::Instant;

use vecdex::{data, distance, Index, Kernel, Metric, Params};

struct Args {
    n: usize,
    dim: usize,
    queries: usize,
    k: usize,
    m: usize,
    efc: usize,
    threads: usize,
    base: Option<String>,
    query: Option<String>,
    dump: Option<String>,
}

fn parse() -> Args {
    let mut a = Args {
        n: 100_000,
        dim: 128,
        queries: 1000,
        k: 10,
        m: 16,
        efc: 200,
        threads: std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
        base: None,
        query: None,
        dump: None,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let v = argv.get(i + 1).cloned().unwrap_or_default();
        let num = || v.parse::<usize>().expect("number expected");
        match argv[i].as_str() {
            "--n" => a.n = num(),
            "--dim" => a.dim = num(),
            "--queries" => a.queries = num(),
            "--k" => a.k = num(),
            "--m" => a.m = num(),
            "--efc" => a.efc = num(),
            "--threads" => a.threads = num(),
            "--base" => a.base = Some(v),
            "--query" => a.query = Some(v),
            "--dump" => a.dump = Some(v),
            other => panic!("unknown flag {other}"),
        }
        i += 2;
    }
    a
}

fn ground_truth(idx: &Index, qs: &data::Dataset, k: usize, threads: usize) -> Vec<Vec<u32>> {
    let per = qs.len().div_ceil(threads);
    let mut out = vec![Vec::new(); qs.len()];
    std::thread::scope(|s| {
        for (t, chunk) in out.chunks_mut(per).enumerate() {
            s.spawn(move || {
                for (j, slot) in chunk.iter_mut().enumerate() {
                    *slot = idx
                        .brute_force(qs.row(t * per + j), k)
                        .iter()
                        .map(|n| n.id)
                        .collect();
                }
            });
        }
    });
    out
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((p / 100.0) * (sorted.len() - 1) as f64).round() as usize]
}

fn main() {
    let a = parse();
    let (base, qs, source) = match (&a.base, &a.query) {
        (Some(b), Some(q)) => (
            data::read_fvecs(b, Some(a.n)).expect("read base"),
            data::read_fvecs(q, Some(a.queries)).expect("read queries"),
            b.to_string(),
        ),
        _ => {
            let (b, q) = data::clustered_split(a.n, a.queries, a.dim, 100, 0.35, 7);
            (
                b,
                q,
                "synthetic clustered (100 gaussian clusters)".to_string(),
            )
        }
    };
    if let Some(dir) = &a.dump {
        // Export the exact data so other libraries can be compared on it.
        std::fs::create_dir_all(dir).unwrap();
        data::write_fvecs(format!("{dir}/base.fvecs"), &base).unwrap();
        data::write_fvecs(format!("{dir}/query.fvecs"), &qs).unwrap();
        println!("wrote {dir}/base.fvecs and {dir}/query.fvecs");
        return;
    }
    let kernel = distance::best_kernel();
    println!("dataset   {source}");
    println!(
        "          n={} dim={} queries={} k={}",
        base.len(),
        base.dim,
        qs.len(),
        a.k
    );
    println!("params    M={} ef_construction={}", a.m, a.efc);
    println!("kernel    {kernel:?}, {} threads available\n", a.threads);

    // ---- build
    let t = Instant::now();
    let mut idx = Index::new(
        base.dim,
        Metric::L2,
        Params {
            m: a.m,
            ef_construction: a.efc,
            seed: 1,
        },
    );
    for (i, v) in base.rows().enumerate() {
        idx.add(v).unwrap();
        if (i + 1) % 20_000 == 0 {
            eprint!("\r  built {}/{}", i + 1, base.len());
        }
    }
    let build_s = t.elapsed().as_secs_f64();
    eprintln!();
    println!(
        "build     {:.1} s ({:.0} inserts/s), {:.1} MB, {} layers",
        build_s,
        base.len() as f64 / build_s,
        idx.memory_bytes() as f64 / 1e6,
        idx.max_level() + 1
    );

    // ---- ground truth
    let t = Instant::now();
    let truth = ground_truth(&idx, &qs, a.k, a.threads);
    let bf_s = t.elapsed().as_secs_f64();
    let bf_qps = qs.len() as f64 / bf_s * 1.0;
    println!(
        "exact     brute force: {:.0} QPS on {} threads\n",
        bf_qps, a.threads
    );

    // ---- warm caches so the first row is not penalized
    for q in qs.rows() {
        let _ = idx.search(q, a.k, 64).unwrap();
    }

    // ---- sweep ef
    println!(
        "{:>5}  {:>9}  {:>12}  {:>14}  {:>16}",
        "ef",
        "recall@k",
        "QPS 1 thread",
        format!("QPS {} threads", a.threads),
        "latency p50/p99"
    );
    for ef in [10, 16, 32, 64, 128, 256] {
        let mut lat = Vec::with_capacity(qs.len());
        let mut rec = 0.0;
        let t = Instant::now();
        for (i, q) in qs.rows().enumerate() {
            let t0 = Instant::now();
            let hits = idx.search(q, a.k, ef).unwrap();
            lat.push(t0.elapsed().as_secs_f64() * 1e6);
            let ids: Vec<u32> = hits.iter().map(|h| h.id).collect();
            rec += data::recall(&ids, &truth[i], a.k);
        }
        let qps1 = qs.len() as f64 / t.elapsed().as_secs_f64();
        let t = Instant::now();
        let _ = idx.search_batch(&qs.data, a.k, ef, a.threads).unwrap();
        let qpsn = qs.len() as f64 / t.elapsed().as_secs_f64();
        lat.sort_by(|x, y| x.total_cmp(y));
        println!(
            "{:>5}  {:>9.4}  {:>12.0}  {:>14.0}  {:>7.0} / {:<6.0}us",
            ef,
            rec / qs.len() as f64,
            qps1,
            qpsn,
            percentile(&lat, 50.0),
            percentile(&lat, 99.0)
        );
    }

    // ---- SIMD vs scalar on the raw kernel
    let reps = 2_000_000usize;
    let mut sink = 0.0f32;
    let mut timing = |k: Kernel| {
        let f = distance::distance_fn(Metric::L2, k);
        let t = Instant::now();
        for i in 0..reps {
            sink += f(base.row(i % 1000), qs.row(i % qs.len()));
        }
        t.elapsed().as_secs_f64() / reps as f64 * 1e9
    };
    let scalar = timing(Kernel::Scalar);
    let simd = timing(kernel);
    println!(
        "\nL2 kernel, dim {}: scalar {:.1} ns, {:?} {:.1} ns  ({:.1}x)",
        base.dim,
        scalar,
        kernel,
        simd,
        scalar / simd
    );
    if sink == f32::MAX {
        println!();
    }

    // ---- persistence
    let path = std::env::temp_dir().join("vecdex-bench.vdx");
    let t = Instant::now();
    idx.save(&path).unwrap();
    let save_s = t.elapsed().as_secs_f64();
    let size = std::fs::metadata(&path).unwrap().len();
    let t = Instant::now();
    let loaded = Index::load(&path).unwrap();
    let load_s = t.elapsed().as_secs_f64();
    std::fs::remove_file(&path).ok();
    assert_eq!(loaded.len(), idx.len());
    println!(
        "persist   save {:.2} s, load {:.2} s, {:.1} MB on disk (checksummed)",
        save_s,
        load_s,
        size as f64 / 1e6
    );
}
