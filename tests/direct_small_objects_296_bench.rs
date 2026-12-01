// tests/direct_small_objects_296_bench.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>
//
// #296 cost measurement, NOT a pass/fail test (ignored by default): small-file create and read
// rates over `direct://` with the page-cache path (`min_io_size` opt-out, the pre-0.10.2
// behaviour) against padded O_DIRECT + truncate (the new default).
//
//   S3DLIO_TEST_DIR=/path/on/ext4-or-xfs \
//   cargo test --release --test direct_small_objects_296_bench -- --ignored --nocapture
//
// Optional: S3DLIO_BENCH_FILES (default 20000), S3DLIO_BENCH_CONCURRENCY (default 32).
// A buffered PUT leaves the file in the page cache, so the "buffered GET" is timed twice: right
// after the PUT (cached, what the benchmark would measure) and after the data was written back
// and evicted (cold, what the device delivers).

#[path = "common/odirect.rs"]
mod odirect;

use bytes::Bytes;
use s3dlio::file_store_direct::{ConfigurableFileSystemObjectStore, FileSystemConfig};
use s3dlio::object_store::ObjectStore;
use std::os::fd::AsRawFd;
use std::sync::Arc;
use std::time::Instant;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn evict_all(dir: &std::path::Path, n: usize) {
    // Write each file back, then drop its pages (fadvise only evicts clean pages).
    for i in 0..n {
        if let Ok(f) = std::fs::File::open(dir.join(format!("f{i}"))) {
            let _ = f.sync_all();
            // SAFETY: plain fadvise on a descriptor we own.
            unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        }
    }
}

/// Run `n` operations with `conc` in flight; returns operations per second.
async fn run<F, Fut>(n: usize, conc: usize, op: F) -> f64
where
    F: Fn(usize) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    let op = Arc::new(op);
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let t = Instant::now();
    let mut tasks = Vec::new();
    for _ in 0..conc {
        let (op, next) = (op.clone(), next.clone());
        tasks.push(tokio::spawn(async move {
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n {
                    break;
                }
                op(i).await;
            }
        }));
    }
    for t in tasks {
        t.await.unwrap();
    }
    n as f64 / t.elapsed().as_secs_f64()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "benchmark: run explicitly with --ignored --nocapture (see the header)"]
async fn small_file_rates_buffered_vs_padded_o_direct() {
    let Some(tmp) = odirect::odirect_scratch_dir("direct-small-296-bench-") else {
        return;
    };
    let n = env_usize("S3DLIO_BENCH_FILES", 20_000);
    println!("files per cell: {n}; ops/s (higher is better)");
    println!(
        "{:>7} {:>5} | {:>11} {:>11} {:>11} | {:>11} {:>11}",
        "size", "conc", "buf PUT", "buf GET hot", "buf GET cold", "dio PUT", "dio GET"
    );
    for size in [1usize, 3901, 4095, 64 * 1024 - 1] {
        let mut concs = vec![1usize, env_usize("S3DLIO_BENCH_CONCURRENCY", 32)];
        if size == 3901 {
            concs.push(128);
        }
        for conc in concs {
            let mut row = Vec::new();
            for (name, min_io) in [("buf", 1usize << 30), ("dio", 0)] {
                let store = Arc::new(ConfigurableFileSystemObjectStore::new(FileSystemConfig {
                    min_io_size: min_io,
                    ..FileSystemConfig::direct_io()
                }));
                let dir = tmp.path().join(format!("{name}-{size}-{conc}"));
                std::fs::create_dir_all(&dir).unwrap();
                let data = Bytes::from(vec![0x5Au8; size]);
                let base = dir.display().to_string();
                let put = {
                    let (store, data, base) = (store.clone(), data.clone(), base.clone());
                    run(n, conc, move |i| {
                        let (store, data, uri) =
                            (store.clone(), data.clone(), format!("direct://{base}/f{i}"));
                        async move { store.put(&uri, data).await.unwrap() }
                    })
                    .await
                };
                let get = |store: Arc<ConfigurableFileSystemObjectStore>, base: String| {
                    run(n, conc, move |i| {
                        let (store, uri) = (store.clone(), format!("direct://{base}/f{i}"));
                        async move {
                            let b = store.get(&uri).await.unwrap();
                            assert_eq!(b.len(), size);
                        }
                    })
                };
                let hot = get(store.clone(), base.clone()).await;
                if name == "buf" {
                    evict_all(&dir, n);
                    let cold = get(store.clone(), base.clone()).await;
                    row.push(put);
                    row.push(hot);
                    row.push(cold);
                } else {
                    // O_DIRECT reads always reach the device: hot == cold.
                    row.push(put);
                    row.push(hot);
                }
                std::fs::remove_dir_all(&dir).unwrap();
            }
            println!(
                "{:>7} {:>5} | {:>11.0} {:>11.0} {:>11.0} | {:>11.0} {:>11.0}",
                size, conc, row[0], row[1], row[2], row[3], row[4]
            );
        }
    }
}
