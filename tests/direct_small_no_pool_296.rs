// tests/direct_small_no_pool_296.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>
//
// #296: small direct:// transfers never touch the bounce pool. With ONE pair per node and a long
// bulk PUT holding it, a small PUT, GET and get_into (a) complete while the bulk PUT is still
// running, (b) do not lease or wait (`leases`, `waited`, `waiting` unchanged) and (c) are counted
// in `small_private`. Before the fix each of them queued behind the bulk PUT in the pool's FIFO.
//
// The test pins itself to one NUMA node (as test_direct_put_cancel_intact does) so that the bulk
// PUT and the small operations would share one pool.

#[path = "common/odirect.rs"]
mod odirect;

use bytes::Bytes;
use s3dlio::direct_bounce::{
    __bench_configure, bounce_stats, BounceConfig, BusyPolicy, GetStrategy, PutStrategy,
};
use s3dlio::file_store_direct::{ConfigurableFileSystemObjectStore, FileSystemConfig};
use s3dlio::object_store::{ObjectStore, ReceiveProgress};
use std::sync::Arc;
use std::time::{Duration, Instant};

const MIB: usize = 1024 * 1024;

/// Parse a sysfs cpulist ("0,2,4-7") into CPU numbers.
fn parse_cpulist(list: &str) -> Vec<usize> {
    let mut cpus = Vec::new();
    for part in list.trim().split(',').filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => {
                if let (Ok(a), Ok(b)) = (a.parse::<usize>(), b.parse::<usize>()) {
                    cpus.extend(a..=b);
                }
            }
            None => cpus.extend(part.parse::<usize>()),
        }
    }
    cpus
}

/// Restrict the calling thread (and every thread it creates later) to the CPUs of the NUMA node
/// it is running on, so that every PUT of this test leases from the same node's pool. Does
/// nothing on a host without NUMA information (one node anyway).
fn pin_to_current_numa_node() {
    // SAFETY: sched_getcpu has no preconditions.
    let cpu = unsafe { libc::sched_getcpu() };
    let Ok(cpu) = usize::try_from(cpu) else {
        return;
    };
    let Ok(nodes) = std::fs::read_dir("/sys/devices/system/node") else {
        return;
    };
    for node in nodes.flatten() {
        let name = node.file_name();
        if !name.to_string_lossy().starts_with("node") {
            continue;
        }
        let Ok(list) = std::fs::read_to_string(node.path().join("cpulist")) else {
            continue;
        };
        let cpus = parse_cpulist(&list);
        if !cpus.contains(&cpu) {
            continue;
        }
        // SAFETY: cpu_set_t is plain data; the libc macros only touch it.
        unsafe {
            let mut allowed: libc::cpu_set_t = std::mem::zeroed();
            libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut allowed);
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            for &c in &cpus {
                if c < libc::CPU_SETSIZE as usize && libc::CPU_ISSET(c, &allowed) {
                    libc::CPU_SET(c, &mut set);
                }
            }
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
        }
        return;
    }
}

fn pattern(len: usize, seed: usize) -> Vec<u8> {
    (0..len).map(|i| ((i + seed) % 251) as u8).collect()
}

#[test]
fn small_transfers_do_not_wait_for_the_bounce_pool() {
    pin_to_current_numa_node();
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .expect("runtime")
        .block_on(body());
}

async fn body() {
    let Some(tmp) = odirect::odirect_scratch_dir("direct-small-nopool-296-") else {
        return;
    };
    assert!(__bench_configure(BounceConfig {
        buffer_size: 4 * MIB,
        pairs_per_node: 1, // ONE pair per node: a bulk PUT holds the whole pool
        busy: BusyPolicy::Wait,
        put: PutStrategy::Pooled,
        get: GetStrategy::Pooled, // even pooled GET mode must keep small objects out of the pool
    }));
    let store = Arc::new(ConfigurableFileSystemObjectStore::new(
        FileSystemConfig::direct_io(),
    ));
    let base = tmp.path().display().to_string();

    // Fixtures for the small reads, made before the pool is occupied.
    let small = pattern(3901, 5);
    let uri_small = format!("direct://{base}/small.bin");
    std::fs::write(tmp.path().join("small.bin"), &small).unwrap();

    // The bulk PUT: an unaligned source, so it is bounced through (and holds) the only pair.
    let before = bounce_stats();
    let bulk_uri = format!("direct://{base}/bulk.bin");
    let bulk = Bytes::from(pattern(384 * MIB + 3, 2));
    let a = {
        let store = store.clone();
        tokio::spawn(async move { store.put(&bulk_uri, bulk).await })
    };
    let deadline = Instant::now() + Duration::from_secs(60);
    while bounce_stats().leases[0] == before.leases[0] {
        assert!(
            Instant::now() < deadline,
            "the bulk PUT never leased the pair"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    let held = bounce_stats();
    assert!(held.leased_bytes > 0);

    // Small PUT, GET, get_into and several concurrent ones: all complete (generous deadline)
    // while the bulk PUT still holds the pair.
    let ops = async {
        let uri_put = format!("direct://{base}/new-small.bin");
        let data = pattern(3901, 9);
        store
            .put(&uri_put, Bytes::from(data.clone()))
            .await
            .expect("small PUT");
        assert_eq!(
            std::fs::read(tmp.path().join("new-small.bin")).unwrap(),
            data
        );

        let got = store.get(&uri_small).await.expect("small GET");
        assert_eq!(got.as_ref(), small.as_slice());

        let mut dst = vec![0u8; small.len()];
        store
            .get_into(&uri_small, &mut dst, &ReceiveProgress::new())
            .await
            .expect("small get_into");
        assert_eq!(dst, small);

        let mut tasks = Vec::new();
        for i in 0..16usize {
            let (store, base) = (store.clone(), base.clone());
            tasks.push(tokio::spawn(async move {
                let uri = format!("direct://{base}/many-{i}.bin");
                store
                    .put(&uri, Bytes::from(pattern(1 + i * 211, i)))
                    .await
                    .unwrap();
            }));
        }
        for t in tasks {
            t.await.unwrap();
        }
    };
    tokio::time::timeout(Duration::from_secs(120), ops)
        .await
        .expect("small transfers must not wait for the bulk PUT");

    let after = bounce_stats();
    assert!(
        !a.is_finished(),
        "the bulk PUT finished before the small transfers did: they waited behind it in the pool \
         (or the bulk PUT is too short for this test to mean anything)"
    );
    assert!(after.leased_bytes > 0, "the bulk PUT still holds the pair");
    assert_eq!(
        after.leases[0], held.leases[0],
        "a small PUT leased from the pool"
    );
    assert_eq!(
        after.leases[1], held.leases[1],
        "a small GET leased from the pool"
    );
    assert_eq!(
        after.waited, held.waited,
        "a small transfer waited for the pool"
    );
    assert_eq!(after.waiting, 0, "nothing is queued");
    assert_eq!(after.implicit_fallbacks, held.implicit_fallbacks);
    assert!(
        after.small_private[0] >= held.small_private[0] + 17,
        "small PUTs are counted: {:?} -> {:?}",
        held.small_private,
        after.small_private
    );
    assert!(
        after.small_private[1] > held.small_private[1],
        "the small get_into is counted"
    );

    a.await.expect("bulk task").expect("bulk PUT");
    assert_eq!(
        std::fs::metadata(tmp.path().join("bulk.bin"))
            .unwrap()
            .len() as usize,
        384 * MIB + 3
    );
}
