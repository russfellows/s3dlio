// tests/test_direct_put_cancel_intact.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>
//
// A direct:// PUT that is cancelled while it WAITS for bounce buffers must leave the previous
// object intact: the target is created/truncated only once the buffers are leased (it used to be
// opened with O_TRUNC first, so a cancelled waiter left an EMPTY object over a good one).
//
// Two things made this test fail intermittently (issue #299), both of the TEST, not of the pool:
//   1. The pool is per NUMA node and a PUT leases from the node of the CPU its blocking thread
//      happens to run on. On a multi-node machine a "waiter" that lands on the other node finds
//      that node's pair free and starts writing instead of waiting. The test therefore pins
//      itself, before it starts the runtime (whose threads inherit the mask), to the CPUs of ONE
//      node, so all of its PUTs use one pool whatever the scheduler does.
//   2. It slept 100 ms on a runtime worker (blocking it) and assumed B and C had reached the
//      wait by then; under load they may not even have been polled yet, and aborting a task
//      that has not reached the pool means no wait is ever abandoned. It now waits until
//      `bounce_stats().waiting` says both are really queued.

#[path = "common/odirect.rs"]
mod odirect;

use bytes::Bytes;
use s3dlio::direct_bounce::{
    __bench_configure, bounce_stats, BounceConfig, BusyPolicy, GetStrategy, PutStrategy,
};
use s3dlio::file_store_direct::{ConfigurableFileSystemObjectStore, FileSystemConfig};
use s3dlio::object_store::ObjectStore;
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
    (0..len)
        .map(|i| ((i + seed).wrapping_mul(131) ^ ((i + seed) >> 8).wrapping_mul(7)) as u8)
        .collect()
}

async fn wait_for(what: &str, cond: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(60);
    while !cond() {
        assert!(Instant::now() < deadline, "timed out waiting for: {what}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[test]
fn cancelling_a_put_that_waits_for_buffers_leaves_the_old_object_intact() {
    // Pin BEFORE the runtime exists: its worker threads, and the blocking threads they start,
    // inherit the mask.
    pin_to_current_numa_node();
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .expect("runtime")
        .block_on(cancelling_a_put_that_waits_for_buffers_leaves_the_old_object_intact_body());
}

async fn cancelling_a_put_that_waits_for_buffers_leaves_the_old_object_intact_body() {
    let Some(dir) = odirect::odirect_scratch_dir("direct-put-cancel-intact-") else {
        return;
    };
    assert!(__bench_configure(BounceConfig {
        buffer_size: 4 * MIB,
        pairs_per_node: 1, // one pair per node: a long PUT blocks every other
        busy: BusyPolicy::Wait,
        put: PutStrategy::Pooled,
        get: GetStrategy::Direct,
    }));
    let store = Arc::new(ConfigurableFileSystemObjectStore::new(FileSystemConfig {
        direct_io: true,
        ..FileSystemConfig::default()
    }));
    let base = dir.path().display().to_string();
    let old = pattern(9 * MIB + 5, 1);
    let x = format!("direct://{base}/x.bin");
    store
        .put(&x, Bytes::from(old.clone()))
        .await
        .expect("seed x");
    let fresh_name = format!("direct://{base}/never-written.bin");

    // B's and C's data is made before A starts: made in their tasks it took a debug build longer
    // than A's whole write, so there was nothing left to queue behind.
    let b_data = Bytes::from(pattern(5 * MIB, 3));
    let c_data = Bytes::from(pattern(5 * MIB, 4));

    // A: a long PUT that holds the only pair of this node.
    let before = bounce_stats();
    let a_uri = format!("direct://{base}/y.bin");
    let a_data = Bytes::from(pattern(384 * MIB + 3, 2));
    let a = {
        let store = store.clone();
        tokio::spawn(async move { store.put(&a_uri, a_data).await })
    };
    wait_for("A to lease the pair", || {
        bounce_stats().leases[0] > before.leases[0]
    })
    .await;

    // B: PUT of other data over x.bin, and C: a PUT of a NEW object. Both queue behind A.
    let b = {
        let store = store.clone();
        let x = x.clone();
        tokio::spawn(async move { store.put(&x, b_data).await })
    };
    let c = {
        let store = store.clone();
        let n = fresh_name.clone();
        tokio::spawn(async move { store.put(&n, c_data).await })
    };
    // Both are really queued for buffers (not merely spawned): deterministic, no sleeping.
    wait_for("B and C to queue", || {
        bounce_stats().waiting >= before.waiting + 2
    })
    .await;
    assert_eq!(
        bounce_stats().leases[0],
        before.leases[0] + 1,
        "only A may hold the pair; B and C are waiting"
    );
    assert!(
        !a.is_finished(),
        "A finished too early for this test to mean anything"
    );

    // Cancel both waiters.
    b.abort();
    c.abort();
    let _ = b.await;
    let _ = c.await;
    wait_for("the waits to be abandoned", || {
        bounce_stats().cancelled_waits >= before.cancelled_waits + 2
    })
    .await;

    // The old object is untouched, and no object was created for C.
    assert_eq!(
        std::fs::read(dir.path().join("x.bin")).unwrap(),
        old,
        "a cancelled waiter truncated or rewrote the previous object"
    );
    assert!(
        !dir.path().join("never-written.bin").exists(),
        "a cancelled waiter created an (empty) object"
    );

    a.await.expect("A").expect("A's put");
    assert_eq!(std::fs::read(dir.path().join("x.bin")).unwrap(), old);
    assert_eq!(
        std::fs::metadata(dir.path().join("y.bin")).unwrap().len() as usize,
        384 * MIB + 3
    );
}
