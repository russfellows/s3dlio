// tests/direct_small_objects_296.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>
//
// #296: every byte of a direct:// PUT, streaming-writer write, GET and get_into goes through
// O_DIRECT, however small the object is and whatever its length modulo the alignment.
//
// Before 0.10.2 an object below `min_io_size` (and the unaligned tail of every streaming
// write) silently went through the page cache. Proof here, per size and per operation:
//   * exact file size and content;
//   * the process-wide `direct_io_counters()` tick (a direct PUT/GET) and the fallback counters
//     do not; the bounce pool (`bounce_stats()`) served the padded final block / the tail;
//   * PAGE-CACHE proof: after the operation the file has no page in the page cache (`mincore`
//     on a shared mapping), which is what buffered I/O would leave behind (after a PUT or a
//     streaming write of an odd size the last page is allowed: see
//     `only_the_truncated_page_is_cached`).
// get_into additionally checks that the caller's canary bytes around the destination are
// untouched.
//
// The counters are process-wide: every scenario runs in the ONE test below, in sequence.

#[path = "common/odirect.rs"]
mod odirect;

use bytes::Bytes;
use s3dlio::direct_bounce::{bounce_stats, BounceStats};
use s3dlio::file_store_direct::{
    direct_io_counters, ConfigurableFileSystemObjectStore, DirectIoCounters, FileSystemConfig,
};
use s3dlio::memory::AlignedBuf;
use s3dlio::object_store::{ObjectStore, ReceiveProgress, WriterOptions};
use std::os::fd::AsRawFd;
use std::path::Path;

const MIB: usize = 1024 * 1024;
const PAGE: usize = 4096;
const FILL: u8 = 0xA5;

/// 1 B, a sub-block object (3901 B is IOR mdtest's file size), the three sizes around one
/// block, 64 KiB - 1, and a large object (several bounce buffers) with an odd tail.
const SIZES: [usize; 8] = [
    1,
    3901,
    4095,
    4096,
    4097,
    64 * 1024 - 1,
    33 * MIB + 4093,
    9 * MIB + 37,
];

fn pattern(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| (i % 251) as u8 ^ ((i / 251) % 13) as u8)
        .collect()
}

struct Snap {
    io: DirectIoCounters,
    pool: BounceStats,
}

fn snap() -> Snap {
    Snap {
        io: direct_io_counters(),
        pool: bounce_stats(),
    }
}

/// Bounce buffers used in direction `d` (0 = PUT, 1 = GET) between two snapshots: pool leases,
/// private (implicit or busy-fallback) buffers, and the small-transfer private buffers.
fn bounce_uses(a: &Snap, b: &Snap, d: usize) -> u64 {
    (b.pool.leases[d] - a.pool.leases[d])
        + (b.pool.implicit_fallbacks[d] - a.pool.implicit_fallbacks[d])
        + (b.pool.fallbacks[d] - a.pool.fallbacks[d])
        + (b.pool.small_private[d] - a.pool.small_private[d])
}

/// How many pages of `path` are resident in the page cache.
fn resident_pages(path: &Path) -> usize {
    resident(path).iter().filter(|r| **r).count()
}

/// Whether only what truncating a padded file can leave behind is in the page cache after a PUT
/// or a streaming write. A size that is not a multiple of the page size is written as whole pages
/// and truncated to its exact size, and some file systems (XFS) zero the end of the last block
/// through the page cache then. That is the kernel's doing, not a transfer by s3dlio, and it can
/// only be the last, partly used page. ext4 leaves nothing.
fn only_the_truncated_page_is_cached(path: &Path, len: usize) -> bool {
    let pages = resident(path);
    let allowed = usize::from(!len.is_multiple_of(PAGE));
    pages.iter().rev().skip(allowed).all(|cached| !cached)
}

/// Which pages of `path` are resident in the page cache (`mincore` on a shared mapping, which
/// does not itself fault anything in).
fn resident(path: &Path) -> Vec<bool> {
    let file = std::fs::File::open(path).unwrap();
    let len = file.metadata().unwrap().len() as usize;
    assert!(len > 0);
    let pages = len.div_ceil(PAGE);
    let mut vec = vec![0u8; pages];
    // SAFETY: a read-only shared mapping of `len` bytes of an open file; unmapped below.
    unsafe {
        let p = libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_SHARED,
            file.as_raw_fd(),
            0,
        );
        assert_ne!(p, libc::MAP_FAILED, "mmap");
        let rc = libc::mincore(p, len, vec.as_mut_ptr());
        libc::munmap(p, len);
        assert_eq!(rc, 0, "mincore");
    }
    vec.iter().map(|b| b & 1 == 1).collect()
}

/// Write `data` with ordinary I/O, make it durable and drop it from the page cache, so a read
/// test starts cold.
fn write_cold(path: &Path, data: &[u8]) {
    std::fs::write(path, data).unwrap();
    let f = std::fs::File::open(path).unwrap();
    f.sync_all().unwrap();
    // SAFETY: plain fadvise on an open descriptor.
    let rc = unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    assert_eq!(rc, 0);
    assert_eq!(resident_pages(path), 0, "the fixture must start cold");
}

fn backing(len: usize) -> AlignedBuf {
    let mut buf = AlignedBuf::new_zeroed(len, PAGE).expect("aligned buffer");
    buf.as_mut_slice().fill(FILL);
    buf
}

/// Failed checks are collected (not fatal) so one run lists EVERY operation that bypassed
/// O_DIRECT, and are asserted empty at the end of the test.
static FAILURES: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

macro_rules! soft {
    ($cond:expr, $($msg:tt)+) => {
        if !$cond {
            FAILURES.lock().unwrap().push(format!($($msg)+));
        }
    };
}

macro_rules! soft_eq {
    ($left:expr, $right:expr, $($msg:tt)+) => {{
        let (l, r) = (&$left, &$right);
        if l != r {
            FAILURES
                .lock()
                .unwrap()
                .push(format!("{}: left {:?} != right {:?}", format!($($msg)+), l, r));
        }
    }};
    ($left:expr, $right:expr) => {{
        let (l, r) = (&$left, &$right);
        if l != r {
            FAILURES.lock().unwrap().push(format!("left {:?} != right {:?}", l, r));
        }
    }};
}

/// `puts`: how many `direct_puts` the operation must have counted (a whole-buffer PUT: 1; the
/// counters count `put` transfers, not streaming writers: 0).
fn check_put(
    dir: &Path,
    name: &str,
    data: &[u8],
    before: &Snap,
    after: &Snap,
    what: &str,
    puts: u64,
) {
    let path = dir.join(name);
    let len = data.len();
    soft_eq!(
        std::fs::metadata(&path).unwrap().len() as usize,
        len,
        "{what} {len}: exact size"
    );
    soft_eq!(
        after.io.direct_puts - before.io.direct_puts,
        puts,
        "{what} {len}: direct PUTs counted"
    );
    soft_eq!(
        after.io.put_fallbacks,
        before.io.put_fallbacks,
        "{what} {len}: no buffered fallback"
    );
    // Checked BEFORE the content is read back (a buffered read would populate the cache).
    soft!(
        only_the_truncated_page_is_cached(&path, len),
        "{what} {len}: the page cache holds pages of the file, so some bytes were not O_DIRECT"
    );
    soft!(
        std::fs::read(&path).unwrap() == data,
        "{what} {len}: content"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_byte_of_a_direct_object_goes_through_o_direct() {
    let Some(tmp) = odirect::odirect_scratch_dir("direct-small-296-") else {
        return;
    };
    let dir = tmp.path();

    // The documented defaults: no buffered short-cut for small objects.
    assert_eq!(FileSystemConfig::direct_io().min_io_size, 0);
    assert_eq!(FileSystemConfig::high_performance().min_io_size, 0);
    let store = ConfigurableFileSystemObjectStore::new(FileSystemConfig::direct_io());

    for &len in &SIZES {
        let data = pattern(len);

        // ---- whole-buffer PUT -----------------------------------------------------------
        {
            let name = format!("put-{len}");
            let uri = format!("direct://{}/{name}", dir.display());
            let before = snap();
            store.put(&uri, Bytes::from(data.clone())).await.unwrap();
            let after = snap();
            check_put(dir, &name, &data, &before, &after, "PUT", 1);
            // A sub-block object, and the unaligned tail of any other, is bounced (zero-padded
            // block).
            soft!(
                len % PAGE == 0 || bounce_uses(&before, &after, 0) >= 1,
                "PUT {len}: the padded final block comes from a bounce buffer"
            );
        }

        // ---- streaming writer: uneven chunks, unaligned boundaries ----------------------
        {
            let name = format!("stream-{len}");
            let uri = format!("direct://{}/{name}", dir.display());
            let before = snap();
            let mut w = store
                .create_writer(&uri, WriterOptions::new())
                .await
                .unwrap();
            let mut at = 0;
            for step in [1usize, 1000, 5000, 3 * MIB + 7, usize::MAX] {
                if at >= len {
                    break;
                }
                let n = step.min(len - at);
                w.write_chunk(&data[at..at + n]).await.unwrap();
                at += n;
            }
            w.finalize().await.unwrap();
            let after = snap();
            check_put(dir, &name, &data, &before, &after, "streaming writer", 0);
        }

        // ---- GET and get_into of a cold file --------------------------------------------
        {
            let name = format!("get-{len}");
            let path = dir.join(&name);
            let uri = format!("direct://{}/{name}", dir.display());

            write_cold(&path, &data);
            let before = snap();
            let got = store.get(&uri).await.unwrap();
            let after = snap();
            soft!(got.as_ref() == data.as_slice(), "GET {len}: content");
            soft_eq!(got.len(), len, "GET {len}: exact size");
            soft_eq!(after.io.direct_gets - before.io.direct_gets, 1, "GET {len}");
            soft_eq!(after.io.get_fallbacks, before.io.get_fallbacks, "GET {len}");
            soft_eq!(resident_pages(&path), 0, "GET {len}: page cache was used");

            // get_into, aligned destination (only the sub-block tail is bounced) and an
            // unaligned one (all bounced), each between canaries.
            for start in [PAGE, PAGE + 1] {
                write_cold(&path, &data);
                let mut b = backing(len + 3 * PAGE);
                let before = snap();
                let progress = ReceiveProgress::new();
                store
                    .get_into(&uri, &mut b.as_mut_slice()[start..start + len], &progress)
                    .await
                    .unwrap();
                let after = snap();
                let all = b.as_slice();
                soft!(
                    all[start..start + len] == *data.as_slice(),
                    "get_into {len}@{start}: content"
                );
                soft!(
                    all[..start].iter().all(|x| *x == FILL),
                    "get_into {len}@{start}: wrote before the destination"
                );
                soft!(
                    all[start + len..].iter().all(|x| *x == FILL),
                    "get_into {len}@{start}: wrote past the destination"
                );
                soft_eq!(
                    after.io.direct_gets - before.io.direct_gets,
                    1,
                    "get_into {len}@{start}: direct"
                );
                soft_eq!(
                    after.io.get_fallbacks,
                    before.io.get_fallbacks,
                    "get_into {len}@{start}"
                );
                if len % PAGE != 0 || start % PAGE != 0 {
                    soft!(
                        bounce_uses(&before, &after, 1) >= 1,
                        "get_into {len}@{start}: the unaligned part goes through the bounce pool"
                    );
                }
                soft_eq!(
                    resident_pages(&path),
                    0,
                    "get_into {len}@{start}: page cache was used"
                );
            }
        }
    }

    // ---- the explicit opt-out still sends a small object through the page cache ----------
    {
        let opt_out = ConfigurableFileSystemObjectStore::new(FileSystemConfig {
            direct_io: true,
            min_io_size: PAGE,
            ..FileSystemConfig::direct_io()
        });
        let data = pattern(100);
        let uri = format!("direct://{}/opt-out", dir.display());
        let before = snap();
        opt_out.put(&uri, Bytes::from(data.clone())).await.unwrap();
        let got = opt_out.get(&uri).await.unwrap();
        soft!(got.as_ref() == data.as_slice(), "opt-out GET content");
        let after = snap();
        soft_eq!(after.io.direct_puts, before.io.direct_puts, "opt-out PUT");
        soft_eq!(after.io.direct_gets, before.io.direct_gets, "opt-out GET");
    }

    let failures = FAILURES.lock().unwrap();
    assert!(
        failures.is_empty(),
        "{} check(s) failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
