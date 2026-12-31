// src/file_store_direct_318_tests.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>

//! #318: `direct://` never falls back to buffered I/O. An O_DIRECT failure is returned with its
//! OS error, and everything the fallback used to cover up works with O_DIRECT itself.

use super::*;
use crate::direct_fault::{arm, Action, At, Call, Op};
use crate::file_store::FileSystemObjectStore;

const MIB: usize = 1024 * 1024;
const PAGE: usize = 4096;
const CHUNK: usize = crate::file_get_into::GET_INTO_CHUNK_BYTES;

/// The errors a `direct://` transfer must hand back untouched.
const ERRNOS: [i32; 8] = [
    libc::EINVAL,
    libc::EOPNOTSUPP,
    libc::EIO,
    libc::EACCES,
    libc::EPERM,
    libc::EROFS,
    libc::ENOSPC,
    libc::EDQUOT,
];

fn pattern(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| ((i * 31 + i / 4096) % 251) as u8)
        .collect()
}

/// A scratch directory on a filesystem that does O_DIRECT, or `None` (a reported skip).
fn odirect_dir() -> Option<tempfile::TempDir> {
    use std::os::unix::fs::OpenOptionsExt;
    let base = std::env::var_os("S3DLIO_TEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("target/tmp"));
    std::fs::create_dir_all(&base).unwrap();
    let dir = tempfile::Builder::new()
        .prefix("direct318-")
        .tempdir_in(base)
        .unwrap();
    let probe = dir.path().join("probe");
    std::fs::write(&probe, [0u8; PAGE]).unwrap();
    let opened = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(&probe);
    if opened.is_err() {
        crate::test_env::skip("the scratch filesystem refuses O_DIRECT; set S3DLIO_TEST_DIR");
        return None;
    }
    Some(dir)
}

fn store() -> ConfigurableFileSystemObjectStore {
    ConfigurableFileSystemObjectStore::with_direct_io()
}

/// A store whose whole-object GET goes through the range engine, in 1 MiB ranges.
fn range_engine_store() -> ConfigurableFileSystemObjectStore {
    ConfigurableFileSystemObjectStore::new(FileSystemConfig {
        enable_range_engine: true,
        range_engine: RangeEngineConfig {
            chunk_size: MIB,
            max_concurrent_ranges: 4,
            min_split_size: MIB as u64,
            ..RangeEngineConfig::default()
        },
        ..FileSystemConfig::direct_io()
    })
}

fn uri(path: &Path) -> String {
    format!("direct://{}", path.display())
}

fn errno_of(err: &anyhow::Error) -> Option<i32> {
    err.chain()
        .find_map(|e| e.downcast_ref::<std::io::Error>())
        .and_then(std::io::Error::raw_os_error)
}

/// The error keeps the errno and names the operation, the file and the cause.
fn check(err: anyhow::Error, errno: i32, operation: &str, path: &Path) {
    let text = format!("{err:#}");
    assert_eq!(errno_of(&err), Some(errno), "{text}");
    assert!(text.contains(operation), "no '{operation}' in: {text}");
    assert!(text.contains(&path.display().to_string()), "{text}");
    let cause = std::io::Error::from_raw_os_error(errno).to_string();
    assert!(text.contains(&cause), "no cause in: {text}");
    let counters = direct_io_counters();
    assert_eq!(
        (counters.put_fallbacks, counters.get_fallbacks),
        (0, 0),
        "{text}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_failed_put_returns_the_os_error_and_writes_nothing_buffered() {
    let Some(dir) = odirect_dir() else { return };
    let store = store();
    // Small (private buffer), large (pooled buffers), and large from an aligned source.
    let mut aligned = AlignedBuf::new_zeroed(2 * MIB, PAGE).unwrap();
    aligned.as_mut_slice().copy_from_slice(&pattern(2 * MIB));
    let payloads = [
        Bytes::from(pattern(100)),
        Bytes::from(pattern(40 * MIB + 5)).slice(1..),
        Bytes::from_owner(AlignedBytes {
            buf: aligned,
            start: 0,
            len: 2 * MIB,
        }),
    ];
    for (i, data) in payloads.iter().enumerate() {
        for errno in ERRNOS {
            for op in [Op::Open, Op::Write] {
                let path = dir.path().join(format!("put-{i}-{errno}-{op:?}"));
                // A write fault needs the file to exist to be matched to it.
                std::fs::write(&path, b"").unwrap();
                let fault = arm(&path, op, At::Any, Action::Fail(errno));
                let err = store
                    .put(&uri(&path), data.clone())
                    .await
                    .expect_err(&format!("put {i} {op:?} errno {errno}"));
                assert!(fault.hits() > 0);
                check(err, errno, "O_DIRECT write failed", &path);
                let left = std::fs::read(&path).unwrap();
                assert!(left != data.as_ref(), "the object was written anyway");
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_failed_get_or_get_range_returns_the_os_error() {
    let Some(dir) = odirect_dir() else { return };
    let store = store();
    let path = dir.path().join("get.bin");
    std::fs::write(&path, pattern(3 * MIB + 7)).unwrap();
    for errno in ERRNOS {
        for op in [Op::Open, Op::Read] {
            let fault = arm(&path, op, At::Any, Action::Fail(errno));
            let err = store.get(&uri(&path)).await.expect_err("get");
            check(err, errno, "O_DIRECT read failed", &path);
            for (offset, length) in [(0, None), (100, Some(5000)), (4096, Some(u64::MAX))] {
                let err = store
                    .get_range(&uri(&path), offset, length)
                    .await
                    .expect_err("get_range");
                check(err, errno, "O_DIRECT range read failed", &path);
            }
            assert!(fault.hits() > 0);
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_failed_range_engine_download_returns_the_os_error() {
    let Some(dir) = odirect_dir() else { return };
    let store = range_engine_store();
    let path = dir.path().join("engine.bin");
    let data = pattern(5 * MIB + 7);
    std::fs::write(&path, &data).unwrap();
    assert_eq!(store.get(&uri(&path)).await.unwrap().as_ref(), &data[..]);
    for errno in ERRNOS {
        // Every range fails; only one range in the middle fails.
        for (op, at) in [
            (Op::Open, At::Any),
            (Op::Read, At::Any),
            (Op::Read, At::From(2 * MIB as u64)),
        ] {
            let fault = arm(&path, op, at, Action::Fail(errno));
            let err = store.get(&uri(&path)).await.expect_err("range engine");
            assert!(fault.hits() > 0);
            check(err, errno, "O_DIRECT range read failed", &path);
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn a_failed_get_into_returns_the_os_error() {
    let Some(dir) = odirect_dir() else { return };
    let store = store();
    let len = CHUNK + 3 * MIB + 7;
    let path = dir.path().join("into.bin");
    std::fs::write(&path, pattern(len)).unwrap();
    let mut back = vec![0u8; len + 2 * PAGE];
    let aligned = back.as_ptr().align_offset(PAGE);
    for errno in ERRNOS {
        // At the open, at the first read, and in the middle of the file.
        for (op, at, what) in [
            (Op::Open, At::Any, "O_DIRECT open failed"),
            (Op::Read, At::Any, "O_DIRECT read failed"),
            (Op::Read, At::From(CHUNK as u64), "O_DIRECT read failed"),
        ] {
            for off in [aligned, aligned + 1] {
                let fault = arm(&path, op, at, Action::Fail(errno));
                let err = store
                    .get_into(
                        &uri(&path),
                        &mut back[off..off + len],
                        &ReceiveProgress::new(),
                    )
                    .await
                    .expect_err("get_into");
                assert!(fault.hits() > 0);
                check(err, errno, what, &path);
            }
        }
    }
}

/// The OS itself refusing, with nothing injected: a file and a directory without permission.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_transfer_the_os_refuses_is_an_error() {
    use std::os::unix::fs::PermissionsExt;
    let Some(dir) = odirect_dir() else { return };
    let locked = dir.path().join("locked");
    std::fs::create_dir(&locked).unwrap();
    let path = locked.join("f.bin");
    std::fs::write(&path, pattern(PAGE + 5)).unwrap();
    let mode = |p: &Path, m| {
        std::fs::set_permissions(p, std::fs::Permissions::from_mode(m)).unwrap();
    };
    mode(&path, 0o000);
    mode(&locked, 0o500);
    if std::fs::File::open(&path).is_ok() {
        mode(&locked, 0o700);
        crate::test_env::skip("running as root: permissions refuse nothing");
        return;
    }
    let store = store();
    let new = locked.join("new.bin");
    let put = store.put(&uri(&new), Bytes::from(pattern(100))).await;
    let get = store.get(&uri(&path)).await;
    let range = store.get_range(&uri(&path), 1, Some(100)).await;
    let mut dst = vec![0u8; PAGE + 5];
    let into = store
        .get_into(&uri(&path), &mut dst, &ReceiveProgress::new())
        .await;
    mode(&locked, 0o700);
    check(
        put.unwrap_err(),
        libc::EACCES,
        "O_DIRECT write failed",
        &new,
    );
    check(
        get.unwrap_err(),
        libc::EACCES,
        "O_DIRECT read failed",
        &path,
    );
    check(
        range.unwrap_err(),
        libc::EACCES,
        "O_DIRECT range read failed",
        &path,
    );
    check(
        into.unwrap_err(),
        libc::EACCES,
        "O_DIRECT open failed",
        &path,
    );
}

/// `get_range` on `direct://` answers as `file://` does, for every offset and length around the
/// end of the file and up to `u64::MAX`, with and without the buffer pool.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn get_range_matches_file_uri_at_every_edge() {
    let Some(dir) = odirect_dir() else { return };
    let file = FileSystemObjectStore::new();
    let pooled = store();
    let unpooled = ConfigurableFileSystemObjectStore::new(FileSystemConfig {
        buffer_pool: None,
        ..FileSystemConfig::direct_io()
    });
    // A pool whose buffers are smaller than the larger ranges.
    let small_pool = ConfigurableFileSystemObjectStore::new(FileSystemConfig {
        buffer_pool: Some(
            BufferPoolConfig {
                capacity: 2,
                buffer_size: 64 * 1024,
                alignment: PAGE,
            }
            .build()
            .unwrap(),
        ),
        ..FileSystemConfig::direct_io()
    });
    for size in [0usize, 1, 4095, 4096, 4097, 3 * MIB + 77] {
        let path = dir.path().join(format!("parity-{size}"));
        std::fs::write(&path, pattern(size)).unwrap();
        let s = size as u64;
        let offsets = [
            0,
            1,
            100,
            4095,
            4096,
            4097,
            s.saturating_sub(1),
            s,
            s + 1,
            s + (1 << 30),
            u64::MAX - 1,
            u64::MAX,
        ];
        let lengths = [
            None,
            Some(0),
            Some(1),
            Some(4096),
            Some(s),
            Some(s + 1),
            Some(1 << 40),
            Some(u64::MAX - 1),
            Some(u64::MAX),
        ];
        for offset in offsets {
            for length in lengths {
                let want = file
                    .get_range(&format!("file://{}", path.display()), offset, length)
                    .await
                    .unwrap_or_else(|e| panic!("file {size} {offset} {length:?}: {e:#}"));
                for (name, direct) in [
                    ("pooled", &pooled),
                    ("unpooled", &unpooled),
                    ("small pool", &small_pool),
                ] {
                    let got = direct
                        .get_range(&uri(&path), offset, length)
                        .await
                        .unwrap_or_else(|e| panic!("{name} {size} {offset} {length:?}: {e:#}"));
                    assert!(
                        got == want,
                        "{name} {size} {offset} {length:?}: {} != {}",
                        got.len(),
                        want.len()
                    );
                }
            }
        }
    }
    let missing = dir.path().join("missing");
    let file_err = file
        .get_range(&format!("file://{}", missing.display()), 0, None)
        .await
        .unwrap_err();
    let direct_err = pooled.get_range(&uri(&missing), 0, None).await.unwrap_err();
    assert_eq!(file_err.to_string(), direct_err.to_string());
    assert_eq!(direct_io_counters().get_fallbacks, 0);
}

/// A file that shrinks while it is read is an error; one that grows gives the bytes it had.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_file_that_changes_size_mid_read_never_gives_wrong_bytes() {
    let Some(dir) = odirect_dir() else { return };
    let path = dir.path().join("changes.bin");
    let len = 3 * MIB + 9;
    let data = pattern(len);
    let store = store();
    let write = || std::fs::write(&path, &data).unwrap();
    let mut back = vec![0u8; len + PAGE];
    let off = back.as_ptr().align_offset(PAGE);
    for new_len in [MIB as u64 + 3, 8 * MIB as u64] {
        let shrinks = new_len < len as u64;
        let fault = || arm(&path, Op::Read, At::Any, Action::SetLen(new_len));
        write();
        let got = {
            let _f = fault();
            store.get(&uri(&path)).await
        };
        assert_eq!(got.is_err(), shrinks, "get {new_len}");
        assert!(got.map_or(true, |b| b.as_ref() == &data[..]));
        write();
        let got = {
            let _f = fault();
            store.get_range(&uri(&path), 100, None).await
        };
        assert_eq!(got.is_err(), shrinks, "get_range {new_len}");
        assert!(got.map_or(true, |b| b.as_ref() == &data[100..]));
        write();
        let got = {
            let _f = fault();
            store
                .get_into(
                    &uri(&path),
                    &mut back[off..off + len],
                    &ReceiveProgress::new(),
                )
                .await
        };
        // `get_into` promises the whole file as it was: a change either way is an error.
        got.expect_err("get_into");
    }
}

/// A read that ends off a page boundary at the end of a file is never followed by another read:
/// its offset would be unaligned (the check in `pread_raw` refuses it).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_read_that_ends_unaligned_at_end_of_file_is_not_repeated() {
    let Some(dir) = odirect_dir() else { return };
    let path = dir.path().join("eof.bin");
    for len in [100usize, PAGE + 1, 3 * MIB + 5, CHUNK + 5, 40 * MIB + 3] {
        let data = pattern(len);
        std::fs::write(&path, &data).unwrap();
        for store in [store(), range_engine_store()] {
            assert!(store.get(&uri(&path)).await.expect("get").as_ref() == &data[..]);
            for (offset, length) in [(0u64, None), (18, Some(u64::MAX)), (41, Some(len as u64))] {
                let got = store
                    .get_range(&uri(&path), offset, length)
                    .await
                    .unwrap_or_else(|e| panic!("{len} {offset}: {e:#}"));
                assert!(got.as_ref() == &data[offset as usize..], "{len} {offset}");
            }
            let mut back = vec![0u8; len + 2 * PAGE];
            let aligned = back.as_ptr().align_offset(PAGE);
            for off in [aligned, aligned + 1] {
                store
                    .get_into(
                        &uri(&path),
                        &mut back[off..off + len],
                        &ReceiveProgress::new(),
                    )
                    .await
                    .unwrap_or_else(|e| panic!("get_into {len}: {e:#}"));
                assert!(back[off..off + len] == data[..]);
            }
        }
    }
}

/// A short read that stops off a page boundary in the middle of a file is an error, never short
/// data.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_short_read_in_the_middle_of_a_file_is_an_error() {
    let Some(dir) = odirect_dir() else { return };
    let path = dir.path().join("short.bin");
    let len = 3 * MIB;
    std::fs::write(&path, pattern(len)).unwrap();
    let store = store();
    const SHORT: usize = 1000;
    let fault = || arm(&path, Op::Read, At::Any, Action::Cap(SHORT));
    // The object may be read in ranges at the same time, and any of them may be the first.
    let stopped = |err: anyhow::Error| {
        let text = format!("{err:#}");
        let expected =
            (0..len / MIB).map(|mib| format!("stopped at byte {} of", mib * MIB + SHORT));
        assert!(expected.into_iter().any(|e| text.contains(&e)), "{text}");
    };

    {
        let _f = fault();
        stopped(store.get(&uri(&path)).await.expect_err("get"));
    }
    {
        let _f = fault();
        stopped(
            store
                .get_range(&uri(&path), 0, None)
                .await
                .expect_err("range"),
        );
    }
    {
        let mut back = vec![0u8; len + PAGE];
        let off = back.as_ptr().align_offset(PAGE);
        let _f = fault();
        let got = store
            .get_into(
                &uri(&path),
                &mut back[off..off + len],
                &ReceiveProgress::new(),
            )
            .await;
        stopped(got.expect_err("get_into"));
    }
    {
        let _f = fault();
        stopped(
            range_engine_store()
                .get(&uri(&path))
                .await
                .expect_err("engine"),
        );
    }
}

/// The three things every direct call must have on a page boundary: each one alone is caught.
#[test]
fn the_alignment_check_catches_address_length_and_offset() {
    let page = crate::memory::page_size();
    assert!(check_direct_alignment(4 * page, page, 0).is_ok());
    for (addr, len, offset, what) in [
        (4 * page + 8, page, 0, "address"),
        (4 * page, page - 1, 0, "length"),
        (4 * page, page, 512, "offset"),
    ] {
        let err = check_direct_alignment(addr, len, offset).expect_err(what);
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput, "{what}");
        let text = err.to_string();
        for value in [
            format!("{addr:#x}"),
            format!("length {len}"),
            format!("offset {offset}"),
        ] {
            assert!(text.contains(&value), "{what}: no {value} in {text}");
        }
    }
}

/// `pread_raw` and `write_all_at` do not send a call the check refuses. The file is opened
/// WITHOUT O_DIRECT, so the kernel would accept each of them: nothing may reach it.
#[test]
fn an_unaligned_direct_call_is_not_sent() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("f");
    std::fs::write(&path, vec![7u8; 4 * crate::memory::page_size()]).unwrap();
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    let page = crate::memory::page_size();
    let mut buf = AlignedBuf::new_zeroed(2 * page, page).unwrap();
    for (skew, len, offset) in [(8, page, 0), (0, page - 1, 0), (0, page, 1)] {
        let ptr = crate::direct_bounce::SendPtr(unsafe { buf.as_mut_ptr().add(skew) });
        let read = pread_raw(&file, ptr, len, offset as u64);
        assert_eq!(read.unwrap_err().kind(), std::io::ErrorKind::InvalidInput);
        let write = write_all_at(&file, &buf.as_mut_slice()[skew..skew + len], offset as u64);
        assert_eq!(write.unwrap_err().kind(), std::io::ErrorKind::InvalidInput);
    }
    assert!(std::fs::read(&path).unwrap().iter().all(|b| *b == 7));
}

/// Alignments below a page in the configuration: every transfer still works, and passes the check.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_configured_alignment_below_a_page_still_sends_whole_pages() {
    let Some(dir) = odirect_dir() else { return };
    let len = 3 * MIB + 5;
    let data = pattern(len);
    for alignment in [0, 1, 512] {
        let store = ConfigurableFileSystemObjectStore::new(FileSystemConfig {
            direct_io: true,
            alignment,
            // A pool whose buffers are aligned to less than a page.
            buffer_pool: Some(
                BufferPoolConfig {
                    capacity: 2,
                    buffer_size: 64 * 1024,
                    alignment: 512,
                }
                .build()
                .unwrap(),
            ),
            ..FileSystemConfig::default()
        });
        let path = dir.path().join(format!("low-{alignment}"));
        store
            .put(&uri(&path), Bytes::from(data.clone()).slice(1..))
            .await
            .expect("put");
        let want = &data[1..];
        assert!(store.get(&uri(&path)).await.expect("get").as_ref() == want);
        for _ in 0..4 {
            let got = store
                .get_range(&uri(&path), 513, Some(5000))
                .await
                .expect("range");
            assert!(got.as_ref() == &want[513..5513]);
        }
        let mut dst = vec![0u8; want.len()];
        store
            .get_into(&uri(&path), &mut dst, &ReceiveProgress::new())
            .await
            .expect("get_into");
        assert!(dst == want);
        let streamed = dir.path().join(format!("streamed-{alignment}"));
        let mut writer = store.get_writer(&uri(&streamed)).await.expect("writer");
        writer.write_chunk(&data[..1000]).await.expect("chunk");
        writer.write_chunk(&data[1000..]).await.expect("chunk");
        writer.finalize().await.expect("finalize");
        assert!(std::fs::read(&streamed).unwrap() == data);
    }
}

/// `test_direct_io_support` says yes where an aligned O_DIRECT write works (callers depend on it
/// now that nothing falls back), also when many run at once, and leaves no file behind and no
/// file of the caller's touched.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_o_direct_probe_answers_yes_where_o_direct_works() {
    let Some(dir) = odirect_dir() else { return };
    // The fixed name the probe used to write (and then remove).
    let callers = dir.path().join(".test_direct_io");
    std::fs::write(&callers, b"mine").unwrap();

    let probes: Vec<_> = (0..64)
        .map(|_| {
            let dir = dir.path().to_path_buf();
            tokio::spawn(async move {
                ConfigurableFileSystemObjectStore::test_direct_io_support(&dir).await
            })
        })
        .collect();
    let mut refused = 0;
    for probe in probes {
        refused += usize::from(!probe.await.unwrap());
    }
    assert_eq!(refused, 0, "of 64 probes on a directory that does O_DIRECT");

    assert_eq!(std::fs::read(&callers).unwrap(), b"mine");
    let mut left: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    left.sort();
    assert_eq!(left, [".test_direct_io", "probe"]);
}

/// A full disk is a normal event. A direct write that comes back short off a page boundary goes
/// on from the page before, so the caller gets the kernel's ENOSPC, or a complete object.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_short_write_goes_on_from_a_page_boundary() {
    let Some(dir) = odirect_dir() else { return };
    let store = store();
    let path = dir.path().join("short-write.bin");
    let stop = 4 * PAGE;
    let short = || arm(&path, Op::Write, At::Any, Action::Cap(stop + 512));
    let full = || {
        arm(
            &path,
            Op::Write,
            At::From(stop as u64),
            Action::Fail(libc::ENOSPC),
        )
    };
    let mut aligned = AlignedBuf::new_zeroed(2 * MIB, PAGE).unwrap();
    aligned.as_mut_slice().copy_from_slice(&pattern(2 * MIB));
    // Private bounce buffer, pooled buffers, straight from an aligned source.
    let payloads = [
        Bytes::from(pattern(60 * 1024 + 7)),
        Bytes::from(pattern(3 * MIB + 7)).slice(1..),
        Bytes::from_owner(AlignedBytes {
            buf: aligned,
            start: 0,
            len: 2 * MIB,
        }),
    ];
    for (i, data) in payloads.iter().enumerate() {
        std::fs::write(&path, b"").unwrap();
        {
            let (_s, f) = (short(), full());
            let err = store
                .put(&uri(&path), data.clone())
                .await
                .expect_err("full");
            assert!(f.hits() > 0, "{i}: not resumed");
            check(err, libc::ENOSPC, "O_DIRECT write failed", &path);
        }
        let _s = short();
        store
            .put(&uri(&path), data.clone())
            .await
            .expect("complete");
        assert!(std::fs::read(&path).unwrap() == data.as_ref(), "{i}");
    }

    // The streaming writer, through its staging buffer and straight from the caller.
    let data = pattern(3 * MIB + 7);
    for full_disk in [true, false] {
        let mut writer = store.get_writer(&uri(&path)).await.unwrap();
        let _s = short();
        let _f = full_disk.then(full);
        let mut written = writer.write_chunk(&data[..1000]).await;
        if written.is_ok() {
            written = writer.write_chunk(&data[1000..]).await;
        }
        if written.is_ok() {
            written = writer.finalize().await;
        }
        match written {
            Err(e) => {
                assert!(full_disk, "{e:#}");
                assert_eq!(errno_of(&e), Some(libc::ENOSPC), "{e:#}");
            }
            Ok(()) => {
                assert!(!full_disk);
                assert!(std::fs::read(&path).unwrap() == data);
            }
        }
    }
}

/// A write that keeps stopping inside the same page is an error, not a loop.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_write_that_makes_no_progress_is_an_error() {
    let Some(dir) = odirect_dir() else { return };
    let path = dir.path().join("stuck.bin");
    std::fs::write(&path, b"").unwrap();
    let fault = arm(&path, Op::Write, At::Any, Action::CapEvery(512));
    let err = tokio::time::timeout(
        std::time::Duration::from_secs(20),
        store().put(&uri(&path), Bytes::from(pattern(MIB))),
    )
    .await
    .expect("no loop")
    .expect_err("no progress");
    assert!(format!("{err:#}").contains("no progress"), "{err:#}");
    assert_eq!(fault.hits(), 2, "tried once more, then gave up");
}

/// Every result starts on a page, buffered reads included (#312).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_result_starts_on_a_page() {
    let Some(dir) = odirect_dir() else { return };
    let path = dir.path().join("aligned.bin");
    // Small enough for the allocator to give unaligned memory unless a page is asked for.
    let data = pattern(3 * PAGE + 100);
    std::fs::write(&path, &data).unwrap();
    let buffered = ConfigurableFileSystemObjectStore::new(FileSystemConfig::default());
    let opted_out = ConfigurableFileSystemObjectStore::new(FileSystemConfig {
        min_io_size: MIB,
        ..FileSystemConfig::direct_io()
    });
    let check = |got: Bytes, want: &[u8], what: &str| {
        assert!(got == want, "{what}");
        assert!(crate::memory::is_page_aligned(&got), "{what}");
    };
    let file = format!("file://{}", path.display());
    // Several times over: an allocator may happen to start one buffer on a page.
    let mut kept = Vec::new();
    for _ in 0..8 {
        for (name, store, uri) in [
            ("buffered", &buffered, &file),
            ("opted out", &opted_out, &uri(&path)),
            ("direct", &store(), &uri(&path)),
        ] {
            let whole = store.get(uri).await.unwrap();
            kept.push(whole.clone());
            check(whole, &data, name);
            let tail = store.get_range(uri, 0, None).await.unwrap();
            kept.push(tail.clone());
            check(tail, &data, name);
        }
        let part = buffered
            .get_range(&file, PAGE as u64, Some(100))
            .await
            .unwrap();
        kept.push(part.clone());
        check(part, &data[PAGE..PAGE + 100], "buffered range");
    }
}

/// The range engine reads into the object it returns; only a last partial page goes through a
/// block of its own.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_range_engine_reads_straight_into_the_result() {
    let Some(dir) = odirect_dir() else { return };
    let path = dir.path().join("engine.bin");
    let data = pattern(5 * MIB + 7);
    std::fs::write(&path, &data).unwrap();
    let mut config = FileSystemConfig::direct_io();
    config.enable_range_engine = true;
    config.range_engine.min_split_size = MIB as u64;
    // Not a multiple of the page: the store makes it one.
    config.range_engine.chunk_size = MIB + 100;
    let store = ConfigurableFileSystemObjectStore::new(config);
    let watch = arm(&path, Op::Read, At::Any, Action::Watch);
    let got = store.get(&uri(&path)).await.unwrap();
    assert!(got == data);
    let calls = watch.calls();
    assert!(calls.len() >= 5, "{} reads", calls.len());
    let base = got.as_ptr() as usize;
    let (into_result, elsewhere): (Vec<&Call>, Vec<&Call>) = calls
        .iter()
        .partition(|c| c.addr >= base && c.addr + c.len <= base + got.len());
    assert!(
        into_result
            .iter()
            .all(|c| c.addr - base == c.offset as usize),
        "each read goes to its own place in the result"
    );
    assert_eq!(elsewhere.len(), 1, "one tail block: {elsewhere:?}");
    assert_eq!(elsewhere[0].len, PAGE);
}

/// A range read returns the buffer the kernel wrote, also on a store that has a buffer pool.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_range_read_returns_the_buffer_it_read_into() {
    let Some(dir) = odirect_dir() else { return };
    let path = dir.path().join("range.bin");
    let data = pattern(3 * MIB);
    std::fs::write(&path, &data).unwrap();
    let store = store();
    assert!(store.config.buffer_pool.is_some(), "the store has a pool");
    for skew in [0, 1] {
        let watch = arm(&path, Op::Read, At::Any, Action::Watch);
        let offset = PAGE + skew;
        let got = store
            .get_range(&uri(&path), offset as u64, Some(MIB as u64))
            .await
            .unwrap();
        assert!(got == data[offset..offset + MIB]);
        let calls = watch.calls();
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert_eq!(got.as_ptr() as usize, calls[0].addr + skew, "no copy");
    }
}
