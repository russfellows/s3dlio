// tests/direct_get_into_no_odirect_fs_295.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>
//
// Opt-in: `direct://` on a filesystem that REALLY refuses O_DIRECT (no test seam). Every
// transfer must fail with the OS error, and none may be done with buffered I/O instead (#318).
//
// Skipped unless S3DLIO_TEST_NO_ODIRECT_DIR names a writable directory whose filesystem refuses
// O_DIRECT. tmpfs accepts O_DIRECT since Linux 6.6, so use ramfs. Without root, in a private
// mount namespace (where the kernel allows user namespaces):
//
//   unshare -Urm sh -c 'mkdir -p /tmp/no-odirect && mount -t ramfs ramfs /tmp/no-odirect &&
//     S3DLIO_TEST_NO_ODIRECT_DIR=/tmp/no-odirect cargo test --test direct_get_into_no_odirect_fs_295'
//
// or with root: `sudo mount -t ramfs -o size=1g ramfs /mnt/no-odirect`, then `chown` it.
//
// When the variable is set but the directory ACCEPTS O_DIRECT the test FAILS: an opted-in run
// must not pass without exercising the refusal.

use bytes::Bytes;
use s3dlio::file_store_direct::{
    direct_io_counters, ConfigurableFileSystemObjectStore, FileSystemConfig,
};
use s3dlio::object_error::{object_error, ObjectErrorKind};
use s3dlio::object_store::{ObjectStore, ReceiveProgress};
use s3dlio::range_engine_generic::RangeEngineConfig;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

const MIB: usize = 1024 * 1024;
const PAGE: usize = 4096;
const FILL: u8 = 0xA5;

fn pattern(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| (i % 160) as u8 + ((i / 160) % 5) as u8)
        .collect()
}

/// The opted-in directory, or `None` (skip) when the variable is unset. Panics when the
/// directory accepts O_DIRECT.
fn refusing_dir() -> Option<tempfile::TempDir> {
    let Some(base) = std::env::var_os("S3DLIO_TEST_NO_ODIRECT_DIR").map(PathBuf::from) else {
        eprintln!(
            "SKIPPED: set S3DLIO_TEST_NO_ODIRECT_DIR to a directory whose filesystem refuses \
             O_DIRECT (for example a ramfs mount) to run this test"
        );
        return None;
    };
    let dir = tempfile::Builder::new()
        .prefix("no-odirect-295-")
        .tempdir_in(&base)
        .unwrap_or_else(|e| panic!("create a directory in {}: {e}", base.display()));
    let probe = dir.path().join("o_direct_probe");
    std::fs::write(&probe, [0u8; PAGE]).unwrap();
    let opened = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(&probe);
    std::fs::remove_file(&probe).unwrap();
    assert!(
        opened.is_err(),
        "S3DLIO_TEST_NO_ODIRECT_DIR={} accepts O_DIRECT, so this run would not exercise the \
         refusal; use a filesystem that refuses it (ramfs)",
        base.display()
    );
    Some(dir)
}

/// The refusal: EINVAL from the OS, with the operation and the path in the message.
fn refused(err: anyhow::Error, operation: &str, path: &Path) {
    let text = format!("{err:#}");
    let errno = err
        .chain()
        .find_map(|e| e.downcast_ref::<std::io::Error>())
        .and_then(std::io::Error::raw_os_error);
    assert_eq!(errno, Some(libc::EINVAL), "{text}");
    assert!(text.contains(operation), "no '{operation}' in: {text}");
    assert!(text.contains(&path.display().to_string()), "{text}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_filesystem_that_refuses_o_direct_fails_every_direct_transfer() {
    let Some(dir) = refusing_dir() else {
        return;
    };
    let dir = dir.path();
    let store = ConfigurableFileSystemObjectStore::with_direct_io();
    let engine = ConfigurableFileSystemObjectStore::new(FileSystemConfig {
        enable_range_engine: true,
        range_engine: RangeEngineConfig {
            chunk_size: MIB,
            min_split_size: MIB as u64,
            ..RangeEngineConfig::default()
        },
        ..FileSystemConfig::direct_io()
    });
    let before = direct_io_counters();

    for len in [1000, 4 * MIB, 40 * MIB + 7] {
        let data = pattern(len);

        // PUT. `O_CREAT` makes the file before the kernel refuses O_DIRECT: it is left empty.
        let new = dir.join(format!("put-{len}"));
        let uri = format!("direct://{}", new.display());
        let err = store.put(&uri, Bytes::from(data.clone())).await;
        refused(err.unwrap_err(), "O_DIRECT write failed", &new);
        let left = std::fs::metadata(&new).map_or(0, |m| m.len());
        assert_eq!(left, 0, "{len}: nothing was written");

        let path = dir.join(format!("get-{len}"));
        std::fs::write(&path, &data).unwrap();
        let uri = format!("direct://{}", path.display());
        let err = store.get(&uri).await.unwrap_err();
        refused(err, "O_DIRECT read failed", &path);
        let err = store.get_range(&uri, 1, Some(100)).await.unwrap_err();
        refused(err, "O_DIRECT range read failed", &path);
        if len >= MIB {
            let err = engine.get(&uri).await.unwrap_err();
            refused(err, "O_DIRECT range read failed", &path);
        }
        let mut dst = vec![FILL; len];
        let err = store
            .get_into(&uri, &mut dst, &ReceiveProgress::new())
            .await
            .unwrap_err();
        refused(err, "O_DIRECT open failed", &path);
        assert!(
            dst.iter().all(|b| *b == FILL),
            "{len}: the buffer was written"
        );
        let head = store
            .head(&uri)
            .await
            .unwrap()
            .expect("head of an existing file");
        assert_eq!(head.size, len as u64);
    }

    // The support probe says no here, and leaves nothing behind (`O_CREAT` makes its file before
    // the refusal).
    let empty = tempfile::tempdir_in(dir).unwrap();
    assert!(!ConfigurableFileSystemObjectStore::test_direct_io_support(empty.path()).await);
    assert_eq!(std::fs::read_dir(empty.path()).unwrap().count(), 0);

    let after = direct_io_counters();
    assert_eq!(before, after, "no transfer, and no fallback, was counted");

    // A missing file is still NotFound, and a file of another size a LengthMismatch.
    let mut dst = vec![FILL; 6000];
    let missing = format!("direct://{}", dir.join("missing").display());
    let err = store
        .get_into(&missing, &mut dst, &ReceiveProgress::new())
        .await
        .unwrap_err();
    assert_eq!(
        object_error(&err).map(|e| e.kind),
        Some(ObjectErrorKind::NotFound)
    );
    let short = dir.join("short");
    std::fs::write(&short, pattern(5000)).unwrap();
    let err = store
        .get_into(
            &format!("direct://{}", short.display()),
            &mut dst,
            &ReceiveProgress::new(),
        )
        .await
        .unwrap_err();
    assert_eq!(
        object_error(&err).map(|e| e.kind),
        Some(ObjectErrorKind::LengthMismatch {
            expected: 6000,
            actual: Some(5000)
        })
    );
}
