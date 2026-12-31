// tests/direct_unaligned_policy.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>
//
// S3DLIO_DIRECT_IO_UNALIGNED / FileSystemConfig::unaligned_buffers: what `direct://` does with a
// caller's memory that does not start on a page, given to `put` or `get_into`.

#![cfg(unix)]

#[path = "common/odirect.rs"]
mod odirect;

use bytes::Bytes;
use s3dlio::file_store_direct::{ConfigurableFileSystemObjectStore, FileSystemConfig};
use s3dlio::memory::{page_size, AlignedBuf, PageAligned, UnalignedBuffer, UnalignedPolicy};
use s3dlio::object_store::ObjectStore;
use s3dlio::receive_progress::ReceiveProgress;

/// Below, at and above the size the bounce path treats as small, and one with a partial page.
const SIZES: [usize; 4] = [100, 4096, 3 << 20, (3 << 20) + 7];

fn pattern(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i % 251) as u8).collect()
}

/// Memory that starts `skew` bytes past a page, holding the pattern from that point.
fn memory(len: usize, skew: usize) -> AlignedBuf {
    let mut buf = AlignedBuf::new_zeroed(len + skew, page_size()).unwrap();
    buf.as_mut_slice()[skew..].copy_from_slice(&pattern(len));
    buf
}

fn bytes(len: usize, skew: usize) -> Bytes {
    Bytes::from(PageAligned::try_from(memory(len, skew)).unwrap()).slice(skew..)
}

fn store(policy: UnalignedPolicy) -> ConfigurableFileSystemObjectStore {
    ConfigurableFileSystemObjectStore::new(FileSystemConfig {
        unaligned_buffers: policy,
        ..FileSystemConfig::direct_io()
    })
}

fn refused(err: anyhow::Error, what: &str, len: usize) {
    let e = err
        .downcast_ref::<UnalignedBuffer>()
        .unwrap_or_else(|| panic!("not UnalignedBuffer: {err:#}"));
    assert_eq!((e.what, e.offset, e.len), (what, 1, len), "{e}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn error_refuses_an_unaligned_source_and_leaves_the_object() {
    let Some(dir) = odirect::odirect_scratch_dir("unaligned-put-") else {
        return;
    };
    let kept = dir.path().join("kept");
    std::fs::write(&kept, b"the old object").unwrap();
    let new = dir.path().join("new");
    let store = store(UnalignedPolicy::Error);
    for len in SIZES {
        for path in [&kept, &new] {
            let uri = format!("direct://{}", path.display());
            refused(
                store.put(&uri, bytes(len, 1)).await.expect_err("put"),
                "put",
                len,
            );
            refused(
                store
                    .put_multipart(&uri, bytes(len, 1), None)
                    .await
                    .expect_err("multipart"),
                "put",
                len,
            );
        }
    }
    assert_eq!(std::fs::read(&kept).unwrap(), b"the old object");
    assert!(!new.exists());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn error_refuses_an_unaligned_destination_and_leaves_it() {
    let Some(dir) = odirect::odirect_scratch_dir("unaligned-get-") else {
        return;
    };
    let store = store(UnalignedPolicy::Error);
    for len in SIZES {
        let path = dir.path().join(format!("o{len}"));
        std::fs::write(&path, pattern(len)).unwrap();
        let uri = format!("direct://{}", path.display());
        let mut dst = AlignedBuf::new_zeroed(len + 1, page_size()).unwrap();
        let progress = ReceiveProgress::new();
        let err = store
            .get_into(&uri, &mut dst.as_mut_slice()[1..], &progress)
            .await
            .expect_err("get_into");
        refused(err, "get_into", len);
        assert!(
            dst.as_slice().iter().all(|&b| b == 0),
            "destination touched"
        );
        assert_eq!(progress.filled(), 0);
    }
}

/// An aligned start is enough: a partial last page is not "unaligned". And under `warn` (the
/// default) and `allow`, unaligned memory is transferred all the same.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn aligned_memory_always_and_unaligned_memory_unless_refused() {
    let Some(dir) = odirect::odirect_scratch_dir("unaligned-ok-") else {
        return;
    };
    let path = dir.path().join("o");
    let uri = format!("direct://{}", path.display());
    for (policy, skew) in [
        (UnalignedPolicy::Error, 0),
        (UnalignedPolicy::Warn, 1),
        (UnalignedPolicy::Allow, 1),
    ] {
        let store = store(policy);
        for len in SIZES.into_iter().chain([0]) {
            store.put(&uri, bytes(len, skew)).await.expect("put");
            assert!(std::fs::read(&path).unwrap() == pattern(len));
            let mut dst = AlignedBuf::new_zeroed(len + skew, page_size()).unwrap();
            let dst = &mut dst.as_mut_slice()[skew..];
            store
                .get_into(&uri, dst, &ReceiveProgress::new())
                .await
                .expect("get_into");
            assert!(dst == pattern(len));
        }
    }
}

#[test]
fn the_default_is_warn() {
    assert_eq!(UnalignedPolicy::default(), UnalignedPolicy::Warn);
}
