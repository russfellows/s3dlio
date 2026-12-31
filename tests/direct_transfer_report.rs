// tests/direct_transfer_report.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>
//
// What a `direct://` transfer says afterwards: whether it copied because the caller's memory did
// not start on a page (`put_with_report`, `ReceiveProgress`), and the process-wide totals.

#![cfg(unix)]

#[path = "common/odirect.rs"]
mod odirect;

use bytes::Bytes;
use s3dlio::file_store_direct::{
    direct_transfer_counters, ConfigurableFileSystemObjectStore, FileSystemConfig,
};
use s3dlio::memory::{page_size, AlignedBuf, PageAligned, UnalignedPolicy};
use s3dlio::multi_endpoint::{LoadBalanceStrategy, MultiEndpointStore};
use s3dlio::object_store::{store_for_uri, ObjectStore};
use s3dlio::object_store_logger::LoggedObjectStore;
use s3dlio::receive_progress::ReceiveProgress;
use std::sync::Arc;

const LEN: usize = (1 << 20) + 7;

fn memory(skew: usize) -> AlignedBuf {
    let mut buf = AlignedBuf::new_zeroed(LEN + skew, page_size()).unwrap();
    buf.as_mut_slice()[skew..].fill(9);
    buf
}

fn bytes(skew: usize) -> Bytes {
    Bytes::from(PageAligned::try_from(memory(skew)).unwrap()).slice(skew..)
}

async fn report_of(
    store: &dyn ObjectStore,
    uri: &str,
    skew: usize,
) -> (Option<bool>, Option<bool>) {
    let put = store.put_with_report(uri, bytes(skew)).await.expect("put");
    assert!(std::fs::read(&uri[uri.find("://").unwrap() + 3..]).unwrap() == [9u8; LEN]);
    let mut dst = memory(skew);
    let progress = ReceiveProgress::new();
    assert_eq!(progress.copied_because_unaligned(), None);
    store
        .get_into(uri, &mut dst.as_mut_slice()[skew..], &progress)
        .await
        .expect("get_into");
    (
        put.copied_because_unaligned,
        progress.copied_because_unaligned(),
    )
}

// One test: the totals are process-wide.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_direct_transfer_says_whether_unaligned_memory_cost_a_copy() {
    let Some(dir) = odirect::odirect_scratch_dir("transfer-report-") else {
        return;
    };
    let path = dir.path().join("o");
    let direct = format!("direct://{}", path.display());
    let plain = store_for_uri(&direct).unwrap();
    let logger =
        s3dlio::s3_logger::Logger::new(dir.path().join("ops.tsv.zst").to_str().unwrap()).unwrap();
    let logged = LoggedObjectStore::new(Arc::from(store_for_uri(&direct).unwrap()), logger);
    let multi = MultiEndpointStore::new(
        vec![format!("direct://{}", dir.path().display())],
        LoadBalanceStrategy::RoundRobin,
        None,
    )
    .unwrap();

    let before = direct_transfer_counters();
    for (name, store) in [
        ("plain", plain.as_ref()),
        ("logged", &logged as &dyn ObjectStore),
    ] {
        assert_eq!(
            report_of(store, &direct, 0).await,
            (Some(false), Some(false)),
            "{name}"
        );
        assert_eq!(
            report_of(store, &direct, 1).await,
            (Some(true), Some(true)),
            "{name}"
        );
    }
    // `MultiEndpointStore` has no `get_into`: only its PUT reports.
    for (skew, copied) in [(0, false), (1, true)] {
        let report = multi
            .put_with_report(&direct, bytes(skew))
            .await
            .expect("put");
        assert_eq!(report.copied_because_unaligned, Some(copied));
    }
    let after = direct_transfer_counters();
    assert_eq!(after.transfers - before.transfers, 10);
    assert_eq!(
        after.copied_because_unaligned - before.copied_because_unaligned,
        5
    );

    // An opted-out (buffered) size copies nothing for alignment; a refused or failed transfer is
    // not counted.
    let buffered_small = ConfigurableFileSystemObjectStore::new(FileSystemConfig {
        min_io_size: 2 * LEN,
        ..FileSystemConfig::direct_io()
    });
    assert_eq!(
        report_of(&buffered_small, &direct, 1).await,
        (Some(false), Some(false))
    );
    let strict = ConfigurableFileSystemObjectStore::new(FileSystemConfig {
        unaligned_buffers: UnalignedPolicy::Error,
        ..FileSystemConfig::direct_io()
    });
    let counted = direct_transfer_counters();
    strict.put(&direct, bytes(1)).await.expect_err("refused");
    plain
        .put("direct:///proc/no/such/dir", bytes(0))
        .await
        .expect_err("failed");
    assert_eq!(direct_transfer_counters(), counted);

    // A store with no such rule does not know.
    let file = format!("file://{}", path.display());
    let other = store_for_uri(&file).unwrap();
    assert_eq!(report_of(other.as_ref(), &file, 1).await, (None, None));
}
