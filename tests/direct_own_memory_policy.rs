// tests/direct_own_memory_policy.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>
//
// S3DLIO_DIRECT_IO_UNALIGNED is about the CALLER's memory: under `error`, what s3dlio itself
// puts on direct:// (checkpoint manifests and markers, uploaded files) is never refused.
// One test in a process of its own: it sets the environment before any store is made.

#![cfg(unix)]

#[path = "common/odirect.rs"]
mod odirect;

#[test]
fn s3dlios_own_puts_are_never_refused() {
    std::env::set_var("S3DLIO_DIRECT_IO_UNALIGNED", "error");
    let Some(dir) = odirect::odirect_scratch_dir("own-memory-") else {
        return;
    };
    let source = dir.path().join("source.bin");
    std::fs::write(&source, vec![3u8; 5000]).unwrap();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        let base = format!("direct://{}", dir.path().display());
        s3dlio::generic_upload_files(&format!("{base}/up/"), &[&source], 1, None)
            .await
            .expect("upload");
        assert_eq!(
            std::fs::read(dir.path().join("up/source.bin")).unwrap(),
            vec![3u8; 5000]
        );

        let checkpoints = s3dlio::checkpoint::CheckpointStore::open(&format!("{base}/ck")).unwrap();
        let data = s3dlio::memory::page_copy(&[5u8; 10_000]);
        checkpoints
            .save(1, 1, "test", data.clone(), None)
            .await
            .expect("save");
        assert_eq!(checkpoints.load_latest().await.unwrap(), Some(data));
    });
}
