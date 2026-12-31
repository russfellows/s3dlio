// tests/direct_own_memory_policy.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>
//
// S3DLIO_DIRECT_IO_UNALIGNED is about the CALLER's memory: what s3dlio itself reads, generates or
// builds starts on a page, so under `error` it is never refused and it is never counted as an
// unaligned caller buffer. One test in a process of its own: it sets the environment before any
// store is made.

#![cfg(unix)]

#[path = "common/odirect.rs"]
mod odirect;

use s3dlio::checkpoint::{CheckpointConfig, CheckpointStore};
use s3dlio::config::{Config, ObjectType};
use s3dlio::{store_for_uri, ObjectStore};

async fn checkpoints(base: &str) {
    // A small shard (`put`) and one over the multipart threshold (`put_multipart`).
    for (name, len, threshold) in [("small", 10_000, 1 << 30), ("large", 100_000, 1)] {
        let config = CheckpointConfig {
            multipart_threshold: threshold,
            ..CheckpointConfig::default()
        };
        let store = CheckpointStore::open_with_config(&format!("{base}/{name}"), config).unwrap();
        let data = s3dlio::memory::page_copy(&vec![5u8; len]);
        store
            .save(1, 1, "test", data.clone(), None)
            .await
            .expect("save");
        assert_eq!(store.load_latest().await.expect("latest"), Some(data));
    }
}

async fn generated_objects(store: &dyn ObjectStore, base: &str) {
    #[allow(unused_mut)]
    let mut types = vec![ObjectType::Raw, ObjectType::Npz, ObjectType::TfRecord];
    #[cfg(feature = "hdf5")]
    types.push(ObjectType::Hdf5);
    for (n, object_type) in types.into_iter().enumerate() {
        for (elements, element_size) in [(1, 100), (7, 4096), (300, 1001)] {
            let config = Config::new_with_defaults(object_type, elements, element_size, 1, 1);
            let object = s3dlio::data_gen::generate_object(&config).unwrap();
            let uri = format!("{base}/gen{n}_{elements}");
            store
                .put(&uri, object.clone())
                .await
                .unwrap_or_else(|e| panic!("put {object_type:?} {elements}x{element_size}: {e}"));
            // What a store read back, put again (whole, and over itself).
            let read = store.get(&uri).await.unwrap();
            assert_eq!(read, object);
            store
                .put_multipart(&format!("{uri}.again"), read, None)
                .await
                .expect("put what was read");
        }
    }
    s3dlio::data_formats::parquet_gen::generate_and_write_parquet(
        &format!("{base}/p.parquet"),
        4,
        100,
        2,
    )
    .await
    .expect("parquet");
}

async fn copies(dir: &std::path::Path, base: &str) {
    let store = store_for_uri(&format!("{base}/x")).unwrap();
    std::fs::write(dir.join("from.bin"), vec![9u8; 70_000]).unwrap();
    let from = format!("file://{}/from.bin", dir.display());
    let file_store = store_for_uri(&from).unwrap();
    let read = file_store.get(&from).await.unwrap();
    store
        .put(&format!("{base}/across"), read)
        .await
        .expect("file -> direct");
    store
        .copy(&format!("{base}/across"), &format!("{base}/copied"))
        .await
        .expect("copy");
    for offset in [0, 4096, 100] {
        for (source, uri) in [
            (&file_store, from.clone()),
            (&store, from.replace("file://", "direct://")),
        ] {
            // A direct:// range that starts inside a page is a slice of the aligned read, with
            // no copy: it starts where the caller's offset puts it.
            if uri.starts_with("direct://") && offset % 4096 != 0 {
                continue;
            }
            let part = source.get_range(&uri, offset, Some(5000)).await.unwrap();
            store
                .put(&format!("{base}/part{offset}"), part)
                .await
                .unwrap_or_else(|e| panic!("range at {offset} of {uri}: {e}"));
        }
    }
}

fn cli(args: &[&str]) {
    let done = std::process::Command::new(env!("CARGO_BIN_EXE_s3-cli"))
        .args(args)
        .env("S3DLIO_DIRECT_IO_UNALIGNED", "error")
        .output()
        .unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&done.stdout),
        String::from_utf8_lossy(&done.stderr)
    );
    assert!(done.status.success(), "s3-cli {args:?}: {text}");
}

#[test]
fn s3dlios_own_memory_is_never_refused() {
    std::env::set_var("S3DLIO_DIRECT_IO_UNALIGNED", "error");
    let Some(dir) = odirect::odirect_scratch_dir("own-memory-") else {
        return;
    };
    let source = dir.path().join("source.bin");
    std::fs::write(&source, vec![3u8; 5000]).unwrap();
    let base = format!("direct://{}", dir.path().display());
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        s3dlio::generic_upload_files(&format!("{base}/up/"), &[&source], 1, None)
            .await
            .expect("upload");
        checkpoints(&format!("{base}/ck")).await;
        let store = store_for_uri(&format!("{base}/x")).unwrap();
        generated_objects(store.as_ref(), &base).await;
        copies(dir.path(), &base).await;
    });
    assert_eq!(
        std::fs::read(dir.path().join("up/source.bin"))
            .unwrap()
            .len(),
        5000
    );

    let source = source.to_str().unwrap();
    cli(&["upload", source, &format!("{base}/cli-up/")]);
    cli(&["cp", source, &format!("{base}/cli-cp/")]);
    for name in ["cli-up/source.bin", "cli-cp/source.bin"] {
        assert_eq!(
            std::fs::read(dir.path().join(name)).unwrap(),
            vec![3u8; 5000]
        );
    }

    let counters = s3dlio::file_store_direct::direct_transfer_counters();
    assert!(counters.transfers > 20, "{counters:?}");
    assert_eq!(counters.copied_because_unaligned, 0);
}
