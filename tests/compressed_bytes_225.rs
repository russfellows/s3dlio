// tests/compressed_bytes_225.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>
//
// #225: `compressed_bytes` is the number of compressed bytes actually stored.
//
// * file:// and direct:// writers: close the frame, read `compressed_bytes()` through the trait
//   object exactly as the Python `finalize()` does, finalize, and compare with the size of the
//   file on disk (direct:// used to report only the last block, the file:// writer reported 0
//   until it was consumed by `finalize`).
// * S3 (and Azure/GCS, see the unit tests in src/object_store.rs) buffered writers used to
//   report the UNCOMPRESSED size: compare with the length of the same zstd stream produced
//   independently.

#[path = "common/odirect.rs"]
mod odirect;

use s3dlio::file_store::FileSystemWriter;
use s3dlio::file_store_direct::{DirectIOWriter, FileSystemConfig};
use s3dlio::object_store::{CompressionConfig, ObjectWriter, S3BufferedWriter};
use std::io::Write;

/// Compressible, but not trivially: text-like runs mixed with pseudo-random bytes.
fn payload(len: usize) -> Vec<u8> {
    let mut x: u32 = 0x1234_5678;
    (0..len)
        .map(|i| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            if (i / 4096) % 3 == 1 {
                (x >> 24) as u8 // noise
            } else {
                b"abcdefgh"[(i / 7) % 8] // runs
            }
        })
        .collect()
}

/// Uneven chunk lengths, none a multiple of a page.
fn chunks(data: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut at = 0;
    let mut step = 1000;
    while at < data.len() {
        let n = step.min(data.len() - at);
        out.push(&data[at..at + n]);
        at += n;
        step = step * 3 + 17;
        if step > 700_000 {
            step = 1001;
        }
    }
    out
}

/// The stats a Python `finalize()` snapshots, taken the way it takes them.
async fn finish_and_report(mut w: Box<dyn ObjectWriter>) -> (u64, u64) {
    w.finish_compression().expect("finish_compression");
    let (written, compressed) = (w.bytes_written(), w.compressed_bytes());
    w.finalize().await.expect("finalize");
    (written, compressed)
}

fn check(path: &std::path::Path, data: &[u8], written: u64, compressed: u64, what: &str) {
    let stored = std::fs::metadata(path).unwrap().len();
    assert_eq!(written, data.len() as u64, "{what}: uncompressed bytes");
    assert_eq!(
        compressed, stored,
        "{what}: compressed_bytes must be the size stored on disk"
    );
    assert!(compressed < written / 2, "{what}: the data does compress");
    let plain = zstd::decode_all(std::fs::File::open(path).unwrap()).unwrap();
    assert!(
        plain == data,
        "{what}: the stored stream decodes to the input"
    );
}

#[tokio::test]
async fn file_writer_reports_the_stored_size() {
    let dir = tempfile::tempdir().unwrap();
    for len in [100usize, 6 * 1024 * 1024 + 123] {
        let data = payload(len);
        let path = dir.path().join(format!("f-{len}"));
        let mut w =
            FileSystemWriter::new_with_compression(path.clone(), CompressionConfig::zstd_default())
                .await
                .unwrap();
        for c in chunks(&data) {
            w.write_chunk(c).await.unwrap();
        }
        let (written, compressed) = finish_and_report(Box::new(w)).await;
        check(
            &dir.path().join(format!("f-{len}.zst")),
            &data,
            written,
            compressed,
            "file://",
        );
    }
}

#[tokio::test]
async fn direct_writer_reports_the_stored_size() {
    let Some(tmp) = odirect::odirect_scratch_dir("compressed-bytes-225-") else {
        return;
    };
    for len in [100usize, 6 * 1024 * 1024 + 123] {
        let data = payload(len);
        let path = tmp.path().join(format!("d-{len}"));
        let mut w = DirectIOWriter::new_with_compression(
            path.clone(),
            FileSystemConfig::direct_io(),
            CompressionConfig::zstd_default(),
        )
        .await
        .unwrap();
        for c in chunks(&data) {
            w.write_chunk(c).await.unwrap();
        }
        let (written, compressed) = finish_and_report(Box::new(w)).await;
        check(
            &tmp.path().join(format!("d-{len}.zst")),
            &data,
            written,
            compressed,
            "direct://",
        );
    }
}

#[tokio::test]
async fn buffered_writer_reports_the_compressed_size_not_the_plain_size() {
    for len in [100usize, 6 * 1024 * 1024 + 123] {
        let data = payload(len);
        let mut w = S3BufferedWriter::new_with_compression(
            "s3://bucket/key".to_string(),
            CompressionConfig::zstd_default(),
        );
        // The same zstd stream, produced independently with the same level and chunking.
        let mut oracle = zstd::Encoder::new(Vec::new(), 3).unwrap();
        for c in chunks(&data) {
            w.write_chunk(c).await.unwrap();
            oracle.write_all(c).unwrap();
        }
        let expected = oracle.finish().unwrap().len() as u64;
        w.finish_compression().unwrap();
        assert_eq!(
            w.compressed_bytes(),
            expected,
            "S3 writer ({len} bytes): compressed_bytes is the stored stream length"
        );
        assert!(w.compressed_bytes() < w.bytes_written() / 2);
        // Closing the frame twice, or finalizing afterwards, changes nothing.
        w.finish_compression().unwrap();
        assert_eq!(w.compressed_bytes(), expected);
        // No more data may follow a closed frame (it would be stored uncompressed inside it).
        assert!(w.write_chunk(b"late").await.is_err());
    }
}

/// With compression off every writer reports the plain size: while the stream is open, after
/// `finish_compression()` (a no-op) and as the file's size once finalized. S3 here; Azure and GCS
/// in the unit tests of src/object_store.rs (they need their feature flags).
#[tokio::test]
async fn without_compression_the_stored_size_is_the_plain_size() {
    let data = payload(3901);

    let mut w = S3BufferedWriter::new("s3://bucket/key".to_string());
    w.write_chunk(&data).await.unwrap();
    assert_eq!(w.compressed_bytes(), 3901);
    w.finish_compression().unwrap();
    assert_eq!(w.compressed_bytes(), 3901);
    assert_eq!(w.bytes_written(), 3901);

    // file:// (through the trait object, as the Python finalize() reads it).
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("plain-file");
    let mut w = FileSystemWriter::new_with_compression(path.clone(), CompressionConfig::None)
        .await
        .unwrap();
    w.write_chunk(&data).await.unwrap();
    let (written, compressed) = finish_and_report(Box::new(w)).await;
    assert_eq!((written, compressed), (3901, 3901), "file://");
    assert_eq!(std::fs::metadata(&path).unwrap().len(), 3901);

    // direct://
    if let Some(tmp) = odirect::odirect_scratch_dir("compressed-bytes-225-plain-") {
        let path = tmp.path().join("plain-direct");
        let mut w = DirectIOWriter::new(path.clone(), FileSystemConfig::direct_io())
            .await
            .unwrap();
        w.write_chunk(&data).await.unwrap();
        let (written, compressed) = finish_and_report(Box::new(w)).await;
        assert_eq!((written, compressed), (3901, 3901), "direct://");
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 3901);
    }
}
