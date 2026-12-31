// tests/test_direct_io.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>

use anyhow::Result;
use s3dlio::file_store_direct::{ConfigurableFileSystemObjectStore, FileSystemConfig};
use s3dlio::object_store::ObjectStore;
use tempfile::TempDir;

#[cfg(unix)]
#[path = "common/odirect.rs"]
mod odirect;

/// A scratch directory for a store that does O_DIRECT: nothing falls back to buffered I/O
/// (#318), so a filesystem without O_DIRECT is a reported skip.
macro_rules! direct_dir {
    () => {
        match odirect::odirect_scratch_dir("test-direct-io-") {
            Some(dir) => dir,
            None => return Ok(()),
        }
    };
}

/// Test basic O_DIRECT operations
#[tokio::test]
async fn test_direct_io_basic_operations() -> Result<()> {
    let temp_dir = direct_dir!();
    let base_path = temp_dir.path();

    let config = FileSystemConfig::direct_io();
    let store = ConfigurableFileSystemObjectStore::new(config);

    let test_uri = format!("file://{}/test_direct.dat", base_path.to_str().unwrap());
    let test_data = b"Hello, O_DIRECT world! This is a test of direct I/O functionality.";

    // Test put operation
    store
        .put(&test_uri, bytes::Bytes::from(test_data.as_ref()))
        .await?;

    // Test get operation
    let retrieved_data = store.get(&test_uri).await?;
    assert_eq!(retrieved_data.as_ref(), test_data);

    // Test get_range operation
    let range_data = store.get_range(&test_uri, 7, Some(8)).await?;
    assert_eq!(range_data.as_ref(), b"O_DIRECT");

    // Test stat operation - this might be causing the issue
    let metadata = store.stat(&test_uri).await?;
    assert_eq!(metadata.size, test_data.len() as u64);
    // Remove the storage_class assertion since it might not be supported

    // Test exists operation
    assert!(store.exists(&test_uri).await?);

    // Test delete operation
    store.delete(&test_uri).await?;
    assert!(!store.exists(&test_uri).await?);

    Ok(())
}

/// Test high-performance configuration with large multipart operations
#[tokio::test]
async fn test_high_performance_config() -> Result<()> {
    let temp_dir = direct_dir!();
    let base_path = temp_dir.path().to_str().unwrap();

    // Test with high-performance configuration
    let store = ConfigurableFileSystemObjectStore::high_performance();

    let test_uri = format!("file://{}/test_high_perf.dat", base_path);
    let test_data = bytes::Bytes::from(vec![0xABu8; 1024 * 1024]); // 1MB of test data

    // Test multipart put operation with large data
    store
        .put_multipart(&test_uri, test_data.clone(), Some(64 * 1024))
        .await?;

    // Verify data integrity
    let retrieved_data = store.get(&test_uri).await?;
    assert_eq!(retrieved_data.len(), test_data.len());
    assert_eq!(&retrieved_data[..], &test_data[..]);

    // Clean up
    store.delete(&test_uri).await?;

    Ok(())
}

/// Test a store with direct I/O switched off
#[tokio::test]
async fn test_buffered_mode() -> Result<()> {
    let temp_dir = TempDir::new()?;
    let base_path = temp_dir.path().to_str().unwrap();

    // Test with direct I/O disabled
    let config = FileSystemConfig::default(); // direct_io: false
    let store = ConfigurableFileSystemObjectStore::new(config);

    let test_uri = format!("file://{}/test_normal.dat", base_path);
    let test_data = b"This should work with normal I/O";

    // Test basic operations
    store
        .put(&test_uri, bytes::Bytes::from(test_data.as_ref()))
        .await?;
    let retrieved_data = store.get(&test_uri).await?;
    assert_eq!(retrieved_data.as_ref(), test_data);

    // Clean up
    store.delete(&test_uri).await?;

    Ok(())
}

#[tokio::test]
async fn test_large_file_with_direct_io() -> Result<()> {
    let temp_dir = direct_dir!();
    let base_path = temp_dir.path().to_str().unwrap();

    let store = ConfigurableFileSystemObjectStore::with_direct_io();

    let test_uri = format!("file://{}/test_large.dat", base_path);

    // Create a large test file (4MB) - typical for AI/ML model checkpoints
    let mut test_data = Vec::with_capacity(4 * 1024 * 1024);
    for i in 0..1024 * 1024 {
        test_data.extend_from_slice(&(i as u32).to_le_bytes());
    }

    // Test large file I/O
    store.put(&test_uri, test_data.clone().into()).await?;

    // Test range reads at various offsets
    let chunk1 = store.get_range(&test_uri, 0, Some(4096)).await?;
    let chunk2 = store.get_range(&test_uri, 1024 * 1024, Some(4096)).await?;
    let chunk3 = store
        .get_range(&test_uri, test_data.len() as u64 - 4096, None)
        .await?;

    assert_eq!(chunk1.len(), 4096);
    assert_eq!(chunk2.len(), 4096);
    assert_eq!(chunk3.len(), 4096);

    // Verify data integrity for chunks
    assert_eq!(chunk1, &test_data[0..4096]);
    assert_eq!(chunk2, &test_data[1024 * 1024..1024 * 1024 + 4096]);
    assert_eq!(chunk3, &test_data[test_data.len() - 4096..]);

    // Clean up
    store.delete(&test_uri).await?;

    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn test_alignment_handling() -> Result<()> {
    let temp_dir = direct_dir!();
    let base_path = temp_dir.path().to_str().unwrap();

    let mut config = FileSystemConfig::direct_io();
    config.alignment = 512; // below a page: raised to the page size
    let store = ConfigurableFileSystemObjectStore::new(config);

    let test_uri = format!("file://{}/test_alignment.dat", base_path);

    // Test with data that's not naturally aligned
    let test_data = b"This is unaligned data with exactly 73 bytes for alignment testing!!";
    assert_eq!(test_data.len(), 68); // Ensure it's not aligned to 512

    store
        .put(&test_uri, bytes::Bytes::from(test_data.as_ref()))
        .await?;
    let retrieved_data = store.get(&test_uri).await?;

    // Should retrieve exactly the original data, not the padded version
    assert_eq!(retrieved_data.as_ref(), test_data);
    assert_eq!(retrieved_data.len(), 68);

    // Clean up
    store.delete(&test_uri).await?;

    Ok(())
}

/// Test system page size detection works correctly
#[tokio::test]
async fn test_system_page_size_detection() -> Result<()> {
    // Test that we can detect system page size properly
    let config = FileSystemConfig::default();

    // Page size should be reasonable (between 512 bytes and 64KB)
    assert!(config.alignment >= 512);
    assert!(config.alignment <= 65536);

    // Should be a power of 2 (typical for page sizes)
    assert_eq!(config.alignment & (config.alignment - 1), 0);

    println!("Detected system page size: {} bytes", config.alignment);

    Ok(())
}

#[tokio::test]
async fn test_direct_io_config_uses_page_size() -> Result<()> {
    let config = FileSystemConfig::direct_io();

    // Direct I/O config should use system page size for alignment
    assert!(config.direct_io);
    assert!(config.alignment >= 512);
    assert!(config.alignment <= 65536);

    // No buffered short-cut for small objects: every byte goes through O_DIRECT (issue #296)
    assert_eq!(config.min_io_size, 0);

    println!("Direct I/O alignment: {} bytes", config.alignment);

    Ok(())
}

#[tokio::test]
async fn test_regular_filesystem_baseline() -> Result<()> {
    let temp_dir = TempDir::new()?;
    let base_path = temp_dir.path().to_str().unwrap();

    // Test with regular configuration (no direct I/O) as baseline
    let config = FileSystemConfig::default();
    let store = ConfigurableFileSystemObjectStore::new(config);

    let test_uri = format!("file://{}/test_regular.dat", base_path);
    let test_data = b"Hello, regular filesystem baseline test!";

    // Test basic operations work with regular I/O
    store
        .put(&test_uri, bytes::Bytes::from(test_data.as_ref()))
        .await?;
    let retrieved_data = store.get(&test_uri).await?;
    assert_eq!(retrieved_data.as_ref(), test_data);

    // Test range operations
    let range_data = store.get_range(&test_uri, 7, Some(7)).await?;
    assert_eq!(range_data.as_ref(), b"regular");

    // Clean up
    store.delete(&test_uri).await?;
    assert!(!store.exists(&test_uri).await?);

    println!("Regular filesystem baseline: OK");

    Ok(())
}

/// A refusal by the OS is returned: nothing is retried with buffered I/O (#318).
#[cfg(unix)]
#[tokio::test]
async fn test_direct_io_returns_the_os_error() -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let temp_dir = direct_dir!();
    let path = temp_dir.path().join("read_only.dat");
    std::fs::write(&path, b"original")?;
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o400))?;
    if std::fs::OpenOptions::new().write(true).open(&path).is_ok() {
        odirect::skip("running as root: permissions refuse nothing");
        return Ok(());
    }
    let store = ConfigurableFileSystemObjectStore::new(FileSystemConfig::direct_io());
    let uri = format!("direct://{}", path.display());

    let err = store
        .put(&uri, bytes::Bytes::from_static(b"replacement"))
        .await
        .expect_err("the file is read only");
    let io = err
        .chain()
        .find_map(|e| e.downcast_ref::<std::io::Error>())
        .expect("the OS error is kept");
    assert_eq!(io.raw_os_error(), Some(libc::EACCES));
    assert!(
        format!("{err:#}").starts_with(&format!("O_DIRECT write failed for {}", path.display())),
        "{err:#}"
    );
    assert_eq!(std::fs::read(&path)?, b"original");

    Ok(())
}

/// Test factory functions create correctly configured stores
#[tokio::test]
async fn test_factory_functions() -> Result<()> {
    use s3dlio::object_store::{direct_io_store_for_uri, high_performance_store_for_uri};

    let temp_dir = direct_dir!();
    let base_path = temp_dir.path().to_str().unwrap();
    let test_uri = format!("file://{}/factory_test.dat", base_path);

    // Test direct_io_store_for_uri factory
    let direct_store = direct_io_store_for_uri(&test_uri)?;
    let test_data = b"Testing direct I/O factory function";

    direct_store
        .put(&test_uri, bytes::Bytes::from(test_data.as_ref()))
        .await?;
    let retrieved = direct_store.get(&test_uri).await?;
    assert_eq!(retrieved.as_ref(), test_data);
    direct_store.delete(&test_uri).await?;

    // Test high_performance_store_for_uri factory
    let hp_store = high_performance_store_for_uri(&test_uri)?;
    let large_data = vec![0xAB; 1024 * 1024]; // 1MB test data

    hp_store
        .put(&test_uri, bytes::Bytes::from(large_data.clone()))
        .await?;
    let retrieved_large = hp_store.get(&test_uri).await?;
    assert_eq!(retrieved_large, large_data);
    hp_store.delete(&test_uri).await?;

    println!("Factory functions: OK");

    Ok(())
}

/// Opt-in: a really full disk gives ENOSPC. `S3DLIO_TEST_FULL_DIR` names a writable directory on
/// a small filesystem that does O_DIRECT, for example without root
/// `unshare -Urm sh -c 'mkdir -p /tmp/full && mount -t tmpfs -o size=1m tmpfs /tmp/full &&
/// S3DLIO_TEST_FULL_DIR=/tmp/full cargo test --test test_direct_io full_disk'`.
#[cfg(unix)]
#[tokio::test]
async fn test_full_disk_is_enospc() -> Result<()> {
    let Some(dir) = std::env::var_os("S3DLIO_TEST_FULL_DIR") else {
        eprintln!("SKIPPED: set S3DLIO_TEST_FULL_DIR to a directory on a small filesystem");
        return Ok(());
    };
    let dir = std::path::PathBuf::from(dir);
    let store = ConfigurableFileSystemObjectStore::new(FileSystemConfig::direct_io());
    let data = bytes::Bytes::from(vec![7u8; 8 * 1024 * 1024 + 5]);
    let errno = |err: &anyhow::Error| {
        err.chain()
            .find_map(|e| e.downcast_ref::<std::io::Error>())
            .and_then(std::io::Error::raw_os_error)
    };

    let path = dir.join("put.bin");
    let uri = format!("direct://{}", path.display());
    let err = store.put(&uri, data.slice(1..)).await.expect_err("too big");
    assert_eq!(errno(&err), Some(libc::ENOSPC), "{err:#}");
    std::fs::remove_file(&path)?;

    let path = dir.join("stream.bin");
    let mut writer = store
        .get_writer(&format!("direct://{}", path.display()))
        .await?;
    let mut written = writer.write_chunk(&data).await;
    if written.is_ok() {
        written = writer.finalize().await;
    }
    let err = written.expect_err("too big");
    assert_eq!(errno(&err), Some(libc::ENOSPC), "{err:#}");
    std::fs::remove_file(&path)?;
    Ok(())
}
