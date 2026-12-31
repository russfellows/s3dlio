// src/data_loader/fs_bytes.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>

use crate::data_loader::options::{LoaderOptions, ReaderMode};
use crate::data_loader::{Dataset, DatasetError};
use async_trait::async_trait;
use bytes::Bytes;
use std::path::{Path, PathBuf};

/// The key of `file` below the dataset `root`: its path relative to the root with
/// `/` separators (`sub/b.bin`), or just its file name when `file` is the root itself
/// (a dataset URI naming one file) or lies outside it.
pub(crate) fn root_relative_key(root: &Path, file: &Path) -> String {
    match file.strip_prefix(root) {
        Ok(rel) if !rel.as_os_str().is_empty() => {
            let mut key = String::new();
            for c in rel.components() {
                if !key.is_empty() {
                    key.push('/');
                }
                key.push_str(&c.as_os_str().to_string_lossy());
            }
            key
        }
        _ => file
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
    }
}

#[derive(Clone)]
pub struct FileSystemBytesDataset {
    /// The path the dataset URI named: a directory, or the one file.
    root: PathBuf,
    files: Vec<PathBuf>,
    reader_mode: ReaderMode,
    // Note: part_size and max_inflight_parts are stored for future use
    // when we implement streaming/chunked reading
    #[allow(dead_code)]
    part_size: usize,
    #[allow(dead_code)]
    max_inflight_parts: usize,
}

impl FileSystemBytesDataset {
    /// Create dataset from a file:// URI with default options
    pub fn from_uri(uri: &str) -> Result<Self, DatasetError> {
        Self::from_uri_with_opts(uri, &LoaderOptions::default())
    }

    /// Create dataset from a file:// URI with custom options
    pub fn from_uri_with_opts(uri: &str, opts: &LoaderOptions) -> Result<Self, DatasetError> {
        let path = Self::parse_file_uri(uri)?;
        let files = Self::collect_files(&path)?;

        Ok(Self {
            root: path,
            files,
            reader_mode: opts.reader_mode,
            part_size: opts.part_size,
            max_inflight_parts: opts.max_inflight_parts,
        })
    }

    /// Parse file:// URI to local path
    fn parse_file_uri(uri: &str) -> Result<PathBuf, DatasetError> {
        if !uri.starts_with("file://") {
            return Err(DatasetError::from(format!(
                "Expected file:// scheme, got: {}",
                uri
            )));
        }

        // Remove "file://" prefix (7 characters)
        let path_str = &uri[7..];

        // Handle empty path
        if path_str.is_empty() {
            return Err(DatasetError::from("Empty path in file URI"));
        }

        let path = PathBuf::from(path_str);
        Ok(path)
    }

    /// Collect all files from the given path
    /// If path is a file, returns it as a single-item vector
    /// If path is a directory, recursively collects all files
    fn collect_files(path: &Path) -> Result<Vec<PathBuf>, DatasetError> {
        if !path.exists() {
            return Err(DatasetError::from(format!(
                "Path does not exist: {}",
                path.display()
            )));
        }

        if path.is_file() {
            return Ok(vec![path.to_owned()]);
        }

        if path.is_dir() {
            let mut files = Vec::new();
            Self::collect_files_recursive(path, &mut files)?;
            files.sort(); // Ensure consistent ordering
            return Ok(files);
        }

        Err(DatasetError::from(format!(
            "Path is neither file nor directory: {}",
            path.display()
        )))
    }

    /// Recursively collect files from a directory
    fn collect_files_recursive(dir: &Path, files: &mut Vec<PathBuf>) -> Result<(), DatasetError> {
        let entries = std::fs::read_dir(dir).map_err(|e| {
            DatasetError::from(format!("Failed to read directory {}: {}", dir.display(), e))
        })?;

        for entry in entries {
            let entry = entry.map_err(|e| {
                DatasetError::from(format!("Failed to read directory entry: {}", e))
            })?;
            let path = entry.path();

            if path.is_file() {
                files.push(path);
            } else if path.is_dir() {
                Self::collect_files_recursive(&path, files)?;
            }
        }

        Ok(())
    }

    /// Get the file path for a given index
    fn get_file_path(&self, index: usize) -> Result<&PathBuf, DatasetError> {
        self.files.get(index).ok_or_else(|| {
            DatasetError::from(format!(
                "Index {} out of bounds (dataset has {} files)",
                index,
                self.files.len()
            ))
        })
    }

    /// Read entire file contents - returns Bytes for zero-copy
    async fn read_file(&self, path: &Path) -> Result<Bytes, DatasetError> {
        crate::memory::read_file(path.to_path_buf())
            .await
            .map_err(|e| {
                DatasetError::from(format!("Failed to read file {}: {}", path.display(), e))
            })
    }
}

#[async_trait]
impl Dataset for FileSystemBytesDataset {
    type Item = Bytes;

    fn len(&self) -> Option<usize> {
        Some(self.files.len())
    }

    fn keys(&self) -> Option<Vec<String>> {
        // Each key is the file's path below the dataset root (`sub/b.bin`), so a
        // consumer can fetch exactly the file that was listed (#223). When the root
        // is itself one file, the key is that file's name.
        Some(
            self.files
                .iter()
                .map(|p| root_relative_key(&self.root, p))
                .collect(),
        )
    }

    fn uris(&self) -> Option<Vec<String>> {
        Some(
            self.files
                .iter()
                .map(|p| format!("file://{}", p.to_string_lossy()))
                .collect(),
        )
    }

    async fn get(&self, index: usize) -> Result<Self::Item, DatasetError> {
        let path = self.get_file_path(index)?;

        match self.reader_mode {
            ReaderMode::Sequential => {
                // Read entire file
                self.read_file(path).await
            }
            ReaderMode::Range => {
                // For range mode, read in chunks but return entire file for simplicity
                // This could be optimized to stream chunks if needed
                self.read_file(path).await
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[tokio::test]
    async fn test_single_file() {
        // Use temporary directory for test
        let temp_dir = TempDir::new().unwrap();
        let file_path = temp_dir.path().join("test.txt");

        // Create test file
        fs::write(&file_path, b"Hello, World!").unwrap();

        let uri = format!("file://{}", file_path.display());
        let dataset = FileSystemBytesDataset::from_uri(&uri).unwrap();

        assert_eq!(dataset.len(), Some(1));
        let data = dataset.get(0).await.unwrap();
        assert_eq!(&data[..], b"Hello, World!");

        // TempDir automatically cleans up when dropped
    }

    #[tokio::test]
    async fn test_directory() {
        // Use temporary directory for test
        let temp_dir = TempDir::new().unwrap();
        let file1 = temp_dir.path().join("file1.txt");
        let file2 = temp_dir.path().join("file2.txt");

        // Create test files
        fs::write(&file1, b"File 1 content").unwrap();
        fs::write(&file2, b"File 2 content").unwrap();

        let uri = format!("file://{}", temp_dir.path().display());
        let dataset = FileSystemBytesDataset::from_uri(&uri).unwrap();

        assert_eq!(dataset.len(), Some(2));

        // Files should be sorted
        let data1 = dataset.get(0).await.unwrap();
        let data2 = dataset.get(1).await.unwrap();

        // Note: exact order depends on filesystem but should be consistent
        assert!(&data1[..] == b"File 1 content" || &data1[..] == b"File 2 content");
        assert!(&data2[..] == b"File 1 content" || &data2[..] == b"File 2 content");
        assert_ne!(data1, data2);

        // TempDir automatically cleans up when dropped
    }

    #[test]
    fn keys_are_paths_below_the_root_issue_223() {
        let temp_dir = TempDir::new().unwrap();
        fs::create_dir_all(temp_dir.path().join("sub/deeper")).unwrap();
        fs::write(temp_dir.path().join("a.bin"), b"a").unwrap();
        fs::write(temp_dir.path().join("sub/b.bin"), b"b").unwrap();
        fs::write(temp_dir.path().join("sub/deeper/c.bin"), b"c").unwrap();

        for suffix in ["", "/"] {
            let uri = format!("file://{}{}", temp_dir.path().display(), suffix);
            let dataset = FileSystemBytesDataset::from_uri(&uri).unwrap();
            assert_eq!(
                dataset.keys().unwrap(),
                vec!["a.bin", "sub/b.bin", "sub/deeper/c.bin"],
                "uri {uri}"
            );
            // `uris()` is the URI that fetches each key, built from the parsed root.
            let root = temp_dir.path().display();
            assert_eq!(
                dataset.uris().unwrap(),
                vec![
                    format!("file://{root}/a.bin"),
                    format!("file://{root}/sub/b.bin"),
                    format!("file://{root}/sub/deeper/c.bin"),
                ],
                "uri {uri}"
            );
        }

        // A root naming one file keys it by its name.
        let uri = format!("file://{}", temp_dir.path().join("sub/b.bin").display());
        let dataset = FileSystemBytesDataset::from_uri(&uri).unwrap();
        assert_eq!(dataset.keys().unwrap(), vec!["b.bin"]);
        // The one-file root is fetched as itself, never as `<file>/<file>`.
        assert_eq!(dataset.uris().unwrap(), vec![uri.clone()]);
    }
}
