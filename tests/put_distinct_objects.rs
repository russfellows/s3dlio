// tests/put_distinct_objects.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>

//! One `put` of several objects makes data for each of them. It used to send one buffer to all, so
//! that storage which deduplicates kept a single one.

use s3dlio::config::{Config, ObjectType};
use std::collections::HashSet;
use std::path::Path;

const OBJECTS: usize = 6;
const SIZE: usize = 300_000;

fn distinct(dir: &Path) -> usize {
    let files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap())
        .collect();
    assert_eq!(files.len(), OBJECTS);
    let contents: HashSet<Vec<u8>> = files
        .iter()
        .map(|f| std::fs::read(f.path()).unwrap())
        .collect();
    assert!(contents.iter().all(|c| c.len() >= SIZE));
    contents.len()
}

#[test]
fn every_object_of_a_put_has_data_of_its_own() {
    for kind in [ObjectType::Raw, ObjectType::Npz, ObjectType::TfRecord] {
        let dir = tempfile::tempdir().unwrap();
        let uris: Vec<String> = (0..OBJECTS)
            .map(|i| format!("file://{}/{i}", dir.path().display()))
            .collect();
        let config = Config::new_with_defaults(kind, 1, SIZE, 1, 1);
        s3dlio::put_objects_with_random_data_and_type(&uris, SIZE, 3, config).unwrap();
        assert_eq!(distinct(dir.path()), OBJECTS, "{kind:?}");
    }
}

#[test]
fn every_object_of_s3_cli_put_has_data_of_its_own() {
    let dir = tempfile::tempdir().unwrap();
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_s3-cli"))
        .args(["put", "-n", &OBJECTS.to_string(), "-s", &SIZE.to_string()])
        .arg(format!("file://{}/", dir.path().display()))
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(distinct(dir.path()), OBJECTS);
}
