// Issue #312: every buffer s3dlio allocates to hold object data starts on a page.

use bytes::Bytes;
use s3dlio::config::{Config, ObjectType};
use s3dlio::data_formats::{build_npz, parquet_gen};
use s3dlio::data_formats::{npz, raw, tfrecord};
use s3dlio::object_store::{store_for_uri, CompressionConfig};

/// Sizes around the page, one over 1 MiB and one over 32 MiB.
const SIZES: [usize; 8] = [
    1,
    4095,
    4096,
    4097,
    4193,
    64 * 1024,
    (1 << 20) + 1,
    33 << 20,
];
/// Buffers of one size held at once.
const ALIVE: usize = 4;

fn page() -> usize {
    // SAFETY: sysconf has no preconditions.
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
}

#[track_caller]
fn on_page(data: &[u8], what: &str) {
    assert_eq!(
        data.as_ptr() as usize % page(),
        0,
        "{what}: {} bytes do not start on a page",
        data.len()
    );
}

fn pattern(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i % 251) as u8).collect()
}

fn config(object_type: ObjectType, elements: usize) -> Config {
    Config {
        object_type,
        elements,
        element_size: 1,
        use_controlled: false,
        dedup_factor: 1,
        compress_factor: 1,
        data_gen_algorithm: s3dlio::config::DataGenAlgorithm::Random,
        data_gen_mode: s3dlio::config::DataGenMode::Streaming,
        chunk_size: 1 << 20,
    }
}

#[test]
fn generated_bytes() {
    for size in SIZES {
        let held: Vec<Bytes> = (0..ALIVE)
            .map(|_| s3dlio::data_gen_alt::generate_controlled_data_alt(size, 1, 1, None))
            .collect();
        for data in &held {
            assert_eq!(data.len(), size);
            on_page(data, "generate_controlled_data_alt");
        }
    }
}

#[test]
fn a_seed_still_gives_the_same_bytes() {
    for size in [1, 511, 4193, (1 << 20) + 1, 33 << 20] {
        let ours = s3dlio::data_gen_alt::generate_controlled_data_alt(size, 2, 2, Some(7));
        let dgens = dgen_data::generate_data(dgen_data::GeneratorConfig {
            size,
            dedup_factor: 2,
            compress_factor: 2,
            seed: Some(7),
            ..Default::default()
        });
        assert!(ours[..] == dgens.as_slice()[..], "size {size}");
    }
}

#[test]
fn generated_objects() {
    for size in SIZES {
        for kind in [ObjectType::Raw, ObjectType::Npz, ObjectType::TfRecord] {
            let elements = match kind {
                // Four records, so that records inside the object are exercised.
                ObjectType::TfRecord => 1,
                _ => size,
            };
            let mut cfg = config(kind, elements);
            if matches!(kind, ObjectType::TfRecord) {
                cfg.element_size = size;
            }
            let held: Vec<Bytes> = (0..2)
                .map(|_| s3dlio::data_gen::generate_object(&cfg).unwrap())
                .collect();
            for data in &held {
                on_page(data, &format!("generate_object {kind:?}"));
            }
            match kind {
                ObjectType::Raw => assert_eq!(held[0].len(), size),
                ObjectType::Npz => {
                    let entry = npz::npz_entry(&held[0], "data").unwrap();
                    assert!(entry.len() > size);
                }
                _ => assert_eq!(held[0].len(), size + 16),
            }
        }
    }
}

/// Each record of a generated TFRecord has the right length and both CRCs.
#[test]
fn generated_tfrecord_is_well_formed() {
    let masked = |b: &[u8]| {
        let c = s3dlio::checksum::crc32c_of(b);
        c.rotate_right(15).wrapping_add(0xa282ead8).to_le_bytes()
    };
    for (records, record_size) in [(1, 1), (5, 4193), (40, 1 << 20), (2, 33 << 20)] {
        let mut cfg = config(ObjectType::TfRecord, records);
        cfg.element_size = record_size;
        let object = s3dlio::data_gen::generate_object(&cfg).unwrap();
        assert_eq!(object.len(), records * (record_size + 16));
        let mut seen = std::collections::HashSet::new();
        for record in object.chunks_exact(record_size + 16) {
            assert_eq!(record[..8], (record_size as u64).to_le_bytes());
            assert_eq!(record[8..12], masked(&record[..8]));
            let payload = &record[12..12 + record_size];
            assert_eq!(record[12 + record_size..], masked(payload));
            if record_size >= 4096 {
                assert!(seen.insert(payload.to_vec()), "records must differ");
            }
        }
    }
}

#[test]
fn containers_of_the_callers_data() {
    for size in SIZES {
        let data = pattern(size);
        let z = build_npz(size, 1, &data).unwrap();
        on_page(&z, "build_npz");
        assert!(npz::npz_entry(&z, "data").unwrap().ends_with(&data));
        on_page(&raw::build_raw(&data).unwrap(), "build_raw");
        let t = tfrecord::build_tfrecord_with_index(1, size, &data).unwrap();
        on_page(&t.data, "tfrecord data");
        on_page(&t.index, "tfrecord index");
        assert!(t.data[12..12 + size] == data[..]);
        on_page(
            &tfrecord::build_tfrecord(1, size, &data).unwrap(),
            "build_tfrecord",
        );
    }
}

#[test]
fn npz_of_arrays() {
    let a =
        ndarray::ArrayD::from_shape_fn(ndarray::IxDyn(&[64, 33]), |i| (i[0] * 100 + i[1]) as f32);
    let b = ndarray::ArrayD::from_elem(ndarray::IxDyn(&[300_000]), 1.5f32);
    let npy = npz::array_to_npy_bytes(&a).unwrap();
    on_page(&npy, "array_to_npy_bytes");
    assert_eq!(npz::read_npy_bytes(&npy).unwrap(), a);
    let z = npz::build_multi_npz(vec![("a", &a), ("b", &b)]).unwrap();
    on_page(&z, "build_multi_npz");
    for (name, want) in [("a", &a), ("b", &b)] {
        assert_eq!(&npz::read_npz_array(&z, name).unwrap(), want);
    }
}

#[test]
fn parquet() {
    let data = parquet_gen::generate_parquet_bytes(3, 1000, 2).unwrap();
    on_page(&data, "generate_parquet_bytes");
    assert_eq!(&data[..4], b"PAR1");
    let data =
        parquet_gen::generate_parquet_bytes_schema(&[("c".to_string(), 8)], 1000, 2).unwrap();
    on_page(&data, "generate_parquet_bytes_schema");
}

#[tokio::test]
async fn whole_and_ranged_gets_of_files() {
    let dir = tempfile::tempdir().unwrap();
    for size in SIZES {
        let data = pattern(size);
        let path = dir.path().join(format!("f{size}"));
        std::fs::write(&path, &data).unwrap();
        let uri = format!("file://{}", path.display());
        let store = store_for_uri(&uri).unwrap();
        let mut held = Vec::new();
        for _ in 0..ALIVE {
            let got = store.get(&uri).await.unwrap();
            on_page(&got, "get file://");
            assert!(got[..] == data[..]);
            held.push(got);
        }
        let offset = (size / 3) as u64;
        let range = store.get_range(&uri, offset, None).await.unwrap();
        on_page(&range, "get_range file://");
        assert!(range[..] == data[offset as usize..]);
        let ranged = store.get_optimized(&uri).await.unwrap();
        on_page(&ranged, "get_optimized file://");
        assert!(ranged[..] == data[..]);
    }
}

#[tokio::test]
async fn dataset_items() {
    use s3dlio::data_loader::{fs_bytes::FileSystemBytesDataset, Dataset};
    let dir = tempfile::tempdir().unwrap();
    for size in [1usize, 4193, (1 << 20) + 1] {
        std::fs::write(dir.path().join(format!("f{size}")), pattern(size)).unwrap();
    }
    let set =
        FileSystemBytesDataset::from_uri(&format!("file://{}/", dir.path().display())).unwrap();
    for i in 0..3 {
        let item = set.get(i).await.unwrap();
        on_page(&item, "dataset item");
        assert!(item[..] == pattern(item.len())[..]);
    }
}

#[tokio::test]
async fn compressed_checkpoint_shard_decodes_on_a_page() {
    use s3dlio::checkpoint::{reader::Reader, writer::Writer};
    let dir = tempfile::tempdir().unwrap();
    let base = format!("file://{}/", dir.path().display());
    let store = store_for_uri(&base).unwrap();
    for size in [1usize, 4193, 64 * 1024, (1 << 20) + 1] {
        let data = pattern(size);
        let writer = Writer::new(store.as_ref(), base.clone(), 1, 0)
            .with_compression(CompressionConfig::zstd_default());
        let key = format!("s{size}.zst");
        let shard = writer
            .put_shard_with_key(&key, data.as_slice())
            .await
            .unwrap();
        let reader = Reader::new(store.as_ref(), base.clone());
        let got = reader.read_shard(&shard.key).await.unwrap();
        on_page(&got, "compressed shard");
        assert!(got[..] == data[..]);
    }
}

/// A generated object of whole pages goes to `direct://` as it is: no bounce buffer is used.
#[tokio::test]
async fn generated_data_is_written_to_direct_without_a_bounce() {
    let dir = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap();
    let used = || {
        let s = s3dlio::direct_bounce::bounce_stats();
        (s.leases, s.small_private, s.implicit_fallbacks)
    };
    for size in [page(), 64 * 1024, 8 << 20] {
        let data = s3dlio::data_gen_alt::generate_controlled_data_alt(size, 1, 1, None);
        let uri = format!("direct://{}/o{size}", dir.path().display());
        let store = store_for_uri(&uri).unwrap();
        let before = used();
        store.put(&uri, data.clone()).await.unwrap();
        assert_eq!(used(), before, "{size}: the put used a bounce buffer");
        assert!(std::fs::read(dir.path().join(format!("o{size}"))).unwrap() == data[..]);
    }
}
