// Issue #312: the buffers of S3 reads start on a page (against the local stand-in server).
// Own process: the shared setup pins environment variables.

use bytes::Bytes;

#[allow(dead_code)] // shared helpers; each test binary uses a subset
mod s3_get_into_support;

use s3_get_into_support::mock::MockObject;
use s3_get_into_support::{init, key, pattern, BUCKET};
use s3dlio::object_store::{ObjectStore, S3ObjectStore};

const SIZES: [usize; 7] = [1, 4095, 4096, 4193, 64 * 1024, (1 << 20) + 1, 33 << 20];
const ALIVE: usize = 3;

fn page() -> usize {
    // SAFETY: sysconf has no preconditions.
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
}

#[track_caller]
fn on_page(data: &Bytes, what: &str) {
    assert_eq!(
        data.as_ptr() as usize % page(),
        0,
        "{what}: {} bytes do not start on a page",
        data.len()
    );
}

/// With a length the body is received into one buffer of that size; without one (chunked) it is
/// gathered. Ranged gets of a large object go through the range engine's master buffer.
#[tokio::test]
async fn gets_from_s3() {
    let (port, state) = init(&[]);
    let store = S3ObjectStore::for_endpoint(&format!("http://127.0.0.1:{port}"))
        .await
        .unwrap();
    for size in SIZES {
        for with_length in [true, false] {
            let data = pattern(size, 5);
            let key = key("aligned");
            let mut object = MockObject::new(data.clone());
            object.get_content_length = with_length;
            state.put_object(BUCKET, &key, object);
            let uri = format!("s3://{BUCKET}/{key}");
            let mut held = Vec::new();
            for _ in 0..ALIVE {
                let got = store.get(&uri).await.unwrap();
                assert!(got[..] == data[..]);
                held.push(got);
            }
            // A chunked body that arrives in one piece is the HTTP library's own memory:
            // not ours to move.
            if with_length || size > 1 << 20 {
                for got in &held {
                    on_page(got, &format!("get (length header: {with_length})"));
                }
            }
            if with_length {
                let ranged = store.get_optimized(&uri).await.unwrap();
                assert!(ranged[..] == data[..]);
                on_page(&ranged, "get_optimized");
                if size > 2 {
                    let part = store
                        .get_range(&uri, 1, Some(size as u64 - 2))
                        .await
                        .unwrap();
                    assert!(part[..] == data[1..size - 1]);
                    on_page(&part, "get_range");
                }
            }
        }
    }
}

/// The many-object fetch gives each object a buffer of its own that starts on a page.
#[tokio::test]
async fn dataset_items_from_s3() {
    use s3dlio::data_loader::{s3_bytes::S3BytesDataset, Dataset};
    let (port, state) = init(&[]);
    let data = pattern(9 << 20, 1);
    let key = key("item");
    state.put_object(BUCKET, &format!("{key}/bar"), MockObject::new(data.clone()));
    std::env::set_var("AWS_ENDPOINT_URL", format!("http://127.0.0.1:{port}"));
    let set = S3BytesDataset::from_prefix(&format!("s3://{BUCKET}/{key}")).unwrap();
    let item = set.get(0).await.unwrap();
    assert_eq!(item.len(), data.len(), "{:?}", set.keys());
    let diff = item.iter().zip(&data).position(|(a, b)| a != b);
    assert_eq!(diff, None, "first differing byte");
    on_page(&item, "S3 dataset item");
}
