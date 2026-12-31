// Issue #312: `is_page_aligned` and `PageAligned`.

use bytes::Bytes;
use s3dlio::is_page_aligned;
use s3dlio::memory::{page_size, AlignedBuf, BufferPool, PageAligned};

fn block(len: usize) -> AlignedBuf {
    let mut buf = AlignedBuf::new(len, page_size()).unwrap();
    buf.as_mut_slice().fill(3);
    buf
}

#[test]
fn the_start_decides() {
    let buf = block(3 * page_size());
    let all = buf.as_slice();
    assert!(is_page_aligned(all));
    assert!(is_page_aligned(&all[page_size()..page_size() + 1]));
    assert!(!is_page_aligned(&all[1..]));
    assert!(is_page_aligned(&all[1..1]), "an empty slice is aligned");
}

#[test]
fn a_shared_slice_is_checked_and_handed_back() {
    let buf = block(2 * page_size());
    let all = buf.as_slice();
    let ok = PageAligned::try_from(all).unwrap();
    assert_eq!(ok.as_ptr(), all.as_ptr());
    assert_eq!(ok.into_inner().as_ptr(), all.as_ptr());
    let error = PageAligned::try_from(&all[5..]).unwrap_err();
    assert_eq!((error.offset, error.page_size), (5, page_size()));
    assert_eq!(error.buffer.as_ptr(), all[5..].as_ptr());
    assert!(error.to_string().contains("5 bytes past"));
}

#[test]
fn a_mutable_slice() {
    let mut buf = block(2 * page_size());
    let at = buf.as_slice().as_ptr();
    let mut ok = PageAligned::try_from(buf.as_mut_slice()).unwrap();
    ok.as_mut_slice()[0] = 9;
    assert_eq!(ok.into_inner().as_ptr(), at);
    let error = PageAligned::try_from(&mut buf.as_mut_slice()[1..]).unwrap_err();
    assert_eq!(error.offset, 1);
    error.buffer[0] = 8;
    assert_eq!(buf.as_slice()[..2], [9, 8]);
}

#[test]
fn bytes_keep_their_memory() {
    let data: Bytes = s3dlio::data_gen_alt::generate_controlled_data_alt(10_000, 1, 1, None);
    let aligned = PageAligned::try_from(data.clone()).unwrap();
    let back: Bytes = aligned.clone().into();
    assert_eq!(back.as_ptr(), data.as_ptr());
    assert_eq!(aligned.into_inner().as_ptr(), data.as_ptr());
    let error = PageAligned::try_from(data.slice(7..)).unwrap_err();
    assert_eq!(error.buffer.as_ptr(), data[7..].as_ptr());
}

#[test]
fn an_aligned_buf_and_a_small_alignment() {
    let buf = block(5000);
    let at = buf.as_slice().as_ptr();
    let mut ok = PageAligned::try_from(buf).unwrap();
    ok.as_mut_slice()[4999] = 4;
    let bytes: Bytes = ok.into();
    assert_eq!((bytes.as_ptr(), bytes[4999]), (at, 4));

    // An `AlignedBuf` with an alignment below the page size may not be on a page.
    let mut off_page = None;
    let mut held = Vec::new();
    for _ in 0..64 {
        let buf = AlignedBuf::new(100, 16).unwrap();
        match PageAligned::try_from(buf) {
            Ok(a) => held.push(a.into_inner()),
            Err(e) => {
                off_page = Some(e);
                break;
            }
        }
    }
    let error = off_page.expect("some 16-byte aligned buffer is off the page");
    assert!(error.offset > 0);
    assert_eq!(error.buffer.len(), 100);
}

#[test]
fn a_vec_is_accepted_only_on_a_page() {
    for _ in 0..64 {
        let v = vec![1u8; 100];
        let at = v.as_ptr();
        let on = (at as usize).is_multiple_of(page_size());
        match PageAligned::try_from(v) {
            Ok(mut a) => {
                assert!(on);
                a.as_mut_slice()[0] = 2;
                let b: Bytes = a.into();
                assert_eq!(b.as_ptr(), at);
            }
            Err(e) => {
                assert!(!on);
                assert_eq!(e.buffer.as_ptr(), at);
            }
        }
    }
}

#[tokio::test]
async fn a_pooled_buffer_returns_to_its_pool() {
    let pool = BufferPool::new(1, 8192, page_size()).unwrap();
    let lease = pool.take().await.unwrap();
    let at = lease.as_slice().as_ptr();
    let bytes: Bytes = PageAligned::try_from(lease).unwrap().into();
    assert_eq!(bytes.as_ptr(), at);
    assert_eq!(pool.capacity(), 0, "still checked out");
    drop(bytes);
    assert_eq!(pool.capacity(), 1, "returned");
}
