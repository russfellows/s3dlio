// tests/buffer_reserve.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>
//
// Aligned buffers are recycled: what a caller drops is what the next one gets, never its
// content. One test, because the reserve and its counters are process-wide.

use s3dlio::memory::{buffer_reserve_stats, page_size, AlignedBuf};

const LEN: usize = 40 << 20;
/// The largest of these that the allocator is left to reuse itself.
const BELOW: usize = 31 << 20;

/// Fill a buffer with a mark and drop it, on this thread; its address.
fn used_and_dropped(len: usize) -> usize {
    let mut buf = AlignedBuf::new(len, page_size()).unwrap();
    buf.as_mut_slice().fill(0xAA);
    buf.as_ptr() as usize
}

#[test]
fn a_dropped_buffer_is_reused_and_shows_nothing_of_its_past() {
    let limit = buffer_reserve_stats().limit_bytes;
    assert!(limit >= 4 * LEN, "the reserve is on: {limit}");

    // What the allocator can reuse is left to it.
    used_and_dropped(BELOW);
    assert_eq!(buffer_reserve_stats().idle_bytes, 0);

    let first = used_and_dropped(LEN);
    assert!(buffer_reserve_stats().idle_bytes >= LEN);
    let before = buffer_reserve_stats().reused;
    // A nearby size, and another thread: the same memory, readable as zeros only.
    let next = std::thread::spawn(|| {
        let buf = AlignedBuf::new(LEN - 100, page_size()).unwrap();
        assert_eq!(buf.align(), page_size());
        assert_eq!(buf.len(), LEN - 100);
        assert!(buf.as_slice().iter().all(|&b| b == 0), "stale content");
        buf.as_ptr() as usize
    })
    .join()
    .unwrap();
    assert_eq!(next, first);
    assert_eq!(buffer_reserve_stats().reused, before + 1);

    used_and_dropped(LEN);
    let zeroed = AlignedBuf::new_zeroed(LEN, page_size()).unwrap();
    assert!(zeroed.as_slice().iter().all(|&b| b == 0));

    // Buffers a caller keeps are never waited for: more of them than the reserve could hold.
    let held: Vec<_> = (0..limit / LEN + 8)
        .map(|_| AlignedBuf::new(LEN, page_size()).unwrap())
        .collect();
    drop(held);
    let after = buffer_reserve_stats();
    assert!(after.idle_bytes <= after.limit_bytes, "{after:?}");
}
