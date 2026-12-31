// tests/page_aligned_keeps_data.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>
//
// Checking the alignment of a buffer must not touch its memory: what was written through the raw
// pointer, and not yet declared with `assume_init`, is still there afterwards.

use s3dlio::memory::{page_size, AlignedBuf, BufferPool, PageAligned, PooledBuf};

const LEN: usize = 64 * 1024;

fn write_raw(ptr: *mut u8, byte: u8) {
    // SAFETY: the caller passes a buffer of `LEN` bytes.
    unsafe { std::ptr::write_bytes(ptr, byte, LEN) };
}

#[test]
fn the_alignment_check_does_not_zero_the_buffer() {
    let mut buffer = AlignedBuf::new(LEN, page_size()).unwrap();
    write_raw(buffer.as_mut_ptr(), 7);
    let buffer = PageAligned::try_from(buffer).unwrap().into_inner();
    // SAFETY: all `LEN` bytes were written above.
    unsafe { buffer.assume_init() };
    assert!(buffer.as_slice().iter().all(|&b| b == 7), "AlignedBuf");
}

#[tokio::test]
async fn the_alignment_check_does_not_zero_a_pooled_buffer() {
    let pool = BufferPool::new(1, LEN, page_size()).unwrap();
    let mut buffer: PooledBuf = pool.take().await.unwrap();
    write_raw(buffer.as_mut_ptr(), 9);
    let buffer = PageAligned::try_from(buffer).unwrap().into_inner();
    // SAFETY: all `LEN` bytes were written above.
    unsafe { buffer.assume_init() };
    assert!(buffer.as_slice().iter().all(|&b| b == 9), "PooledBuf");
}
