// tests/aligned_alloc_reuse.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>
//
// A freed page-aligned buffer's memory serves the next one, as a `Vec`'s does, without the
// recycling of the buffer reserve. Asked for through memalign, glibc mapped, faulted in and
// unmapped every large buffer anew. One test in a process of its own: it counts the process's
// page faults.

#![cfg(all(target_os = "linux", target_env = "gnu"))]

use s3dlio::memory::{page_size, set_buffer_reserve_limit, AlignedBuf};

const ROUNDS: usize = 200;

fn minor_faults() -> u64 {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap();
    let fields = stat.rsplit(") ").next().unwrap();
    fields.split_whitespace().nth(7).unwrap().parse().unwrap()
}

fn write_every_page(buffer: &mut AlignedBuf) {
    for at in (0..buffer.len()).step_by(page_size()) {
        // SAFETY: inside the buffer.
        unsafe { buffer.as_mut_ptr().add(at).write(1) };
    }
}

#[test]
fn freed_aligned_buffers_are_used_again_without_new_page_faults() {
    set_buffer_reserve_limit(0);
    for len in [256 << 10, 1 << 20, 4 << 20] {
        for zeroed in [false, true] {
            let make = || {
                if zeroed {
                    AlignedBuf::new_zeroed(len, page_size())
                } else {
                    AlignedBuf::new(len, page_size())
                }
                .unwrap()
            };
            // The first few teach the allocator the size.
            for _ in 0..4 {
                write_every_page(&mut make());
            }
            let before = minor_faults();
            for _ in 0..ROUNDS {
                let mut buffer = make();
                assert_eq!(buffer.as_ptr() as usize % page_size(), 0);
                write_every_page(&mut buffer);
            }
            let faults = minor_faults() - before;
            let pages = (ROUNDS * len / page_size()) as u64;
            assert!(
                faults < pages / 20,
                "{faults} faults for {pages} pages of {len}-byte buffers (zeroed: {zeroed})"
            );
        }
    }
}
