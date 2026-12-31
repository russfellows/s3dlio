// tests/aligned_alloc_reuse.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>
//
// Up to the size the buffer reserve starts at, a freed page-aligned buffer's memory serves the
// next one, as a `Vec`'s does: nothing is mapped and faulted in anew. Asked for through memalign,
// glibc did that for every large buffer. One test in a process of its own: it counts the
// process's page faults.

#![cfg(all(target_os = "linux", target_env = "gnu"))]

use s3dlio::memory::{buffer_reserve_stats, page_size, AlignedBuf};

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
    // The largest size left to the allocator: three pages under its threshold.
    let border = (32 << 20) - 3 * page_size();
    for len in [256 << 10, 1 << 20, 4 << 20, border] {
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
    // Sizes mixed, up to the border.
    let sizes = [64 << 10, 1 << 20, 8 << 20, border];
    let mixed = |rounds: usize| {
        for i in 0..rounds {
            write_every_page(
                &mut AlignedBuf::new(sizes[i * 7 % sizes.len()], page_size()).unwrap(),
            );
        }
    };
    mixed(16);
    let before = minor_faults();
    mixed(ROUNDS);
    let faults = minor_faults() - before;
    let pages = (ROUNDS / sizes.len() * sizes.iter().sum::<usize>() / page_size()) as u64;
    assert!(
        faults < pages / 20,
        "{faults} faults for {pages} pages, sizes mixed"
    );
    assert_eq!(
        buffer_reserve_stats().reused,
        0,
        "none of these is the reserve's"
    );
}
