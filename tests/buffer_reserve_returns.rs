// tests/buffer_reserve_returns.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>
//
// Idle memory of the buffer reserve goes back to the system: at once when the limit is lowered,
// by itself a few seconds after a process goes quiet, and so too in a forked child. One test in a
// process of its own: the reserve and the resident set are the process's.

#![cfg(all(target_os = "linux", target_env = "gnu"))]

use s3dlio::memory::{buffer_reserve_stats, page_size, set_buffer_reserve_limit, AlignedBuf};
use std::time::Duration;

const LEN: usize = 40 << 20;
const COUNT: usize = 5;
const HELD_BYTES: usize = LEN * COUNT;
/// Longer than the idle time and a sweep.
const QUIET: Duration = Duration::from_secs(9);

fn resident() -> usize {
    let statm = std::fs::read_to_string("/proc/self/statm").unwrap();
    statm
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<usize>()
        .unwrap()
        * page_size()
}

/// Fill the reserve with `COUNT` written buffers.
fn leave_idle() {
    let buffers: Vec<AlignedBuf> = (0..COUNT)
        .map(|_| {
            let mut b = AlignedBuf::new(LEN, page_size()).unwrap();
            b.as_mut_slice().fill(1);
            b
        })
        .collect();
    drop(buffers);
    assert!(buffer_reserve_stats().idle_bytes >= HELD_BYTES);
}

fn assert_given_back(before: usize, how: &str) {
    assert_eq!(buffer_reserve_stats().idle_bytes, 0, "{how}");
    let now = resident();
    assert!(
        now + HELD_BYTES * 3 / 4 < before,
        "{how}: resident {before} before, {now} after"
    );
}

#[test]
fn idle_memory_goes_back_to_the_system() {
    set_buffer_reserve_limit(1 << 30);

    leave_idle();
    let before = resident();
    set_buffer_reserve_limit(0);
    assert_given_back(before, "limit lowered to 0");

    set_buffer_reserve_limit(1 << 30);
    leave_idle();
    let before = resident();
    std::thread::sleep(QUIET); // no call into the library
    assert_given_back(before, "quiet process");

    // A forked child has no sweeper of its parent's: it gets one of its own with its first
    // buffer, of any size.
    leave_idle();
    // SAFETY: the child allocates, sleeps and leaves with `_exit`.
    let child = unsafe { libc::fork() };
    assert!(child >= 0);
    if child == 0 {
        let held = buffer_reserve_stats().idle_bytes;
        drop(AlignedBuf::new(100, page_size()));
        std::thread::sleep(QUIET);
        let left = buffer_reserve_stats().idle_bytes;
        // SAFETY: leaving the child without running the parent's destructors.
        unsafe { libc::_exit(if held > 0 && left == 0 { 0 } else { 1 }) };
    }
    let mut status = 0;
    // SAFETY: our own child.
    unsafe { libc::waitpid(child, &mut status, 0) };
    assert!(
        libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
        "the forked child kept its idle memory"
    );
}
