// tests/fork_globals_297.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Fork safety of the crate's process-global state (#297): each test builds the state in the
//! parent, forks, and proves the CHILD can still use it (a child that waits for threads of the
//! parent hangs: `in_child` reports where it hangs with gdb, kills it after 20 s and fails).
//!
//! Own test binary on purpose (like `oplog_lifecycle_fork_*`): `fork()` in a process whose other
//! threads are running unrelated tests can leave a lock of THIS process held in the child
//! (an unrelated test inside `std::env::set_var` holds std's env lock, for example), which is a
//! property of the test harness, not of the code under test. The tests here run one at a time.
#![cfg(unix)]

use rayon::prelude::*;
use std::sync::Mutex;

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// Run `f` in a forked child; 0 = it returned true, -9 = it hung, other = failed/signalled.
fn in_child(f: impl FnOnce() -> bool) -> i32 {
    // SAFETY: the child runs the closure and `_exit`s.
    let pid = unsafe { libc::fork() };
    if pid == 0 {
        // Let the parent attach gdb to a hung child (ptrace_scope=1 forbids it otherwise).
        unsafe { libc::prctl(0x5961_6d61, libc::c_ulong::MAX, 0, 0, 0) };
        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or(false);
        unsafe { libc::_exit(if ok { 0 } else { 1 }) };
    }
    let mut status = 0;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    loop {
        if unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) } == pid {
            break;
        }
        if std::time::Instant::now() > deadline {
            if let Ok(out) = std::process::Command::new("gdb")
                .args([
                    "-p",
                    &pid.to_string(),
                    "-batch",
                    "-ex",
                    "thread apply all bt 25",
                ])
                .output()
            {
                eprintln!(
                    "HUNG fork child {pid}:\n{}",
                    String::from_utf8_lossy(&out.stdout)
                );
            }
            unsafe { libc::kill(pid, libc::SIGKILL) };
            unsafe { libc::waitpid(pid, &mut status, 0) };
            return -9;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    if libc::WIFEXITED(status) {
        libc::WEXITSTATUS(status)
    } else {
        -(libc::WTERMSIG(status))
    }
}

/// A parallel fill that must run on s3dlio's pool; returns (checksum << 1) | on_pool.
fn par_sum() -> u64 {
    s3dlio::s3_client::with_rayon_pool(|| {
        let on_pool = rayon::current_thread_index().is_some();
        let mut v = vec![1u8; 8 << 20];
        v.par_chunks_mut(1 << 20).for_each(|c| c[0] = 2);
        (v.iter().map(|&b| u64::from(b)).sum::<u64>() << 1) | u64::from(on_pool)
    })
}

#[test]
fn the_global_runtime_is_rebuilt_in_a_fork_child() {
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let run =
        |v: i32| s3dlio::s3_client::run_on_global_rt(async move { Ok::<_, anyhow::Error>(v) });
    assert_eq!(run(42).expect("parent"), 42);
    let status = in_child(|| run(7).ok() == Some(7));
    assert_eq!(
        status, 0,
        "child status {status}: the global runtime must work in a fork child"
    );
    assert_eq!(run(1).expect("the parent is unaffected"), 1);
}

#[test]
fn the_rayon_pool_is_rebuilt_in_a_fork_child_with_the_size_configured_there() {
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // The parent's pool has whatever size it was first built with (this process runs several
    // tests, in any order); it is not 2.
    s3dlio::s3_client::configure_thread_pools(3);
    let parent = par_sum();
    assert_eq!(parent & 1, 1, "runs on s3dlio's pool");
    let parent_threads = s3dlio::s3_client::rayon_pool_threads();
    assert_ne!(parent_threads, 2);
    let status = in_child(|| {
        // Configuring builds nothing: the child's pool is built by its first parallel call, with
        // the size configured IN THE CHILD, so it is a different pool from the inherited one.
        s3dlio::s3_client::configure_thread_pools(2);
        let r = par_sum();
        r == parent && s3dlio::s3_client::rayon_pool_threads() == 2
    });
    assert_eq!(status, 0, "child status {status}");
    assert_eq!(
        s3dlio::s3_client::rayon_pool_threads(),
        parent_threads,
        "the parent keeps its pool"
    );
    assert_eq!(par_sum(), parent);
}

#[test]
fn one_shot_data_generation_works_in_a_fork_child() {
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // dgen-data's one-shot generator uses rayon's pool of the calling context: ours.
    let n = |size| s3dlio::data_gen_alt::generate_controlled_data_alt(size, 1, 1, None).len();
    assert_eq!(n(24 << 20), 24 << 20);
    let status = in_child(|| n(24 << 20) == 24 << 20);
    assert_eq!(status, 0, "child status {status}");
}

#[test]
fn the_in_place_fill_and_the_npz_builder_work_in_a_fork_child() {
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let fill = || {
        let mut b = vec![0u8; 16 << 20];
        s3dlio::data_gen::fill_controlled_data(&mut b, 1, 1);
        b.len()
    };
    let npz = || {
        s3dlio::data_formats::npz::generate_npz_bytes_raw(&[1024, 1024, 8], "<f4", 1)
            .map(|v| v.len())
            .unwrap_or(0)
    };
    assert_eq!(fill(), 16 << 20);
    assert!(npz() > 8 << 20);
    let status = in_child(|| fill() == 16 << 20 && npz() > 8 << 20);
    assert_eq!(status, 0, "child status {status}");
}

#[test]
fn a_streaming_generator_works_in_a_fork_child_of_a_process_that_used_one() {
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // dgen-data has a thread pool of its own, which the parent builds with a first large call (one of 32 MiB or more). The
    // child's generator must not wait on it, and it must have threads of its own: only the forking thread exists there.
    const LARGE: usize = 64 << 20;
    let fill_all = || {
        let mut g = s3dlio::data_gen_alt::ObjectGenAlt::new(LARGE, 1, 1);
        let mut buf = vec![0u8; LARGE];
        g.fill_chunk(&mut buf)
    };
    let threads = || std::fs::read_dir("/proc/self/task").map_or(0, |d| d.count());
    assert_eq!(fill_all(), LARGE);
    let status = in_child(|| {
        let before = threads();
        fill_all() == LARGE
            && (cfg!(not(target_os = "linux"))
                || s3dlio::data_gen_alt::total_cpus() < 2
                || threads() > before)
    });
    assert_eq!(status, 0, "child status {status}");
}

// ---------------------------------------------------------------------------------------------
// The ForkCell / Guarded contract itself, through the public API (these fork, so they live here
// and not in the lib test binary, see the module comment).
// ---------------------------------------------------------------------------------------------

use s3dlio::fork_guard::{ForkCell, Guarded};
use std::sync::atomic::{AtomicUsize, Ordering};

/// A fork child never sees the value its parent built: it builds its own (RED before the fix:
/// the child got the parent's value, whose threads do not exist there).
#[test]
fn a_fork_child_rebuilds_instead_of_inheriting() {
    static CELL: ForkCell<u64> = ForkCell::new();
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    s3dlio::fork_guard::register();
    let parent_value = *CELL.get_or_init(|| 1);
    assert_eq!(CELL.get(), Some(&1));
    let status = in_child(|| {
        let inherited = CELL.get().is_some(); // must be None: the epoch moved
        let abandoned = CELL.holds_inherited();
        let rebuilt = *CELL.get_or_init(|| 2);
        !inherited && abandoned && parent_value == 1 && rebuilt == 2 && CELL.get() == Some(&2)
    });
    assert_eq!(status, 0, "child status {status}");
    assert_eq!(CELL.get(), Some(&1), "the parent keeps its own value");
}

/// The inherited value is never dropped in the child (a runtime's drop would join threads that
/// do not exist).
#[test]
fn the_inherited_value_is_leaked_not_dropped_in_the_child() {
    static DROPS: AtomicUsize = AtomicUsize::new(0);
    struct D;
    impl Drop for D {
        fn drop(&mut self) {
            DROPS.fetch_add(1, Ordering::SeqCst);
        }
    }
    static CELL: ForkCell<D> = ForkCell::new();
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    s3dlio::fork_guard::register();
    CELL.get_or_init(|| D);
    let status = in_child(|| {
        CELL.get_or_init(|| D);
        DROPS.load(Ordering::SeqCst) == 0
    });
    assert_eq!(status, 0);
    assert_eq!(DROPS.load(Ordering::SeqCst), 0);
}

/// The real shape: a parent thread is inside `init` when the fork happens; the child, in which
/// that thread does not exist, must not wait for it.
#[test]
fn a_fork_while_a_parent_thread_is_inside_init() {
    static CELL: ForkCell<u32> = ForkCell::new();
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    s3dlio::fork_guard::register();
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
    let builder = std::thread::spawn(move || {
        *CELL.get_or_init(|| {
            entered_tx.send(()).unwrap();
            let _ = go_rx.recv();
            5
        })
    });
    entered_rx.recv().unwrap();
    // The builder holds the claim now; fork.
    let status = in_child(|| *CELL.get_or_init(|| 6) == 6);
    go_tx.send(()).unwrap();
    assert_eq!(builder.join().unwrap(), 5);
    assert_eq!(status, 0, "child must not wait for the ancestor's builder");
    assert_eq!(CELL.get(), Some(&5));
}

/// An object created before the fork is refused in the child, and dropping it there runs no
/// destructor (the no-drop rule); in the parent it still works and drops normally.
#[test]
fn an_inherited_object_is_refused_and_never_dropped_in_the_child() {
    static DROPS: AtomicUsize = AtomicUsize::new(0);
    struct D;
    impl Drop for D {
        fn drop(&mut self) {
            DROPS.fetch_add(1, Ordering::SeqCst);
        }
    }
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let obj = std::cell::Cell::new(Some(Guarded::new(D)));
    let status = in_child(|| {
        let g = obj.take().expect("the object");
        let refused = g.get().is_err() && g.is_inherited();
        let own = Guarded::new(std::sync::Arc::new(1)).clone();
        drop(g);
        drop(own);
        refused && DROPS.load(Ordering::SeqCst) == 0
    });
    assert_eq!(status, 0);
    assert_eq!(
        DROPS.load(Ordering::SeqCst),
        0,
        "the parent still owns the object"
    );
    let g = obj.take().expect("the parent's object");
    assert!(g.get().is_ok(), "usable in the parent");
    drop(g);
    assert_eq!(
        DROPS.load(Ordering::SeqCst),
        1,
        "the parent drops its own normally"
    );
}
