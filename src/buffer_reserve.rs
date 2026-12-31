// src/buffer_reserve.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>

//! The process-wide reserve of page-aligned allocations behind [`AlignedBuf`].
//!
//! A large new buffer costs a page fault for every page of it, which for a read of some MiB is
//! more than the read. So a dropped buffer's memory is kept here and given to the next one of a
//! near size. Nothing is ever waited for: an empty reserve, or a busy one, means an ordinary
//! allocation, and a caller keeps its buffers as long as it likes.
//!
//! * Sizes from [`MIN_BYTES`] to [`MAX_BYTES`], rounded up to a class at most a quarter larger.
//! * At most [`limit_bytes`] kept idle. Memory idle for [`IDLE`] is freed and handed back to the
//!   system by a thread that runs only while something is idle.
//! * Sharded and only ever `try_lock`ed, so a forked child that inherits a locked shard
//!   allocates normally instead of blocking.
//! * The content of a recycled buffer is the last owner's: [`AlignedBuf`] treats it as
//!   uninitialised.
//!
//! [`AlignedBuf`]: crate::memory::AlignedBuf

use crate::constants::{
    ENV_BUFFER_RESERVE_MB, HUGE_PAGE_BYTES, RESERVE_IDLE_SECS, RESERVE_LIMIT_BYTES,
    RESERVE_MAX_BYTES, RESERVE_MEMORY_SHARE, RESERVE_MIN_BYTES, RESERVE_SHARDS, RESERVE_SWEEP_SECS,
};
use crate::memory::{aligned_alloc, aligned_free};
use std::cell::Cell;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, TryLockError};
use std::time::{Duration, Instant};

pub(crate) const MIN_BYTES: usize = RESERVE_MIN_BYTES;
pub(crate) const MAX_BYTES: usize = RESERVE_MAX_BYTES;
const IDLE: Duration = Duration::from_secs(RESERVE_IDLE_SECS);
const SWEEP_EVERY: Duration = Duration::from_secs(RESERVE_SWEEP_SECS);

/// Classes per doubling of the size: the next class is at most `1/STEPS` larger.
const STEPS: usize = 4;
/// Exponent of the power of two below [`MIN_BYTES`].
const FIRST_OCTAVE: u32 = MIN_BYTES.trailing_zeros() - 1;
const CLASSES: usize =
    (MAX_BYTES.trailing_zeros() - MIN_BYTES.trailing_zeros()) as usize * STEPS + 1;

/// A size class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Class {
    index: u8,
    pub(crate) bytes: usize,
}

impl Class {
    /// The class that serves a buffer of `len` bytes, if the reserve serves that size.
    pub(crate) fn of(len: usize) -> Option<Self> {
        if !(MIN_BYTES..=MAX_BYTES).contains(&len) {
            return None;
        }
        // `len` is in `(base, 2 * base]`.
        let octave = (len - 1).ilog2();
        let base = 1usize << octave;
        let step = base / STEPS;
        let n = (len - base).div_ceil(step);
        let index = (octave - FIRST_OCTAVE) as usize * STEPS + n - STEPS;
        Some(Self {
            index: index as u8,
            bytes: base + n * step,
        })
    }

    /// What every allocation of this class is aligned to: a huge page where one fits, else a
    /// page.
    pub(crate) fn align(self) -> usize {
        if self.bytes >= HUGE_PAGE_BYTES {
            HUGE_PAGE_BYTES
        } else {
            crate::memory::page_size()
        }
    }
}

struct Idle {
    ptr: NonNull<u8>,
    class: Class,
    since: Instant,
}

// SAFETY: an idle allocation is owned by whoever holds the entry.
unsafe impl Send for Idle {}

impl Idle {
    fn free(self) {
        // SAFETY: allocated with this class's size and alignment, and owned by this entry.
        unsafe { aligned_free(self.ptr, self.class.bytes, self.class.align()) };
    }
}

/// One stack per class: the last given is the first taken (its pages are the warmest), and the
/// first in each is the oldest.
struct Shard {
    idle: [Vec<Idle>; CLASSES],
}

pub(crate) struct Reserve {
    shards: [Mutex<Shard>; RESERVE_SHARDS],
    idle_bytes: AtomicUsize,
    reused: AtomicU64,
    last_sweep: Mutex<Option<Instant>>,
}

/// The lock if it is free now; a poisoned one is as good as any.
fn try_lock<T>(mutex: &Mutex<T>) -> Option<MutexGuard<'_, T>> {
    match mutex.try_lock() {
        Ok(guard) => Some(guard),
        Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

/// Where this thread starts looking.
fn home_shard() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static HOME: Cell<usize> = const { Cell::new(usize::MAX) };
    }
    // `try_with`: buffers are also dropped while a thread's locals are torn down.
    HOME.try_with(|home| {
        if home.get() == usize::MAX {
            home.set(NEXT.fetch_add(1, Ordering::Relaxed) % RESERVE_SHARDS);
        }
        home.get()
    })
    .unwrap_or(0)
}

impl Reserve {
    pub(crate) const fn new() -> Self {
        Self {
            shards: [const {
                Mutex::new(Shard {
                    idle: [const { Vec::new() }; CLASSES],
                })
            }; RESERVE_SHARDS],
            idle_bytes: AtomicUsize::new(0),
            reused: AtomicU64::new(0),
            last_sweep: Mutex::new(None),
        }
    }

    /// The shards that are free now, this thread's first.
    fn free_shards(&self) -> impl Iterator<Item = MutexGuard<'_, Shard>> {
        let home = home_shard();
        (0..RESERVE_SHARDS).filter_map(move |i| try_lock(&self.shards[(home + i) % RESERVE_SHARDS]))
    }

    /// An idle allocation of `class`, now the caller's.
    pub(crate) fn take(&self, class: Class, now: Instant) -> Option<NonNull<u8>> {
        self.sweep(now);
        let found = self
            .free_shards()
            .find_map(|mut shard| shard.idle[class.index as usize].pop())?;
        self.idle_bytes.fetch_sub(class.bytes, Ordering::Relaxed);
        self.reused.fetch_add(1, Ordering::Relaxed);
        Some(found.ptr)
    }

    /// Keep the allocation `ptr` of `class`, if there is room within `limit`. `false`: it is
    /// still the caller's, to free.
    pub(crate) fn give(&self, class: Class, ptr: NonNull<u8>, limit: usize, now: Instant) -> bool {
        self.sweep(now);
        if class.bytes > limit {
            return false;
        }
        let claim = || {
            let mut held = self.idle_bytes.load(Ordering::Relaxed);
            while held.saturating_add(class.bytes) <= limit {
                match self.idle_bytes.compare_exchange_weak(
                    held,
                    held + class.bytes,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => return true,
                    Err(seen) => held = seen,
                }
            }
            false
        };
        // Full: make room by freeing what has waited longest, of other sizes.
        while !claim() {
            if !self.evict_oldest(Some(class)) {
                return false;
            }
        }
        let Some(mut shard) = self.free_shards().next() else {
            self.idle_bytes.fetch_sub(class.bytes, Ordering::Relaxed);
            return false;
        };
        shard.idle[class.index as usize].push(Idle {
            ptr,
            class,
            since: now,
        });
        true
    }

    /// Free the oldest idle allocation of a class other than `keep`, in the first free shard
    /// that has one.
    fn evict_oldest(&self, keep: Option<Class>) -> bool {
        let victim = self.free_shards().find_map(|mut shard| {
            let (stack, _) = shard
                .idle
                .iter()
                .enumerate()
                .filter(|(i, _)| keep.is_none_or(|k| *i != k.index as usize))
                .filter_map(|(i, stack)| stack.first().map(|e| (i, e.since)))
                .min_by_key(|&(_, since)| since)?;
            Some(shard.idle[stack].remove(0))
        });
        match victim {
            Some(entry) => {
                self.idle_bytes
                    .fetch_sub(entry.class.bytes, Ordering::Relaxed);
                entry.free();
                true
            }
            None => false,
        }
    }

    /// Free the oldest until no more than `limit` bytes are idle. `true` if any were freed.
    fn trim_to(&self, limit: usize) -> bool {
        let mut freed = false;
        while self.idle_bytes() > limit && self.evict_oldest(None) {
            freed = true;
        }
        freed
    }

    /// Free what has been idle too long, at most once every [`SWEEP_EVERY`].
    fn sweep(&self, now: Instant) {
        {
            let Some(mut last) = try_lock(&self.last_sweep) else {
                return;
            };
            if last.is_some_and(|at| now.saturating_duration_since(at) < SWEEP_EVERY) {
                return;
            }
            *last = Some(now);
        }
        self.free_expired(now);
    }

    /// Free everything that has been idle for [`IDLE`]; `true` if anything was.
    fn free_expired(&self, now: Instant) -> bool {
        if self.idle_bytes.load(Ordering::Relaxed) == 0 {
            return false;
        }
        let mut old = Vec::new();
        for mut shard in self.free_shards() {
            for stack in &mut shard.idle {
                let n = stack.partition_point(|e| now.saturating_duration_since(e.since) >= IDLE);
                old.extend(stack.drain(..n));
            }
        }
        let freed = !old.is_empty();
        // Freed with no shard locked.
        for entry in old {
            self.idle_bytes
                .fetch_sub(entry.class.bytes, Ordering::Relaxed);
            entry.free();
        }
        freed
    }

    pub(crate) fn idle_bytes(&self) -> usize {
        self.idle_bytes.load(Ordering::Relaxed)
    }

    pub(crate) fn reused(&self) -> u64 {
        self.reused.load(Ordering::Relaxed)
    }
}

pub(crate) static RESERVE: Reserve = Reserve::new();

/// `fork epoch + 1` of the process whose sweeper thread is running (0: none). A forked child
/// inherits the value of its parent, which is not its own.
static SWEEPER: AtomicU64 = AtomicU64::new(0);

/// Called with every buffer made or dropped, whatever its size: while something is idle there is
/// a thread to give it back. With nothing idle this is one load.
pub(crate) fn tick() {
    if RESERVE.idle_bytes.load(Ordering::Relaxed) == 0 {
        return;
    }
    let me = crate::fork_guard::epoch() + 1;
    let seen = SWEEPER.load(Ordering::Relaxed);
    if seen != me {
        start_sweeper(seen);
    }
}

fn start_sweeper(seen: u64) {
    // So that a child forked from here on knows the thread is not its own.
    crate::fork_guard::register();
    let me = crate::fork_guard::epoch() + 1;
    if SWEEPER
        .compare_exchange(seen, me, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    // Detached: it holds nothing that the end of the process has to wait for.
    let started = std::thread::Builder::new()
        .name("s3dlio-reserve".into())
        .spawn(move || sweep_until_empty(me));
    if started.is_err() {
        SWEEPER.store(0, Ordering::Relaxed);
    }
}

/// The sweeper: looks every [`SWEEP_EVERY`] and ends when nothing is idle.
fn sweep_until_empty(me: u64) {
    loop {
        std::thread::sleep(SWEEP_EVERY);
        let expired = RESERVE.free_expired(Instant::now());
        let over = RESERVE.trim_to(limit_bytes());
        if expired || over {
            release_to_system();
        }
        if RESERVE.idle_bytes() == 0 {
            SWEEPER.store(0, Ordering::Relaxed);
            // Something given back between the two lines above gets its own look.
            if RESERVE.idle_bytes() == 0
                || SWEEPER
                    .compare_exchange(0, me, Ordering::Relaxed, Ordering::Relaxed)
                    .is_err()
            {
                return;
            }
        }
    }
}

/// Freed memory may stay with the allocator, in its arenas: ask it to give the pages back.
fn release_to_system() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: no preconditions; it takes the allocator's own locks.
    unsafe {
        libc::malloc_trim(0);
    }
}

/// The bound, once known (`usize::MAX`: not yet).
static LIMIT: AtomicUsize = AtomicUsize::new(usize::MAX);

/// Set the bound, in place of the environment's; 0 turns the reserve off. Idle memory beyond the
/// new bound is freed now.
pub(crate) fn set_limit_bytes(bytes: usize) {
    LIMIT.store(bytes.min(usize::MAX - 1), Ordering::Relaxed);
    if RESERVE.trim_to(bytes) {
        release_to_system();
    }
}

/// The most that is kept idle: `S3DLIO_BUFFER_RESERVE_MB` if set (0 turns the reserve off), else
/// [`RESERVE_LIMIT_BYTES`] or 1/[`RESERVE_MEMORY_SHARE`] of the memory, whichever is less.
pub(crate) fn limit_bytes() -> usize {
    // Computed on first use; computing it twice gives the same. No lock: see the fork note.
    let known = LIMIT.load(Ordering::Relaxed);
    if known != usize::MAX {
        return known;
    }
    crate::dotenv::apply();
    let set = std::env::var(ENV_BUFFER_RESERVE_MB).ok();
    let limit = parse_limit(set.as_deref(), memory_bytes());
    LIMIT.store(limit, Ordering::Relaxed);
    limit
}

fn parse_limit(set: Option<&str>, memory: usize) -> usize {
    let by_default = RESERVE_LIMIT_BYTES.min(memory / RESERVE_MEMORY_SHARE);
    match set.map(str::trim) {
        None | Some("") => by_default,
        Some(value) => match value.parse::<usize>() {
            Ok(mib) => mib.saturating_mul(1 << 20).min(usize::MAX - 1),
            Err(_) => {
                tracing::warn!(
                    "{ENV_BUFFER_RESERVE_MB}={value:?} is not a number of MiB: using the default"
                );
                by_default
            }
        },
    }
}

/// The smallest memory limit set on the process's control group or on any group above it.
/// `proc_cgroup` is the text of `/proc/self/cgroup`, `mount` where the groups are mounted. A group
/// that cannot be read (in a container the path may name the host's) is passed over.
fn cgroup_limit(proc_cgroup: &str, mount: &std::path::Path) -> Option<usize> {
    proc_cgroup
        .lines()
        .filter_map(|line| {
            let mut fields = line.splitn(3, ':');
            let (id, controllers, group) = (fields.next()?, fields.next()?, fields.next()?);
            let (top, files): (_, &[&str]) = if id == "0" && controllers.is_empty() {
                (mount.to_path_buf(), &["memory.max", "memory.high"])
            } else if controllers.split(',').any(|c| c == "memory") {
                (mount.join("memory"), &["memory.limit_in_bytes"])
            } else {
                return None;
            };
            let mut dir = top.join(group.trim_start_matches('/'));
            let mut least: Option<usize> = None;
            loop {
                for limit in files.iter().filter_map(|f| read_limit(&dir.join(f))) {
                    least = Some(least.map_or(limit, |l| l.min(limit)));
                }
                if dir == top || !dir.pop() {
                    return least;
                }
            }
        })
        .min()
}

fn read_limit(path: &std::path::Path) -> Option<usize> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// The memory of the machine, or of the control group if that is less; 0 if unknown.
fn memory_bytes() -> usize {
    #[cfg(unix)]
    let machine = {
        // SAFETY: sysconf has no preconditions.
        let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
        usize::try_from(pages)
            .unwrap_or(0)
            .saturating_mul(crate::memory::page_size())
    };
    #[cfg(not(unix))]
    let machine = 0;
    let group = std::fs::read_to_string("/proc/self/cgroup")
        .ok()
        .and_then(|own| cgroup_limit(&own, std::path::Path::new("/sys/fs/cgroup")));
    group.map_or(machine, |limit| limit.min(machine))
}

/// A new allocation of `class`, huge pages asked for the `len` bytes that will be used.
pub(crate) fn allocate(class: Class, len: usize) -> Option<NonNull<u8>> {
    let ptr = aligned_alloc(class.bytes, class.align(), false)?;
    if class.align() == HUGE_PAGE_BYTES {
        crate::memory::advise_huge_pages(ptr.as_ptr(), len);
    }
    Some(ptr)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;

    fn class(len: usize) -> Class {
        Class::of(len).unwrap()
    }

    fn give(r: &Reserve, len: usize, limit: usize, now: Instant) -> bool {
        let c = class(len);
        let ptr = allocate(c, len).unwrap();
        let kept = r.give(c, ptr, limit, now);
        if !kept {
            Idle {
                ptr,
                class: c,
                since: now,
            }
            .free();
        }
        kept
    }

    fn take(r: &Reserve, len: usize, now: Instant) -> bool {
        let c = class(len);
        r.take(c, now)
            .map(|ptr| {
                Idle {
                    ptr,
                    class: c,
                    since: now,
                }
                .free()
            })
            .is_some()
    }

    /// A control group tree of files, and what `/proc/self/cgroup` says of the process.
    fn limit_in(files: &[(&str, &str)], proc_cgroup: &str) -> Option<usize> {
        let mount = tempfile::tempdir().unwrap();
        for (file, content) in files {
            let path = mount.path().join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, format!("{content}\n")).unwrap();
        }
        cgroup_limit(proc_cgroup, mount.path())
    }

    #[test]
    fn the_smallest_limit_from_the_process_s_group_up_counts() {
        let v2 = "0::/user.slice/a.scope\n";
        let files = [
            ("memory.max", "max"),
            ("user.slice/memory.max", "8000"),
            ("user.slice/a.scope/memory.max", "2000"),
        ];
        assert_eq!(limit_in(&files, v2), Some(2000), "its own group");
        let files = [
            ("user.slice/memory.max", "3000"),
            ("user.slice/a.scope/memory.max", "max"),
        ];
        assert_eq!(limit_in(&files, v2), Some(3000), "a group above");
        let files = [
            ("user.slice/a.scope/memory.max", "9000"),
            ("user.slice/a.scope/memory.high", "1000"),
        ];
        assert_eq!(limit_in(&files, v2), Some(1000), "memory.high");
        let v1 = "5:cpu:/other\n9:memory:/docker/x\n";
        let files = [
            ("memory/memory.limit_in_bytes", "7000"),
            ("memory/docker/x/memory.limit_in_bytes", "4000"),
        ];
        assert_eq!(limit_in(&files, v1), Some(4000), "v1");
        // A container that sees its group as the root of the tree.
        let files = [("memory/memory.limit_in_bytes", "5000")];
        assert_eq!(limit_in(&files, v1), Some(5000), "v1, seen from inside");
        assert_eq!(limit_in(&[("memory.max", "6000")], "0::/\n"), Some(6000));
        assert_eq!(limit_in(&[], v2), None);
    }

    #[test]
    fn a_class_is_never_more_than_a_quarter_larger() {
        assert_eq!(Class::of(MIN_BYTES - 1), None);
        assert_eq!(Class::of(MAX_BYTES + 1), None);
        let mut last = None;
        let mut len = MIN_BYTES;
        while len <= MAX_BYTES {
            let c = class(len);
            assert!(
                c.bytes >= len && c.bytes - len <= len / STEPS,
                "{len} {c:?}"
            );
            assert_eq!(class(c.bytes), c, "a class serves its own size");
            assert!((c.index as usize) < CLASSES);
            if let Some(last) = last {
                assert!(c == last || (c.index == last.index + 1 && c.bytes > last.bytes));
            }
            last = Some(c);
            len += 4096;
        }
        assert_eq!(class(MAX_BYTES).index as usize, CLASSES - 1);
        assert_eq!(class(MIN_BYTES).bytes, MIN_BYTES);
    }

    #[test]
    fn no_more_than_the_limit_is_kept_and_new_sizes_push_out_old_ones() {
        let r = Reserve::new();
        let now = Instant::now();
        for _ in 0..4 {
            give(&r, MIB, 3 * MIB, now);
        }
        assert_eq!(r.idle_bytes(), 3 * MIB);
        assert!(!give(&r, 4 * MIB, 3 * MIB, now), "larger than the limit");
        assert!(give(&r, 2 * MIB, 3 * MIB, now));
        assert_eq!(r.idle_bytes(), 3 * MIB);
        assert!(take(&r, 2 * MIB, now) && take(&r, MIB, now));
        assert!(!take(&r, MIB, now));
        assert_eq!(r.idle_bytes(), 0);
        assert!(!give(&r, MIB, 0, now), "0 is off");
    }

    #[test]
    fn what_is_idle_too_long_goes_back_to_the_system() {
        let r = Reserve::new();
        let now = Instant::now();
        give(&r, MIB, 8 * MIB, now);
        give(&r, 2 * MIB, 8 * MIB, now + IDLE - SWEEP_EVERY);
        assert_eq!(r.idle_bytes(), 3 * MIB);
        assert!(!take(&r, MIB, now + IDLE));
        assert_eq!(r.idle_bytes(), 2 * MIB, "only the old one");
        assert!(take(&r, 2 * MIB, now + IDLE));
    }

    #[test]
    fn the_limit_is_a_share_of_the_memory_unless_set() {
        let gib = 1 << 30;
        assert_eq!(parse_limit(None, 16 * gib), 16 * gib / RESERVE_MEMORY_SHARE);
        assert_eq!(parse_limit(None, 1024 * gib), RESERVE_LIMIT_BYTES);
        assert_eq!(parse_limit(Some("0"), 16 * gib), 0);
        assert_eq!(parse_limit(Some("64"), 16 * gib), 64 * MIB);
        assert_eq!(parse_limit(Some("lots"), 1024 * gib), RESERVE_LIMIT_BYTES);
        assert_eq!(parse_limit(None, 0), 0, "memory unknown: off");
    }

    /// A child forked while shards are locked must not block on them.
    #[cfg(unix)]
    #[test]
    fn a_forked_child_does_not_block_on_a_locked_shard() {
        static R: Reserve = Reserve::new();
        let now = Instant::now();
        give(&R, MIB, 8 * MIB, now);
        let held: Vec<_> = R.shards.iter().map(|s| s.lock().unwrap()).collect();
        let sweeping = R.last_sweep.lock().unwrap();
        // SAFETY: the child only takes and gives (try_lock and malloc) and leaves by `_exit`.
        let child = unsafe { libc::fork() };
        assert!(child >= 0);
        if child == 0 {
            let c = class(MIB);
            let none = R.take(c, now).is_none();
            let kept = allocate(c, MIB).is_some_and(|p| R.give(c, p, 8 * MIB, now));
            // SAFETY: nothing to unwind in the child.
            unsafe { libc::_exit(if none && !kept { 0 } else { 1 }) };
        }
        let started = Instant::now();
        let mut status = 0;
        // SAFETY: `child` is our child.
        while unsafe { libc::waitpid(child, &mut status, libc::WNOHANG) } == 0 {
            if started.elapsed() > Duration::from_secs(20) {
                // SAFETY: our own child.
                unsafe { libc::kill(child, libc::SIGKILL) };
                panic!("the child blocked");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        drop((held, sweeping));
        assert!(
            libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
            "{status}"
        );
    }
}
