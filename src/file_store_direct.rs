// src/file_store_direct.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>

use crate::checksum::Crc32c;
use crate::memory::{
    check_caller_buffer, page_size, AlignedAllocError, AlignedBuf, BufferPool, BufferPoolConfig,
    UnalignedPolicy,
};
use crate::object_store::WriterOptions;
use crate::range_engine_generic::{RangeEngine, RangeEngineConfig};
use crate::runtime_support::blocking_io;
use anyhow::{bail, Result};
use async_trait::async_trait;
use bytes::{Bytes, BytesMut};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::fs;
use tracing::{debug, info, trace, warn};

use crate::constants::{
    DEFAULT_DIRECTIO_RANGE_ENGINE_THRESHOLD, DEFAULT_DIRECT_IO_WRITER_STAGING_SIZE,
    MAX_SINGLE_IO_BYTES,
};
use crate::object_store::{
    CompressionConfig, HeadMetadata, ObjectMetadata, ObjectStore, ObjectWriter, ReceiveProgress,
    TransferReport,
};

/// Configuration options for FileSystem operations
///
/// **DirectIO Performance Characteristics**:
/// - O_DIRECT bypasses page cache - already very fast for sequential reads
/// - Range parallelism provides **limited benefit** compared to network storage
/// - Alignment overhead (page-size rounding) adds complexity
/// - Expected improvement: 20-40% vs 30-50% for network storage
/// - **Recommendation**: Higher thresholds (16-32MB) and lower concurrency (8-16)
#[derive(Debug, Clone)]
pub struct FileSystemConfig {
    /// Enable O_DIRECT I/O to bypass page cache (Linux/Unix only)
    pub direct_io: bool,
    /// Alignment of O_DIRECT buffers, lengths and offsets. `direct://` uses
    /// `max(alignment, system page size)`, rounded up to a power of two: a smaller value (0, 512)
    /// is raised to the page size, a larger one is kept.
    pub alignment: usize,
    /// Opt-out threshold for the WHOLE-OBJECT operations (`put`, `get`, `get_into`): with
    /// `direct_io` set, a non-empty object SMALLER than this many bytes is read and written with
    /// ordinary buffered I/O instead of O_DIRECT (through the page cache). It does not apply to
    /// the streaming writer (`DirectIOWriter`), which always writes every byte, including its
    /// unaligned tail, with O_DIRECT.
    ///
    /// Nothing falls back to buffered I/O (#318): where the filesystem refuses O_DIRECT, the
    /// operation fails with the OS error.
    ///
    /// **Default 0: every byte of a `direct://` object goes through O_DIRECT, however small.**
    /// A sub-block object is written zero-padded to one alignment unit from an aligned bounce
    /// buffer and then truncated back to its exact size (made durable by an fsync after the
    /// truncate when `sync_writes` is set); it is read with one O_DIRECT read of the rounded-up
    /// size (issue #296). Before 0.10.2 this field defaulted to the page size (or
    /// 64 KiB) and silently sent small objects through the page cache; set it to a non-zero
    /// value only to get that behaviour back on purpose. An empty object never needs a data
    /// transfer, so it is created with an ordinary write whatever this value is.
    pub min_io_size: usize,
    /// What `direct://` does with a source of `put`, or a destination of `get_into`, that does
    /// not start on a page. The constructors take it from `S3DLIO_DIRECT_IO_UNALIGNED`.
    pub unaligned_buffers: UnalignedPolicy,
    /// Enable O_SYNC for synchronous writes
    pub sync_writes: bool,
    /// Enable concurrent range downloads for large files
    /// Default: false (v0.9.6+) - DirectIO rarely benefits from range parallelism
    pub enable_range_engine: bool,
    /// Range engine configuration
    pub range_engine: RangeEngineConfig,
    /// Buffer pool for reusable aligned buffers (v0.9.9+)
    /// Eliminates allocation churn and improves performance by 15-20%
    pub buffer_pool: Option<Arc<BufferPool>>,
}

impl Default for FileSystemConfig {
    fn default() -> Self {
        // Get system page size for proper alignment
        let page_size = page_size();

        Self {
            direct_io: false,
            alignment: page_size,
            min_io_size: 0,
            unaligned_buffers: UnalignedPolicy::from_env(),
            sync_writes: false,
            enable_range_engine: false, // Disabled by default due to O_DIRECT seek overhead (v0.9.6+)
            range_engine: RangeEngineConfig {
                min_split_size: DEFAULT_DIRECTIO_RANGE_ENGINE_THRESHOLD,
                ..Default::default()
            },
            buffer_pool: None, // No pool by default (v0.9.9+)
        }
    }
}

impl FileSystemConfig {
    /// Create a new configuration with O_DIRECT enabled for AI/ML workloads
    pub fn direct_io() -> Self {
        let page_size = page_size();

        // Create buffer pool for DirectIO operations (v0.9.9+)
        // Pool size matches range concurrency to avoid blocking
        let buffer_pool = BufferPoolConfig {
            capacity: 32,                  // 32 buffers in pool
            buffer_size: 64 * 1024 * 1024, // 64MB per buffer (matches chunk_size)
            alignment: page_size,
        }
        .build()
        .ok();

        Self {
            direct_io: true,
            alignment: page_size,
            min_io_size: 0,
            unaligned_buffers: UnalignedPolicy::from_env(),
            sync_writes: false,
            enable_range_engine: false, // Disabled by default due to O_DIRECT seek overhead (v0.9.6+)
            // DirectIO: higher threshold (16MB), lower concurrency (16)
            range_engine: RangeEngineConfig {
                chunk_size: 64 * 1024 * 1024, // 64MB chunks
                max_concurrent_ranges: 16,    // Lower concurrency for O_DIRECT
                min_split_size: DEFAULT_DIRECTIO_RANGE_ENGINE_THRESHOLD,
                ..Default::default()
            },
            buffer_pool,
        }
    }

    /// Create a configuration optimized for high-performance AI/ML workloads
    pub fn high_performance() -> Self {
        let page_size = page_size();

        // Create buffer pool for high-performance DirectIO (v0.9.9+)
        let buffer_pool = BufferPoolConfig {
            capacity: 32,
            buffer_size: 64 * 1024 * 1024,
            alignment: page_size,
        }
        .build()
        .ok();

        Self {
            direct_io: true,
            alignment: page_size,
            min_io_size: 0,
            unaligned_buffers: UnalignedPolicy::from_env(),
            sync_writes: true,          // Ensure data hits storage
            enable_range_engine: false, // Disabled by default due to O_DIRECT seek overhead (v0.9.6+)
            // High performance: same as direct_io
            range_engine: RangeEngineConfig {
                chunk_size: 64 * 1024 * 1024,
                max_concurrent_ranges: 16,
                min_split_size: DEFAULT_DIRECTIO_RANGE_ENGINE_THRESHOLD,
                ..Default::default()
            },
            buffer_pool,
        }
    }
}

/// Get the system page size for proper O_DIRECT alignment
/// The alignment of every direct transfer: the configured one, raised to at least the system
/// page size and to a power of two. Devices with 4 KiB sectors refuse anything smaller.
pub(crate) fn direct_alignment(configured: usize) -> usize {
    let at_least_a_page = configured.max(page_size());
    at_least_a_page
        .checked_next_power_of_two()
        .unwrap_or_else(page_size)
}

/// The one check every O_DIRECT read and write passes: the buffer address, the length and the
/// file offset are multiples of the system page size. A call that is not is refused here with
/// `InvalidInput` and never sent.
pub(crate) fn check_direct_alignment(addr: usize, len: usize, offset: u64) -> std::io::Result<()> {
    static PAGE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let page = *PAGE.get_or_init(page_size);
    if addr.is_multiple_of(page) && len.is_multiple_of(page) && offset.is_multiple_of(page as u64) {
        return Ok(());
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        format!(
            "O_DIRECT call not sent: buffer address {addr:#x}, length {len} and file offset \
             {offset} must all be multiples of the page size ({page})"
        ),
    ))
}

/// Round `n` down to a multiple of `alignment`.
fn round_down(n: usize, alignment: usize) -> usize {
    n / alignment * alignment
}

/// Round `n` up to a multiple of `alignment`.
fn round_up(n: usize, alignment: usize) -> usize {
    n.div_ceil(alignment) * alignment
}

/// One planned I/O system call of an O_DIRECT transfer (issue #244).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DirectIoStep {
    /// Write `len` bytes straight from the caller's memory at `data[offset..]`, to file
    /// offset `offset`. Both the source address and `len` are alignment multiples.
    FromSource { offset: usize, len: usize },
    /// Copy `data_len` payload bytes (at `offset` in the payload and in the file) through
    /// the aligned bounce buffer, zero-fill it up to `io_len` (a multiple of the alignment)
    /// and transfer `io_len` bytes in one system call.
    ViaBounce {
        offset: usize,
        data_len: usize,
        io_len: usize,
    },
}

/// Plan the bounce-buffer transfers covering `len` bytes: consecutive steps of at most
/// `bounce_size` (rounded down to the alignment, never below one alignment unit); only the
/// last step can be shorter, and its `io_len` is padded up to the alignment.
fn plan_bounce_steps(len: usize, alignment: usize, bounce_size: usize) -> Vec<DirectIoStep> {
    let alignment = alignment.max(1);
    let bounce = round_down(bounce_size, alignment).max(alignment);
    let mut steps = Vec::with_capacity(len.div_ceil(bounce));
    let mut offset = 0;
    while offset < len {
        let data_len = (len - offset).min(bounce);
        steps.push(DirectIoStep::ViaBounce {
            offset,
            data_len,
            io_len: round_up(data_len, alignment),
        });
        offset += data_len;
    }
    steps
}

/// Plan an O_DIRECT write of `len` bytes whose first byte is at address `src_addr`.
///
/// * Source address aligned: the alignment-multiple prefix is written straight from the
///   caller's memory with no copy, as ONE step (split only at `max_single_io`, the kernel's
///   per-call limit); the unaligned tail, if any, is one zero-padded bounce block.
/// * Source address not aligned (O_DIRECT forbids using it): bounce-buffer-sized steps.
///
/// The caller truncates the file back to `len` afterwards, removing the tail padding.
pub(crate) fn plan_direct_write(
    len: usize,
    src_addr: usize,
    alignment: usize,
    bounce_size: usize,
    max_single_io: usize,
) -> Vec<DirectIoStep> {
    let alignment = alignment.max(1);
    if !src_addr.is_multiple_of(alignment) {
        return plan_bounce_steps(len, alignment, bounce_size);
    }
    let max_io = round_down(max_single_io, alignment).max(alignment);
    let aligned_len = round_down(len, alignment);
    let mut steps = Vec::new();
    let mut offset = 0;
    while offset < aligned_len {
        let step_len = (aligned_len - offset).min(max_io);
        steps.push(DirectIoStep::FromSource {
            offset,
            len: step_len,
        });
        offset += step_len;
    }
    if aligned_len < len {
        steps.push(DirectIoStep::ViaBounce {
            offset: aligned_len,
            data_len: len - aligned_len,
            io_len: alignment,
        });
    }
    steps
}

/// Process-wide counters of the `direct://` transfers that completed with O_DIRECT.
///
/// `direct://` never falls back to buffered I/O (#318): an O_DIRECT failure is returned to the
/// caller. The two `*_fallbacks` fields are kept because callers read them; they are always 0.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DirectIoCounters {
    /// PUTs completed with O_DIRECT writes.
    pub direct_puts: u64,
    /// Always 0: there is no buffered fallback.
    pub put_fallbacks: u64,
    /// GETs completed with O_DIRECT reads.
    pub direct_gets: u64,
    /// Always 0: there is no buffered fallback.
    pub get_fallbacks: u64,
}

static DIRECT_PUTS: AtomicU64 = AtomicU64::new(0);
static DIRECT_GETS: AtomicU64 = AtomicU64::new(0);

/// Count one `get_into` that was carried out with O_DIRECT reads.
pub(crate) fn note_direct_get() {
    DIRECT_GETS.fetch_add(1, Ordering::Relaxed);
}

/// Process-wide totals of the `direct://` transfers of the caller's memory (`put`, `get_into`)
/// that succeeded. Read them before and after a run. More may be added.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct DirectTransferCounters {
    /// Transfers.
    pub transfers: u64,
    /// Of them, those that copied because the caller's memory did not start on a page.
    pub copied_because_unaligned: u64,
}

static TRANSFERS: AtomicU64 = AtomicU64::new(0);
static COPIED_UNALIGNED: AtomicU64 = AtomicU64::new(0);

/// Count one successful transfer of the caller's memory.
fn note_transfer(copied_because_unaligned: bool) {
    TRANSFERS.fetch_add(1, Ordering::Relaxed);
    COPIED_UNALIGNED.fetch_add(u64::from(copied_because_unaligned), Ordering::Relaxed);
}

/// Snapshot of the process-wide [`DirectTransferCounters`].
pub fn direct_transfer_counters() -> DirectTransferCounters {
    DirectTransferCounters {
        transfers: TRANSFERS.load(Ordering::Relaxed),
        copied_because_unaligned: COPIED_UNALIGNED.load(Ordering::Relaxed),
    }
}

/// Snapshot of the process-wide [`DirectIoCounters`].
pub fn direct_io_counters() -> DirectIoCounters {
    DirectIoCounters {
        direct_puts: DIRECT_PUTS.load(Ordering::Relaxed),
        put_fallbacks: 0,
        direct_gets: DIRECT_GETS.load(Ordering::Relaxed),
        get_fallbacks: 0,
    }
}

/// One aligned O_DIRECT write to a new file in `dir`, which is removed again. The name is unique,
/// so probes running at once (also from other processes) do not meet.
#[cfg(unix)]
fn probe_direct_io(dir: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::OpenOptionsExt;
    static PROBES: AtomicU64 = AtomicU64::new(0);

    let since_epoch = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let probe = dir.join(format!(
        ".s3dlio-o_direct-probe-{}-{}-{}",
        std::process::id(),
        since_epoch.as_nanos(),
        PROBES.fetch_add(1, Ordering::Relaxed)
    ));
    let page = page_size();
    let block = AlignedBuf::new_zeroed(page, page).map_err(std::io::Error::other)?;
    let written = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(libc::O_DIRECT)
        .open(&probe)
        .and_then(|file| write_all_at(&file, block.as_slice(), 0));
    // `O_CREAT` can create the file although the open then fails: remove it in every case (but
    // never a file that was there before).
    if !matches!(&written, Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists) {
        let _ = std::fs::remove_file(&probe);
    }
    written
}

/// The error of a failed O_DIRECT transfer: the operation and the path, with the cause (and its
/// OS error number) kept underneath, so `{:#}` reads
/// "O_DIRECT write failed for /x/y: Invalid argument (os error 22)". A cancelled transfer is not
/// a failure of O_DIRECT and is passed through.
fn direct_failure(operation: &str, path: &Path, error: anyhow::Error) -> anyhow::Error {
    if crate::direct_bounce::is_cancelled(&error) {
        return error;
    }
    error.context(format!(
        "O_DIRECT {operation} failed for {}",
        path.display()
    ))
}

/// What a `direct://` transfer returns on a platform that has no O_DIRECT.
#[cfg(not(unix))]
fn direct_unsupported() -> anyhow::Error {
    anyhow::Error::new(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "O_DIRECT is not available on this platform",
    ))
}

#[cfg(test)]
thread_local! {
    /// fsync calls made by this thread's direct writers (test hook for issue #249).
    static SYNC_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Writes a direct writer made straight from the caller's memory (test hook).
    static FROM_CALLER_WRITES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// `fsync`, counted in tests.
fn sync_file(file: &std::fs::File) -> std::io::Result<()> {
    #[cfg(test)]
    SYNC_CALLS.with(|c| c.set(c.get() + 1));
    file.sync_all()
}

/// Write all of `buf` to an O_DIRECT file at `offset`. Every call passes
/// [`check_direct_alignment`].
///
/// A short write that stops off a page boundary goes on from the boundary before it, writing that
/// page again from the same memory, so that the kernel gives its own error (ENOSPC on a full
/// disk) or completes the write. Two such writes in a row that gain no page are an error.
#[cfg(unix)]
fn write_all_at(file: &std::fs::File, buf: &[u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    let page = page_size();
    let mut done = 0;
    // Where a short write has already gained nothing once.
    let mut stuck_at = None;
    while done < buf.len() {
        let rest = &buf[done..];
        let at = offset + done as u64;
        check_direct_alignment(rest.as_ptr() as usize, rest.len(), at)?;
        #[cfg(test)]
        let most = crate::direct_fault::on_io(
            file,
            crate::direct_fault::Op::Write,
            at,
            rest.as_ptr() as usize,
            rest.len(),
        )?;
        let written = file.write_at(rest, at);
        #[cfg(test)]
        let written = written.map(|n| n.min(most));
        match written {
            Ok(0) => return Err(std::io::ErrorKind::WriteZero.into()),
            Ok(n) if n == rest.len() => done += n,
            Ok(n) => {
                let next = round_down(done + n, page);
                if next == done && stuck_at.replace(done) == Some(done) {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::WriteZero,
                        format!("O_DIRECT write made no progress at byte {at}"),
                    ));
                }
                done = next;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(not(unix))]
fn write_all_at(file: &std::fs::File, buf: &[u8], offset: u64) -> std::io::Result<()> {
    use std::io::{Seek, SeekFrom, Write};
    let mut f = file;
    f.seek(SeekFrom::Start(offset))?;
    f.write_all(buf)
}

/// Allocation function used for bounce buffers (injectable so tests can simulate failure).
type AllocFn<'a> = &'a dyn Fn(usize, usize) -> Result<AlignedBuf, AlignedAllocError>;

/// PUT `data[base..]` through a private, per-call bounce buffer (the path for small objects, for
/// the benchmark's per-call strategy, and when the shared pool is unavailable). The buffer holds
/// one chunk; when it cannot be allocated the chunk size is halved (down to one alignment unit)
/// instead of aborting, and only then does this return an error. Chunks are copied and written one after the other.
#[cfg(unix)]
fn per_call_bounce_put(
    file: &std::fs::File,
    data: &[u8],
    base: usize,
    alignment: usize,
    bounce_size: usize,
    alloc: AllocFn<'_>,
    implicit: bool,
) -> Result<()> {
    let len = data.len() - base;
    let mut bounce_size = bounce_size;
    loop {
        let steps = plan_bounce_steps(len, alignment, bounce_size);
        let need = steps
            .iter()
            .filter_map(|s| match s {
                DirectIoStep::ViaBounce { io_len, .. } => Some(*io_len),
                DirectIoStep::FromSource { .. } => None,
            })
            .max()
            .unwrap_or(0);
        let mut buf = match alloc(need, alignment) {
            Ok(b) => {
                if implicit {
                    // The pool could not serve this PUT: counted, outside the pooled cap.
                    crate::direct_bounce::note_implicit_bounce(
                        crate::direct_bounce::Direction::Put,
                        need,
                    );
                }
                b
            }
            Err(e) => {
                let smaller = round_down(need / 2, alignment);
                if smaller < alignment {
                    return Err(e.into());
                }
                warn!(
                    "cannot allocate a {need} byte O_DIRECT bounce buffer; retrying with {smaller}"
                );
                bounce_size = smaller;
                continue;
            }
        };
        for step in steps {
            if let DirectIoStep::ViaBounce {
                offset,
                data_len,
                io_len,
            } = step
            {
                // SAFETY: the buffer holds at least `io_len` bytes (sized for the largest
                // step); `[0, data_len)` is copied from `data`, `[data_len, io_len)` is
                // zero-filled, so the `io_len` bytes read below are initialised.
                let out = unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr().add(base + offset),
                        buf.as_mut_ptr(),
                        data_len,
                    );
                    std::ptr::write_bytes(buf.as_mut_ptr().add(data_len), 0, io_len - data_len);
                    std::slice::from_raw_parts(buf.as_ptr(), io_len)
                };
                write_all_at(file, out, (base + offset) as u64)?;
            }
        }
        return Ok(());
    }
}

/// Write all of `data` to `file` (opened with O_DIRECT), then truncate the file to
/// `data.len()` when the last block was padded.
///
/// * A page-aligned source is written straight from the caller's memory, as one `write` per at
///   most 2 GiB; the unaligned tail is one zero-padded block.
/// * Any other source goes through the bounce buffers chosen by the process-wide
///   [`crate::direct_bounce`] configuration: the shared warm ping-pong pool by default (the copy
///   of chunk `k+1` overlaps the write of chunk `k`), or a private per-call buffer when the
///   pool is unavailable or cannot satisfy the alignment (counted in
///   [`crate::direct_bounce::BounceStats::implicit_fallbacks`]; availability first, outside the
///   pooled memory cap).
///
/// `write_all_at` resumes after a short write, so a partial write is never lost; if a short
/// write leaves the next offset unaligned the kernel refuses it (EINVAL) and that error is
/// returned.
///
/// A failed write is not cleaned up: the file can be left empty or partial.
#[cfg(unix)]
pub(crate) fn write_all_direct(
    open: &(dyn Fn() -> std::io::Result<std::fs::File> + Sync),
    data: &[u8],
    alignment: usize,
    sync_after_truncate: bool,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<()> {
    write_all_direct_with(
        open,
        data,
        alignment,
        crate::direct_bounce::config().put,
        &AlignedBuf::new,
        sync_after_truncate,
        cancel,
    )
}

/// `open` creates/truncates and opens the target (O_DIRECT). It is called only once the transfer
/// can really start - for a pooled PUT after the bounce buffers have been leased, so a request
/// cancelled while it waits for them never truncates an existing object.
#[cfg(unix)]
fn write_all_direct_with(
    open: &(dyn Fn() -> std::io::Result<std::fs::File> + Sync),
    data: &[u8],
    alignment: usize,
    strategy: crate::direct_bounce::PutStrategy,
    alloc: AllocFn<'_>,
    sync_after_truncate: bool,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<()> {
    use crate::direct_bounce::{
        note_small_private, pooled_put, PutChunk, PutStrategy, SMALL_PRIVATE_BOUNCE_BYTES,
    };
    use std::sync::OnceLock;

    let alignment = alignment.max(1);
    let cap = match strategy {
        PutStrategy::Pooled => crate::direct_bounce::config().buffer_size,
        PutStrategy::PerCall { cap } => cap,
    };
    let steps = plan_direct_write(
        data.len(),
        data.as_ptr() as usize,
        alignment,
        cap,
        MAX_SINGLE_IO_BYTES,
    );

    let mut chunks = Vec::new();
    let mut direct_steps = Vec::new();
    for step in &steps {
        match *step {
            DirectIoStep::FromSource { offset, len } => direct_steps.push((offset, len)),
            DirectIoStep::ViaBounce {
                offset,
                data_len,
                io_len,
            } => chunks.push(PutChunk {
                offset,
                data_len,
                io_len,
            }),
        }
    }

    let file_cell: OnceLock<std::fs::File> = OnceLock::new();
    let ensure_open = || -> std::io::Result<()> {
        if file_cell.get().is_none() {
            let _ = file_cell.set(open()?);
        }
        Ok(())
    };
    let file = || -> std::io::Result<&std::fs::File> {
        file_cell
            .get()
            .ok_or_else(|| std::io::Error::other("direct write before the file was opened"))
    };

    // A page-aligned source only bounces its padded tail block (one page): that never leases
    // pool buffers, it would only make aligned PUTs queue behind unaligned ones. Likewise a whole
    // object whose padded size fits one small buffer (issue #296): it gets its own per-call
    // buffer, so small-file creates neither wait for a pool pair nor queue behind bulk PUTs, and
    // the target is opened at once (there is no wait a cancelled request could abandon, so the
    // "a cancelled request never truncates the old object" rule of the pooled path is kept by a
    // cancel check before the open).
    let small = direct_steps.is_empty()
        && !chunks.is_empty()
        && chunks.iter().map(|c| c.io_len).sum::<usize>() <= SMALL_PRIVATE_BOUNCE_BYTES;
    let pooled = matches!(strategy, PutStrategy::Pooled)
        && direct_steps.is_empty()
        && !chunks.is_empty()
        && !small
        && pooled_put(
            &chunks,
            data,
            alignment,
            cancel,
            &ensure_open,
            &|off, bytes| write_all_at(file()?, bytes, off),
        )?;
    if !pooled {
        // A small PUT has no pool wait, so this is its only point to honour a cancellation that
        // came before the blocking closure ran: never open (O_TRUNC) the old object then.
        if small && cancel.load(std::sync::atomic::Ordering::Acquire) {
            return Err(
                crate::direct_bounce::cancelled_io(crate::direct_bounce::BounceCancelled).into(),
            );
        }
        ensure_open()?;
        for &(offset, len) in &direct_steps {
            write_all_at(file()?, &data[offset..offset + len], offset as u64)?;
        }
        if let Some(first) = chunks.first() {
            // Implicit (counted) only when this PUT wanted the pool and could not get it; the
            // benchmark's `PerCall` strategy and the one-page tail of an aligned source are by
            // design outside the pool.
            let implicit =
                matches!(strategy, PutStrategy::Pooled) && direct_steps.is_empty() && !small;
            if small && matches!(strategy, PutStrategy::Pooled) {
                note_small_private(crate::direct_bounce::Direction::Put);
            }
            per_call_bounce_put(file()?, data, first.offset, alignment, cap, alloc, implicit)?;
        }
    }

    // Remove the zero padding of the last block (none when the length is aligned).
    if !data.len().is_multiple_of(alignment) {
        file()?.set_len(data.len() as u64)?;
        // O_SYNC covers write(), not ftruncate: make the truncate durable too, so a crash never
        // leaves the one-block zero-padded object of a PUT that had returned (the streaming
        // writer does the same, with its one fsync after the truncate).
        if sync_after_truncate {
            sync_file(file()?)?;
        }
    }
    Ok(())
}

/// Range read of a store with `direct_io` off: plain `std::fs` reads in a blocking task,
/// straight into the page-aligned buffer that becomes the returned `Bytes` (Rule #1:
/// `tokio::fs::File::read*` would copy every byte through tokio's internal buffer).
/// `Some(len)` reads `len` bytes, clamped to the end of the file (so `u64::MAX`, or any length
/// beyond the end, means "to the end of the file", as it does on `file://`; an offset at or past
/// the end is an empty result); `None` reads to the end of the file. The destination is
/// allocated fallibly: an impossible size is an error, never an allocation panic.
async fn read_range_buffered(path: &Path, offset: u64, length: Option<u64>) -> Result<Bytes> {
    let path = path.to_owned();
    tokio::task::spawn_blocking(move || -> Result<Bytes> {
        use std::io::Seek;
        let mut file = std::fs::File::open(&path)?;
        let remaining = file.metadata()?.len().saturating_sub(offset);
        file.seek(std::io::SeekFrom::Start(offset))?;
        let data = match length {
            Some(len) => {
                let want = len.min(remaining);
                let too_big = || anyhow::anyhow!("cannot allocate {want} bytes for the range read");
                let want = usize::try_from(want).map_err(|_| too_big())?;
                let mut buffer =
                    crate::memory::PageVec::with_capacity(want).map_err(|_| too_big())?;
                crate::memory::read_exact_into(&mut file, &mut buffer, want)?;
                buffer
            }
            None => crate::memory::read_to_page_vec(&mut file, remaining)?,
        };
        Ok(data.into_bytes())
    })
    .await?
}

/// Read `want` bytes at `offset` straight into `window`, whose address and file offset are
/// aligned: the whole blocks with no copy, a last partial block through one aligned block.
/// Returns the bytes read; fewer than `want` only if the file ended.
///
/// # Safety
/// `file` is an O_DIRECT file (or a plain one) and `want <= window.len()`.
#[cfg(unix)]
unsafe fn read_into_window(
    file: &std::fs::File,
    offset: u64,
    window: &mut [u8],
    want: usize,
    alignment: usize,
) -> Result<usize> {
    use crate::direct_bounce::SendPtr;
    debug_assert!(want <= window.len());
    let whole = round_down(want, alignment);
    if whole > 0 {
        // SAFETY: `window` holds at least `want >= whole` bytes.
        let got = unsafe { read_until(file, SendPtr(window.as_mut_ptr()), whole, offset, whole)? };
        if got < whole {
            return Ok(got);
        }
    }
    let tail = want - whole;
    if tail == 0 {
        return Ok(want);
    }
    let mut block = AlignedBuf::new(alignment, alignment)?;
    // SAFETY: `block` holds `alignment` bytes.
    let got = unsafe {
        read_until(
            file,
            SendPtr(block.as_mut_ptr()),
            alignment,
            offset + whole as u64,
            tail,
        )?
    }
    .min(tail);
    // SAFETY: pread wrote the first `got` bytes of `block`.
    window[whole..whole + got]
        .copy_from_slice(unsafe { std::slice::from_raw_parts(block.as_ptr(), got) });
    Ok(whole + got)
}

/// The error of a read that found less than the file held when it was asked for.
fn shrank(got: u64, expected: u64) -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::UnexpectedEof,
        format!("direct read returned {got} of {expected} bytes (the file shrank)"),
    )
}

/// What a `direct://` aligned range read produced: the bytes, or (when the caller supplied a
/// window) the number of bytes copied into the start of that window.
enum RangeRead {
    Bytes(Bytes),
    Filled(usize),
}

/// A page-aligned buffer exposing `len` bytes from `start` (what the kernel filled) as the
/// owner of a `Bytes`, so a `direct://` GET hands back the buffer it read into, with no
/// copy, and the result is itself page-aligned (a later `direct://` PUT of it is one write).
struct AlignedBytes {
    buf: AlignedBuf,
    /// First exposed byte (0 for a whole-object GET; the in-buffer offset of a range GET).
    start: usize,
    len: usize,
}

impl AsRef<[u8]> for AlignedBytes {
    fn as_ref(&self) -> &[u8] {
        // SAFETY: `[start, start + len)` was written by the kernel's read (see
        // `read_all_direct` and the range read); `start + len <= buf.len()`.
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr().add(self.start), self.len) }
    }
}

/// `pread` into raw memory, retrying EINTR. Returns the bytes read (0 at EOF).
#[cfg(unix)]
pub(crate) fn pread_raw(
    file: &std::fs::File,
    buf: crate::direct_bounce::SendPtr,
    len: usize,
    offset: u64,
) -> std::io::Result<usize> {
    use std::os::fd::AsRawFd;
    check_direct_alignment(buf.0 as usize, len, offset)?;
    #[cfg(test)]
    let most = crate::direct_fault::on_io(
        file,
        crate::direct_fault::Op::Read,
        offset,
        buf.0 as usize,
        len,
    )?;
    loop {
        // SAFETY: the caller guarantees `buf` is valid for `len` bytes of writes.
        let n = unsafe {
            libc::pread(
                file.as_raw_fd(),
                buf.0 as *mut libc::c_void,
                len,
                offset as libc::off_t,
            )
        };
        if n >= 0 {
            let n = n as usize;
            #[cfg(test)]
            let n = n.min(most);
            return Ok(n);
        }
        let e = std::io::Error::last_os_error();
        if e.kind() != std::io::ErrorKind::Interrupted {
            return Err(e);
        }
    }
}

/// Read from an O_DIRECT file at `offset` into `buf` until `needed` bytes are there or the file
/// ends; returns the bytes read (`needed` or more, unless the file ends first). No call asks for
/// more than `len` bytes in all.
///
/// A read that stops off a page boundary is never followed by another one (its offset would be
/// unaligned): at the end of the file it ends the transfer, anywhere else it is an error.
///
/// # Safety
/// `buf` must be valid for `len` bytes of writes.
#[cfg(unix)]
pub(crate) unsafe fn read_until(
    file: &std::fs::File,
    buf: crate::direct_bounce::SendPtr,
    len: usize,
    offset: u64,
    needed: usize,
) -> std::io::Result<usize> {
    use crate::direct_bounce::SendPtr;

    let page = page_size();
    // The most one call asks for, itself whole pages.
    let max_io = round_down(MAX_SINGLE_IO_BYTES, page);
    let mut total = 0usize;
    while total < needed.min(len) {
        // SAFETY: `[total, len)` lies inside the buffer the caller guarantees.
        let dst = SendPtr(unsafe { buf.0.add(total) });
        let n = pread_raw(file, dst, (len - total).min(max_io), offset + total as u64)?;
        if n == 0 {
            break; // end of file
        }
        total += n;
        if total < needed && !total.is_multiple_of(page) {
            let size = file.metadata()?.len();
            let at = offset + total as u64;
            if at < size {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!("O_DIRECT read stopped at byte {at} of a {size} byte file"),
                ));
            }
            break;
        }
    }
    Ok(total)
}

/// Read `len` bytes of `file` (opened with O_DIRECT), starting at file offset `base` (a multiple
/// of `alignment`), into `dest` (any alignment) through the shared bounce pool: the read of
/// chunk `k+1` overlaps the copy of chunk `k`. This is the building block of the caller-buffer
/// GET (`get_into`) for a destination O_DIRECT cannot read into directly; the bounce copy is the
/// documented, allowed copy of an unaligned destination.
///
/// `copied(offset, len)` is called after each chunk lands in `dest` (`offset` relative to
/// `dest`), so the caller can report exactly the positions filled.
///
/// Fails with `UnexpectedEof` when the file ends before `len` bytes (it shrank), so the caller
/// can classify it, and with `Interrupted` when `cancel` was set while waiting for buffers.
///
/// # Safety
/// `dest` must be valid for `len` bytes of writes and not be used meanwhile.
#[cfg(unix)]
pub(crate) unsafe fn read_direct_into(
    file: &std::fs::File,
    base: u64,
    len: usize,
    alignment: usize,
    dest: *mut u8,
    cancel: &std::sync::atomic::AtomicBool,
    copied: &mut dyn FnMut(usize, usize) -> std::io::Result<()>,
) -> std::io::Result<()> {
    use crate::direct_bounce::{pooled_get_with, SendPtr};

    let alignment = alignment.max(1);
    let dest = SendPtr(dest);
    // SAFETY (here and below): the pool hands `read_at` a buffer of at least `want` bytes.
    let read_at = |buf, want, off| unsafe { read_until(file, buf, want, base + off, want) };
    // A small read (a sub-block file, or the sub-alignment tail of a large one) never touches
    // the pool: its own block buffer, no queueing behind bulk transfers (issue #296).
    let small = round_up(len, alignment) <= crate::direct_bounce::SMALL_PRIVATE_BOUNCE_BYTES;
    if !small && pooled_get_with(len, alignment, dest, cancel, &read_at, copied)? {
        return Ok(());
    }
    // One private bounce buffer: counted as a small transfer, or (the pool could not serve the
    // read) as an implicit one, outside the pooled cap.
    let size = crate::direct_bounce::config()
        .buffer_size
        .min(round_up(len, alignment));
    let buf = AlignedBuf::new(size, alignment)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::OutOfMemory, e))?;
    if small {
        crate::direct_bounce::note_small_private(crate::direct_bounce::Direction::Get);
    } else {
        crate::direct_bounce::note_implicit_bounce(crate::direct_bounce::Direction::Get, size);
    }
    let ptr = [SendPtr(buf.as_ptr() as *mut u8)];
    crate::direct_bounce::pingpong_get_with(
        len,
        alignment,
        size,
        dest,
        &ptr,
        &read_at,
        &|_| {},
        copied,
    )
}

/// Read `file_size` bytes from `file` (opened with O_DIRECT) and return them as `Bytes` backed by
/// ONE page-aligned buffer (so a later `direct://` PUT of the result is copy-free).
///
/// By default (`S3DLIO_DIRECT_IO_GET_MODE=direct`) the buffer is read into directly, one `pread`
/// per at most [`MAX_SINGLE_IO_BYTES`]: zero copies, but fresh pages are faulted in on every
/// call. With `pooled` the object goes through the shared warm bounce pool instead (one copy into
/// the destination). Which is faster depends on load; see `docs/Environment_Variables.md`.
///
/// Errors when the file is shorter than `file_size` (it shrank), and when the aligned
/// allocation fails.
#[cfg(unix)]
pub(crate) fn read_all_direct(
    file: &std::fs::File,
    file_size: usize,
    alignment: usize,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<Bytes> {
    read_all_direct_with(
        file,
        file_size,
        alignment,
        crate::direct_bounce::config().get,
        cancel,
    )
}

#[cfg(unix)]
fn read_all_direct_with(
    file: &std::fs::File,
    file_size: usize,
    alignment: usize,
    strategy: crate::direct_bounce::GetStrategy,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<Bytes> {
    use crate::direct_bounce::{pooled_get, GetStrategy, SendPtr};

    if file_size == 0 {
        return Ok(Bytes::new());
    }
    let alignment = alignment.max(1);
    let capacity = round_up(file_size, alignment);
    let buf = AlignedBuf::new(capacity, alignment)?;
    let dest = SendPtr(buf.as_ptr() as *mut u8);
    // SAFETY: the pool hands `read_at` a buffer of at least `len` bytes.
    let read_at = |b, len, off| unsafe { read_until(file, b, len, off, len) };

    // SAFETY: `dest` is valid for `capacity >= file_size` bytes and exclusively ours.
    // (A small object reads straight into its own buffer even in pooled mode: no pool lease.)
    let pooled = matches!(strategy, GetStrategy::Pooled)
        && capacity > crate::direct_bounce::SMALL_PRIVATE_BOUNCE_BYTES
        && unsafe { pooled_get(file_size, alignment, dest, cancel, &read_at)? };
    if !pooled {
        // SAFETY: `dest` is valid for `capacity` bytes and exclusively ours.
        let total = unsafe { read_until(file, dest, capacity, 0, file_size)? };
        if total < file_size {
            return Err(shrank(total as u64, file_size as u64).into());
        }
    }
    // `AlignedBytes` exposes only `[0, file_size)` (all written by the reads above) through a raw
    // pointer, never through the safe slice accessors, so `buf` need not be marked initialised.
    Ok(Bytes::from_owner(AlignedBytes {
        buf,
        start: 0,
        len: file_size,
    }))
}

/// Sets its flag when dropped: held by the async fn of a `direct://` transfer so that, if the
/// future is dropped (cancelled), a blocking closure still WAITING for bounce buffers gives up
/// before it starts any I/O. A closure that already holds buffers runs to completion (and drops
/// its lease) regardless.
struct CancelOnDrop(Arc<std::sync::atomic::AtomicBool>);

impl CancelOnDrop {
    fn new() -> Self {
        Self(Arc::new(std::sync::atomic::AtomicBool::new(false)))
    }
    fn flag(&self) -> Arc<std::sync::atomic::AtomicBool> {
        Arc::clone(&self.0)
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::Release);
    }
}

/// Streaming writer for direct I/O filesystem operations
///
/// With `direct_io` the file is opened O_DIRECT and written with large aligned writes:
/// * a chunk whose address is page-aligned (and nothing is staged) is written straight from
///   the caller's memory, no copy;
/// * any other data is copied once into an aligned staging buffer
///   ([`DEFAULT_DIRECT_IO_WRITER_STAGING_SIZE`]) that is written whenever it fills;
/// * the unaligned tail (< one alignment unit) is written at `finalize` as one zero-padded block
///   with O_DIRECT (from the aligned staging buffer, no copy), and the file is then truncated
///   back to its exact length (issue #296): every byte of the stream goes through O_DIRECT.
///
/// Data is made durable ONCE, at `finalize` (like the other backends), unless
/// `FileSystemConfig::sync_writes` is set, which asks for an fsync after every write.
///
/// A chunk that starts off a page boundary after earlier data was staged is topped up to the
/// next boundary and the rest is written from the caller's memory when that rest happens to start
/// page-aligned; otherwise it keeps going through the staging buffer (one copy).
///
/// **Partial files.** The file is created when the writer is. If a write fails, or the writer is
/// dropped without `finalize()`, the file stays on disk holding only what had been flushed (a
/// multiple of the staging size; the staged remainder is lost) and is NOT removed. Call
/// `cancel()` to delete it.
pub struct DirectIOWriter {
    /// Buffered mode (`direct_io == false`). A plain `std::fs::File` written straight from the
    /// caller's bytes: `tokio::fs::File::write_all` would copy every chunk into tokio's own buffer.
    file: Option<Arc<std::fs::File>>,
    /// O_DIRECT mode.
    direct: Option<std::fs::File>,
    /// File offset of the next O_DIRECT write.
    direct_offset: u64,
    path: PathBuf,
    config: FileSystemConfig,
    bytes_written: u64,
    finalized: bool,
    /// Aligned staging buffer (allocated on first use) and how much of it is filled.
    staging: Option<AlignedBuf>,
    staged: usize,
    /// Capacity of the staging buffer, a multiple of the alignment.
    staging_cap: usize,
    hasher: Crc32c,
    compression: CompressionConfig,
    compressor: Option<zstd::Encoder<'static, Vec<u8>>>,
    /// Compressed bytes produced so far (all of them once the frame is closed): what is stored.
    compressed_bytes: u64,
    /// The end of the zstd frame, produced by `finish_compression` and written by `finalize`.
    frame_tail: Vec<u8>,
    /// `finish_compression` has closed the frame: no more data may be written.
    frame_closed: bool,
}

impl DirectIOWriter {
    pub async fn new(path: PathBuf, config: FileSystemConfig) -> Result<Self> {
        Self::new_with_compression(path, config, CompressionConfig::None).await
    }

    pub async fn new_with_compression(
        path: PathBuf,
        config: FileSystemConfig,
        compression: CompressionConfig,
    ) -> Result<Self> {
        // Create parent directories if they don't exist
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).await?;
        }

        // Append compression extension to path if needed
        // (the one suffix rule, shared with the checkpoint manifest names)
        let final_path = compression.stored_path(&path);

        // Create compressor if needed
        let compressor = match &compression {
            CompressionConfig::None => None,
            CompressionConfig::Zstd { level } => zstd::Encoder::new(Vec::new(), *level).ok(),
        };

        // Without O_DIRECT a direct writer is refused, never silently buffered (#318).
        #[cfg(not(unix))]
        if config.direct_io {
            return Err(direct_unsupported());
        }

        // Create and open the file for writing with appropriate flags
        let mut file = None;
        let mut direct = None;
        if config.direct_io && cfg!(unix) {
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                let open_path = final_path.clone();
                direct = Some(
                    tokio::task::spawn_blocking(move || {
                        std::fs::OpenOptions::new()
                            .write(true)
                            .create(true)
                            .truncate(true)
                            .custom_flags(libc::O_DIRECT)
                            .open(open_path)
                    })
                    .await??,
                );
            }
        } else {
            file = Some(Arc::new(
                fs::File::create(&final_path).await?.into_std().await,
            ));
        }

        let alignment = direct_alignment(config.alignment);
        let staging_cap =
            round_down(DEFAULT_DIRECT_IO_WRITER_STAGING_SIZE, alignment).max(alignment);

        Ok(Self {
            file,
            direct,
            direct_offset: 0,
            path: final_path,
            config,
            bytes_written: 0,
            finalized: false,
            staging: None,
            staged: 0,
            staging_cap,
            hasher: Crc32c::new(),
            compression,
            compressor,
            compressed_bytes: 0,
            frame_tail: Vec::new(),
            frame_closed: false,
        })
    }

    /// Write `buf` (alignment-multiple length, and address when it is caller memory) to the
    /// O_DIRECT file at the current offset.
    fn write_direct(&mut self, buf: &[u8]) -> Result<()> {
        let Some(file) = self.direct.as_ref() else {
            bail!("Writer has been finalized or cancelled");
        };
        let offset = self.direct_offset;
        blocking_io(|| write_all_at(file, buf, offset))?;
        self.direct_offset += buf.len() as u64;
        if self.config.sync_writes {
            blocking_io(|| sync_file(file))?;
        }
        Ok(())
    }

    /// Write the first `n` staged bytes (a multiple of the alignment) to the O_DIRECT file.
    fn flush_staging(&mut self, n: usize) -> Result<()> {
        let (Some(file), Some(staging)) = (self.direct.as_ref(), self.staging.as_ref()) else {
            bail!("Writer has been finalized or cancelled");
        };
        // SAFETY: `[0, n)` of the staging buffer was filled by `stage_direct`.
        let buf = unsafe { std::slice::from_raw_parts(staging.as_ptr(), n) };
        let offset = self.direct_offset;
        blocking_io(|| write_all_at(file, buf, offset))?;
        self.direct_offset += n as u64;
        if self.config.sync_writes {
            blocking_io(|| sync_file(file))?;
        }
        Ok(())
    }

    /// Feed `data` to the O_DIRECT stream (see the type docs for the copy rules).
    fn stage_direct(&mut self, mut data: &[u8]) -> Result<()> {
        let alignment = direct_alignment(self.config.alignment);
        let max_io = round_down(MAX_SINGLE_IO_BYTES, alignment).max(alignment);
        while !data.is_empty() {
            // Data is already staged (an earlier chunk ended off a block boundary): top the
            // staging buffer up to the next boundary, write it, and carry on from the caller's
            // memory - but only when the rest of this chunk starts page-aligned, which depends
            // on the caller's buffer (otherwise the chunk keeps going through the staging
            // buffer: one copy).
            if self.staged != 0 {
                let gap = self.staged.next_multiple_of(alignment) - self.staged;
                if data.len() >= gap + alignment
                    && (data.as_ptr() as usize + gap).is_multiple_of(alignment)
                {
                    if gap > 0 {
                        self.copy_into_staging(&data[..gap])?;
                    }
                    let staged = self.staged;
                    self.flush_staging(staged)?;
                    self.staged = 0;
                    data = &data[gap..];
                    continue;
                }
            }
            if self.staged == 0
                && data.len() >= alignment
                && (data.as_ptr() as usize).is_multiple_of(alignment)
            {
                // Straight from the caller's memory: no copy.
                let n = round_down(data.len(), alignment).min(max_io);
                #[cfg(test)]
                FROM_CALLER_WRITES.with(|c| c.set(c.get() + 1));
                self.write_direct(&data[..n])?;
                data = &data[n..];
                continue;
            }
            self.ensure_staging()?;
            let cap = self.staging_cap;
            let k = (cap - self.staged).min(data.len());
            self.copy_into_staging(&data[..k])?;
            data = &data[k..];
            if self.staged == cap {
                self.flush_staging(cap)?;
                self.staged = 0;
            }
        }
        Ok(())
    }

    /// Allocate the staging buffer on first use.
    fn ensure_staging(&mut self) -> Result<()> {
        if self.staging.is_some() {
            return Ok(());
        }
        let alignment = direct_alignment(self.config.alignment);
        // Allocation failure is an error to the caller, never a panic; halve until it fits.
        let mut cap = self.staging_cap;
        let buf = loop {
            match AlignedBuf::new(cap, alignment) {
                Ok(b) => break b,
                Err(e) => {
                    cap = round_down(cap / 2, alignment);
                    if cap < alignment {
                        return Err(e.into());
                    }
                }
            }
        };
        self.staging_cap = buf.len();
        self.staging = Some(buf);
        Ok(())
    }

    /// Append `data` to the staging buffer (which must have room: `staged + len <= cap`).
    fn copy_into_staging(&mut self, data: &[u8]) -> Result<()> {
        self.ensure_staging()?;
        if self.staged + data.len() > self.staging_cap {
            bail!("internal error: staging buffer overflow");
        }
        if let Some(staging) = self.staging.as_mut() {
            // SAFETY: `staged + data.len() <= cap` stays inside the allocation.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    staging.as_mut_ptr().add(self.staged),
                    data.len(),
                );
            }
        }
        self.staged += data.len();
        Ok(())
    }
}

#[async_trait]
impl ObjectWriter for DirectIOWriter {
    async fn write_chunk(&mut self, chunk: &[u8]) -> Result<()> {
        if self.finalized {
            bail!("Cannot write to finalized writer");
        }
        if self.file.is_none() && self.direct.is_none() {
            bail!("Writer has been finalized or cancelled");
        }
        if self.frame_closed {
            bail!("the compression frame is closed (finish_compression was called)");
        }

        // Update checksum for all written data
        self.hasher.update(chunk);
        self.bytes_written += chunk.len() as u64;

        // Compression: the encoder's output is the data to write; otherwise the caller's
        // chunk is used as is (no copy).
        let compressed: Vec<u8>;
        let data: &[u8] = if let Some(compressor) = self.compressor.as_mut() {
            compressor.write_all(chunk)?;
            compressed = std::mem::take(compressor.get_mut());
            self.compressed_bytes += compressed.len() as u64;
            &compressed
        } else {
            chunk
        };

        if self.direct.is_some() {
            return self.stage_direct(data);
        }
        let Some(file) = self.file.as_ref().map(Arc::clone) else {
            bail!("Writer has been finalized or cancelled");
        };
        // Straight from the caller's slice (Rule #1; see `write_borrowed_blocking`). Trade-off,
        // documented: on a CURRENT-THREAD runtime this write runs inline and blocks that thread
        // for its duration (a borrowed slice cannot be moved to another thread without a copy).
        crate::file_store::write_borrowed_blocking(&file, data)?;
        if self.config.sync_writes {
            // Inline like the write above, NOT a detached `spawn_blocking`: this method then has
            // no await point after the write, so a dropped caller future cannot abandon an fsync
            // whose error nobody would see, or let it run beside the next write.
            blocking_io(|| file.sync_all())?;
        }
        Ok(())
    }

    async fn finalize(mut self: Box<Self>) -> Result<()> {
        if self.finalized {
            return Ok(());
        }

        // Close the compression frame (if not closed already) and write what it still holds.
        self.finish_compression()?;
        let frame_tail = std::mem::take(&mut self.frame_tail);
        if !frame_tail.is_empty() {
            if self.direct.is_some() {
                self.stage_direct(&frame_tail)?;
            } else if let Some(file) = self.file.as_ref().map(Arc::clone) {
                // The compressed tail is an owned Vec: moved into the blocking task.
                tokio::task::spawn_blocking(move || {
                    crate::file_store::write_all_std(&file, &frame_tail)
                })
                .await??;
            }
        }

        if self.direct.is_some() {
            // The aligned part of what is staged goes out with O_DIRECT; the unaligned remainder
            // (< one alignment unit) goes out as ONE zero-padded block, also with O_DIRECT, and the
            // file is truncated back to its exact length (issue #296). The block is written from
            // the staging buffer in place: the remainder already sits at an aligned offset in it.
            let alignment = direct_alignment(self.config.alignment);
            let aligned = round_down(self.staged, alignment);
            let remainder = self.staged - aligned;
            if aligned > 0 {
                self.flush_staging(aligned)?;
            }
            if remainder > 0 {
                let (Some(file), Some(staging)) = (self.direct.as_ref(), self.staging.as_mut())
                else {
                    bail!("internal error: staged bytes without a staging buffer");
                };
                let offset = self.direct_offset;
                // SAFETY: `[aligned, staged)` was filled by `stage_direct`, and `aligned +
                // alignment <= staging_cap` (the capacity is a multiple of the alignment and
                // `staged < aligned + alignment <= cap`); the pad `[staged, aligned + alignment)`
                // is zeroed here, so the whole block is initialised.
                let block = unsafe {
                    let base = staging.as_mut_ptr().add(aligned);
                    std::ptr::write_bytes(base.add(remainder), 0, alignment - remainder);
                    std::slice::from_raw_parts(base, alignment)
                };
                blocking_io(|| -> std::io::Result<()> {
                    write_all_at(file, block, offset)?;
                    file.set_len(offset + remainder as u64)
                })?;
                self.direct_offset += remainder as u64;
                if self.config.sync_writes {
                    blocking_io(|| sync_file(file))?;
                }
            }
            // The one durability point of a direct stream (unless sync_writes asked for more),
            // after the truncate.
            if let Some(file) = self.direct.take() {
                blocking_io(|| sync_file(&file))?;
            }
        } else if let Some(file) = self.file.take() {
            tokio::task::spawn_blocking(move || file.sync_all()).await??;
        }

        self.finalized = true;
        Ok(())
    }

    fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    fn checksum(&self) -> Option<String> {
        Some(format!("crc32c:{:08x}", self.hasher.clone().finalize()))
    }

    /// The bytes stored: the compressed bytes produced so far (all of them after
    /// `finish_compression`/`finalize`), or the plain bytes when compression is off (#225; it
    /// used to be the final frame tail only).
    fn compressed_bytes(&self) -> u64 {
        if self.compression.is_enabled() {
            self.compressed_bytes
        } else {
            self.bytes_written
        }
    }

    fn finish_compression(&mut self) -> Result<()> {
        if let Some(compressor) = self.compressor.take() {
            let tail = compressor.finish()?;
            self.compressed_bytes += tail.len() as u64;
            self.frame_tail = tail;
            self.frame_closed = true;
        }
        Ok(())
    }

    fn compression(&self) -> CompressionConfig {
        self.compression
    }

    fn compression_ratio(&self) -> f64 {
        if self.bytes_written == 0 || !self.compression.is_enabled() {
            1.0
        } else {
            self.compressed_bytes as f64 / self.bytes_written as f64
        }
    }

    async fn cancel(mut self: Box<Self>) -> Result<()> {
        self.finalized = true;
        self.staging = None; // Drop any staged data

        if let Some(compressor) = self.compressor.take() {
            drop(compressor); // Clean up compressor
        }

        // The files are closed when dropped.
        self.file = None;
        self.direct = None;

        // Remove the partial file
        if self.path.exists() {
            let _ = fs::remove_file(&self.path).await; // Ignore errors
        }

        Ok(())
    }
}

/// Enhanced FileSystem adapter with O_DIRECT support
pub struct ConfigurableFileSystemObjectStore {
    config: Arc<FileSystemConfig>,
}

impl Clone for ConfigurableFileSystemObjectStore {
    fn clone(&self) -> Self {
        Self {
            config: Arc::clone(&self.config),
        }
    }
}

impl ConfigurableFileSystemObjectStore {
    pub fn new(config: FileSystemConfig) -> Self {
        Self {
            config: Arc::new(config),
        }
    }

    pub fn with_config(config: FileSystemConfig) -> Self {
        Self::new(config)
    }

    pub fn with_direct_io() -> Self {
        Self::new(FileSystemConfig::direct_io())
    }

    pub fn high_performance() -> Self {
        Self::new(FileSystemConfig::high_performance())
    }

    /// Test if the filesystem at the given path supports O_DIRECT: write one aligned page to a
    /// new file of its own there, and remove it. `direct://` has no buffered fallback, so a
    /// caller that wants to choose `file://` instead can ask here first.
    pub async fn test_direct_io_support(path: &Path) -> bool {
        #[cfg(unix)]
        {
            let dir = path.to_path_buf();
            tokio::task::spawn_blocking(move || probe_direct_io(&dir).is_ok())
                .await
                .unwrap_or(false)
        }

        #[cfg(not(unix))]
        {
            let _ = path;
            false // O_DIRECT not supported on non-Unix systems
        }
    }

    /// Convert a URI to a filesystem path (accepts both file:// and direct:// schemes)
    /// The O_DIRECT alignment (see [`direct_alignment`]).
    fn alignment(&self) -> usize {
        direct_alignment(self.config.alignment)
    }

    fn uri_to_path(uri: &str) -> Result<PathBuf> {
        let path = if let Some(stripped) = uri.strip_prefix("file://") {
            stripped // Strip "file://" prefix
        } else if let Some(stripped) = uri.strip_prefix("direct://") {
            stripped // Strip "direct://" prefix
        } else {
            bail!(
                "FileSystemObjectStore expects file:// or direct:// URI, got: {}",
                uri
            );
        };

        Ok(PathBuf::from(path))
    }

    /// Check if URI uses a valid file scheme (file:// or direct://)
    fn is_valid_file_uri(uri: &str) -> bool {
        uri.starts_with("file://") || uri.starts_with("direct://")
    }

    /// Extract the scheme prefix ("file" or "direct") a URI was addressed
    /// with, for round-tripping into URIs this store produces (e.g. from
    /// `list()`). Defaults to "file" for anything else, matching the
    /// pre-existing hardcoded behavior for callers that don't go through a
    /// recognized scheme.
    fn scheme_of(uri: &str) -> &'static str {
        if uri.starts_with("direct://") {
            "direct"
        } else {
            "file"
        }
    }

    /// Convert a filesystem path back to a URI for list operations.
    ///
    /// audit #156 bug 6.2 (E4): this previously hardcoded "file://"
    /// unconditionally, so `list()` on a `direct://` store returned
    /// `file://` URIs for every entry. Round-tripping one of those URIs
    /// back through `store_for_uri()` would route to the buffered
    /// `file://` store instead of the O_DIRECT store the caller was
    /// actually using, silently losing the direct-I/O behavior. `scheme`
    /// must be the scheme the caller originally addressed this store with
    /// (see `scheme_of`), not a hardcoded constant.
    fn path_to_uri(path: &Path, scheme: &str) -> String {
        if path.is_absolute() {
            format!("{scheme}://{}", path.display())
        } else {
            path.display().to_string()
        }
    }

    /// Create ObjectMetadata from filesystem metadata
    async fn metadata_from_path(path: &Path) -> Result<ObjectMetadata> {
        let metadata = fs::metadata(path).await?;

        // Create ObjectMetadata compatible with S3ObjectStat
        let last_modified = metadata
            .modified()
            .ok()
            .and_then(crate::file_store::modified_time_rfc3339);

        let file_hash = crate::file_get_into::stat_etag(metadata.len(), metadata.modified().ok());

        Ok(ObjectMetadata {
            size: metadata.len(),
            last_modified,
            e_tag: Some(file_hash),
            content_type: None,
            content_language: None,
            content_encoding: None,
            cache_control: None,
            content_disposition: None,
            expires: None,
            storage_class: Some("DIRECT_IO".to_string()),
            server_side_encryption: None,
            ssekms_key_id: None,
            sse_customer_algorithm: None,
            version_id: None,
            replication_status: None,
            metadata: HashMap::new(),
        })
    }

    /// Read a whole file: with O_DIRECT when configured, and then only with O_DIRECT (#318).
    async fn read_file_direct(&self, path: &Path) -> Result<Bytes> {
        if !self.config.direct_io {
            return Ok(crate::memory::read_file(path.to_owned()).await?);
        }

        let metadata = fs::metadata(path)
            .await
            .map_err(|e| direct_failure("read", path, e.into()))?;
        let file_size = metadata.len() as usize;
        if file_size == 0 {
            return Ok(Bytes::new());
        }
        // Only the explicit opt-out sends a small object through the page cache (default 0: never).
        if file_size < self.config.min_io_size {
            return Ok(crate::memory::read_file(path.to_owned()).await?);
        }
        self.try_read_file_direct(path, file_size)
            .await
            .map_err(|e| direct_failure("read", path, e))
    }

    /// Read the `file_size` bytes of a file with O_DIRECT.
    ///
    /// The object is read straight into one page-aligned buffer (no bounce copy) that is
    /// returned as the `Bytes`, so the result is page-aligned.
    async fn try_read_file_direct(&self, path: &Path, file_size: usize) -> Result<Bytes> {
        #[cfg(unix)]
        {
            let path = path.to_owned();
            let alignment = self.alignment();
            let cancel_guard = CancelOnDrop::new();
            let cancel = cancel_guard.flag();

            // Use spawn_blocking to run sync I/O in thread pool
            tokio::task::spawn_blocking(move || -> Result<Bytes> {
                let file = crate::file_get_into::open_direct(&path)?;

                // One read per at most 2 GiB into one aligned buffer, not one 4 KiB read
                // per system call (issue #244).
                let data = read_all_direct(&file, file_size, alignment, &cancel)?;
                DIRECT_GETS.fetch_add(1, Ordering::Relaxed);
                Ok(data)
            })
            .await?
        }

        #[cfg(not(unix))]
        {
            let _ = (path, file_size);
            Err(direct_unsupported())
        }
    }

    /// Write file with O_DIRECT if configured
    async fn write_file_direct(&self, path: &Path, data: Bytes) -> Result<()> {
        // Create parent directories if they don't exist
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).await?;
        }

        // Ordinary writes only where the caller asked for them: direct I/O off, the
        // `min_io_size` opt-out, and an empty object, which has nothing to transfer.
        if !self.config.direct_io || data.is_empty() || data.len() < self.config.min_io_size {
            return Self::write_file_buffered(path, data).await;
        }

        // No fallback (#318). A failed write is not cleaned up: `O_CREAT` may already have
        // created the file, so it can be left empty or partial.
        self.try_write_file_direct(path, data)
            .await
            .map_err(|e| direct_failure("write", path, e))
    }

    /// Buffered write of `data` without duplicating it (`tokio::fs::write` would copy
    /// its input into an owned buffer, issue #238).
    async fn write_file_buffered(path: &Path, data: Bytes) -> Result<()> {
        let path = path.to_owned();
        tokio::task::spawn_blocking(move || std::fs::write(&path, data.as_ref())).await??;
        Ok(())
    }

    /// Write a non-empty file with O_DIRECT. An object below one alignment unit is zero-padded
    /// to a block, written and truncated back by `write_all_direct`.
    async fn try_write_file_direct(&self, path: &Path, data: Bytes) -> Result<()> {
        #[cfg(unix)]
        {
            let path = path.to_owned();
            let alignment = self.alignment();
            let sync_writes = self.config.sync_writes;
            let cancel_guard = CancelOnDrop::new();
            let cancel = cancel_guard.flag();

            // Use spawn_blocking for sync I/O
            tokio::task::spawn_blocking(move || -> Result<()> {
                use std::fs::OpenOptions;
                use std::os::unix::fs::OpenOptionsExt;

                let mut flags = libc::O_DIRECT;
                if sync_writes {
                    flags |= libc::O_SYNC;
                }

                let open = || {
                    #[cfg(test)]
                    crate::direct_fault::on_open(&path)?;
                    OpenOptions::new()
                        .write(true)
                        .create(true)
                        .truncate(true)
                        .custom_flags(flags)
                        .open(&path)
                };

                // One write for the whole aligned body when `data` is aligned, otherwise
                // bounce-buffer-sized writes (issue #244); never one 4 KiB block per call. The
                // object is only created/truncated once a transfer can start.
                write_all_direct(&open, data.as_ref(), alignment, sync_writes, &cancel)?;
                DIRECT_PUTS.fetch_add(1, Ordering::Relaxed);
                Ok(())
            })
            .await?
        }

        #[cfg(not(unix))]
        {
            let _ = (path, data);
            Err(direct_unsupported())
        }
    }

    /// Apply [`FileSystemConfig::unaligned_buffers`] to memory the caller handed to `what`, before
    /// any I/O. Returns whether the transfer copies because that memory is unaligned: `None` for
    /// a store without `direct_io`, which has no such rule.
    fn check_caller_memory(
        &self,
        ptr: *const u8,
        len: usize,
        what: &'static str,
    ) -> Result<Option<bool>> {
        if !self.config.direct_io {
            return Ok(None);
        }
        let aligned = check_caller_buffer(ptr, len, what, self.config.unaligned_buffers)?;
        // A transfer below `min_io_size` is buffered, where alignment costs nothing.
        Ok(Some(!aligned && len >= self.config.min_io_size))
    }

    /// Read a range: with O_DIRECT when configured, and then only with O_DIRECT (#318).
    async fn read_range_direct(
        &self,
        path: &Path,
        offset: u64,
        length: Option<u64>,
    ) -> Result<Bytes> {
        if !self.config.direct_io {
            return read_range_buffered(path, offset, length).await;
        }
        self.try_read_range_direct(path, offset, length)
            .await
            .map_err(|e| direct_failure("range read", path, e))
    }

    /// Read a file range through an aligned buffer. The request is clamped to the file, as on
    /// `file://`: an offset at or past the end is empty, a length past the end stops there.
    ///
    /// The result is a slice of an aligned buffer of its own, read into once: no copy.
    async fn try_read_range_direct(
        &self,
        path: &Path,
        offset: u64,
        length: Option<u64>,
    ) -> Result<Bytes> {
        let mut no_window = None;
        match self
            .try_read_range_direct_into(path, offset, length, &mut no_window)
            .await?
        {
            RangeRead::Bytes(bytes) => Ok(bytes),
            RangeRead::Filled(_) => bail!("internal error: a range read filled a window it had no"),
        }
    }

    /// [`try_read_range_direct`](Self::try_read_range_direct), optionally into a caller window.
    ///
    /// With `*window == Some(w)` the requested bytes go to the START of `w` and the result is
    /// `Filled(n)`; `w` is put back into `*window` whatever the outcome, success or error. If
    /// `w` and `offset` are aligned they are read straight into `w`
    /// ([`read_into_window`]), otherwise through an aligned buffer and copied.
    ///
    /// With `None` the result is `Bytes`: a slice of the aligned buffer that was read into.
    #[cfg(unix)]
    async fn try_read_range_direct_into(
        &self,
        path: &Path,
        offset: u64,
        length: Option<u64>,
        window: &mut Option<BytesMut>,
    ) -> Result<RangeRead> {
        // O_DIRECT range read requires careful alignment
        let alignment = self.alignment() as u64;
        // Clamp to the file BEFORE anything is allocated: `length` may be `u64::MAX`. A file
        // that cannot be statted is an error, never a panic or an underflow (#156).
        let file_size = blocking_io(|| std::fs::metadata(path))?.len();
        let read_length = length
            .unwrap_or(u64::MAX)
            .min(file_size.saturating_sub(offset));
        if read_length == 0 {
            return Ok(match window {
                Some(_) => RangeRead::Filled(0),
                None => RangeRead::Bytes(Bytes::new()),
            });
        }
        let aligned_offset = (offset / alignment) * alignment;
        let offset_adjustment = (offset - aligned_offset) as usize;

        // Checked arithmetic: a huge offset/length must be an error, not a wrapped size.
        let too_big =
            || anyhow::anyhow!("range read of {read_length} bytes at offset {offset} is too large");
        let total_length = usize::try_from(read_length)
            .ok()
            .and_then(|l| offset_adjustment.checked_add(l))
            .ok_or_else(too_big)?;
        let aligned_length = total_length
            .checked_next_multiple_of(self.alignment())
            .ok_or_else(too_big)?;

        // A window that is aligned (and whose offset is) is read into directly: no buffer here.
        let straight = window.as_ref().is_some_and(|w| {
            (w.as_ptr() as usize).is_multiple_of(self.alignment())
                && offset.is_multiple_of(alignment)
        });

        // Choose the buffer by the REQUIRED size, BEFORE taking anything from the pool
        // (v0.9.9+). A range that will be returned as `Bytes` gets a buffer of its own, which
        // the result then is: no copy. One that is larger than a pooled buffer also takes a
        // private-allocation permit (separate from the pooled permits, so oversized reads are
        // bounded in number and do not starve the others). The pool itself serves only as the
        // bounce buffer for a window that cannot be read into.
        let mut lease: Option<crate::memory::PooledBuf> = None;
        let mut own: Option<AlignedBuf> = None;
        let mut private_permit: Option<tokio::sync::OwnedSemaphorePermit> = None;
        if !straight {
            match &self.config.buffer_pool {
                Some(pool) if aligned_length > pool.buffer_len() => {
                    trace!(
                        "Range of {} bytes exceeds the pool buffer size ({}): private allocation",
                        aligned_length,
                        pool.buffer_len()
                    );
                    private_permit = Some(pool.acquire_private().await?);
                }
                Some(pool) if window.is_some() => {
                    let buf = pool.take().await?;
                    // A pool built with a smaller alignment than a page cannot take a direct
                    // read.
                    if check_direct_alignment(buf.as_ptr() as usize, 0, 0).is_ok() {
                        lease = Some(buf);
                    }
                }
                _ => {}
            }
            if lease.is_none() {
                own = Some(AlignedBuf::new(aligned_length, self.alignment())?);
            }
        }
        // The read is done with `pread` straight into the buffer's raw memory by a blocking task
        // that OWNS the buffer (and so the pool permit): the kernel is the only writer, nothing
        // zero-fills a fresh buffer first, and a cancelled future cannot hand the buffer back to
        // the pool while the read is still running.
        {
            use crate::direct_bounce::SendPtr;

            let path = path.to_owned();
            let direct = self.config.direct_io;
            let want_len = usize::try_from(read_length).map_err(|_| too_big())?;
            let block = self.alignment();
            // The caller's window (if any) travels into the blocking task and comes back with
            // its result, so it survives an error and a retry can use it.
            let mut win = window.take();
            let (result, win) =
                tokio::task::spawn_blocking(move || -> (Result<RangeRead>, Option<BytesMut>) {
                    // The private-allocation permit outlives the buffer it admits: the buffer is
                    // dropped explicitly below, before this local (the permit) goes out of scope.
                    let _admission = private_permit;
                    #[cfg(test)]
                    range_read_hold::hold_if_armed(&path);
                    let result = (|| -> Result<RangeRead> {
                        let file = if direct {
                            crate::file_get_into::open_direct(&path)?
                        } else {
                            std::fs::File::open(&path)?
                        };
                        // What the file holds now (it may have changed since it was clamped).
                        let now = file.metadata()?.len().saturating_sub(offset);
                        let want = usize::try_from(now).map_or(want_len, |now| want_len.min(now));
                        if straight {
                            let Some(w) = win.as_mut() else {
                                bail!("internal error: the range window was lost");
                            };
                            if want > w.len() {
                                bail!(
                                    "range read of {want} bytes does not fit a window of {}",
                                    w.len()
                                );
                            }
                            // SAFETY: `want <= w.len()`.
                            let n = unsafe { read_into_window(&file, offset, w, want, block)? };
                            // Never short data: the file shrank while it was being read.
                            if n < want {
                                return Err(shrank(n as u64, want as u64).into());
                            }
                            return Ok(RangeRead::Filled(n));
                        }
                        let ptr = match (own.as_mut(), lease.as_deref_mut()) {
                            (Some(o), _) => o.as_mut_ptr(),
                            (None, Some(l)) => l.as_mut_ptr(),
                            (None, None) => bail!("internal error: no range-read buffer"),
                        };
                        // SAFETY: the buffer holds `aligned_length` bytes.
                        let bytes_read = unsafe {
                            read_until(
                                &file,
                                SendPtr(ptr),
                                aligned_length,
                                aligned_offset,
                                offset_adjustment + want,
                            )?
                        };
                        // Never short data: the file shrank while it was being read.
                        if bytes_read < offset_adjustment + want && want > 0 {
                            let got = bytes_read.saturating_sub(offset_adjustment);
                            return Err(shrank(got as u64, want as u64).into());
                        }
                        // The requested subrange: only bytes the kernel wrote ([0, bytes_read)).
                        let start = offset_adjustment.min(bytes_read);
                        let end = start.saturating_add(want).min(bytes_read);
                        if let Some(w) = win.as_mut() {
                            // A window that is not aligned cannot be read into with O_DIRECT:
                            // one copy, straight from the aligned read buffer.
                            let n = end - start;
                            if n > w.len() {
                                bail!(
                                    "range read of {n} bytes does not fit a window of {}",
                                    w.len()
                                );
                            }
                            // SAFETY: `[start, end)` is inside `[0, bytes_read)`, which pread
                            // initialised; the window is a separate allocation, `n <= w.len()`.
                            w[..n].copy_from_slice(unsafe {
                                std::slice::from_raw_parts(ptr.add(start), n)
                            });
                            return Ok(RangeRead::Filled(n));
                        }
                        // The result IS a slice of the buffer that was read into (`[start, end)`
                        // was written by pread); it is freed when the last `Bytes` view drops.
                        let Some(buf) = own.take() else {
                            bail!("internal error: a range result has no buffer of its own");
                        };
                        Ok(RangeRead::Bytes(Bytes::from_owner(AlignedBytes {
                            buf,
                            start,
                            len: end - start,
                        })))
                    })();
                    drop(own);
                    drop(lease);
                    (result, win)
                })
                .await?;
            *window = win;
            result
        }
    }

    /// Without O_DIRECT a `direct://` range read is refused, never done buffered (#318).
    #[cfg(not(unix))]
    async fn try_read_range_direct_into(
        &self,
        _path: &Path,
        _offset: u64,
        _length: Option<u64>,
        _window: &mut Option<BytesMut>,
    ) -> Result<RangeRead> {
        Err(direct_unsupported())
    }

    /// The `O_DIRECT` range-engine download (unix). The engine's ranges are whole blocks and its
    /// master buffer starts on a page, so every range is read straight into its window of the
    /// result; only a last partial block is copied. A failed O_DIRECT read fails the download
    /// with that error (#318).
    #[cfg(unix)]
    async fn o_direct_range_download(
        &self,
        engine: &RangeEngine,
        uri: &str,
        object_size: u64,
    ) -> Result<(Bytes, crate::range_engine_generic::RangeDownloadStats)> {
        let store = self.clone();
        let path = Self::uri_to_path(uri)?;
        // The engine reports a failed range as text, which would lose the OS error: keep the
        // first one here and return it.
        let failure: Arc<std::sync::Mutex<Option<anyhow::Error>>> = Arc::default();
        let fill_range = {
            let (path, failure) = (path.clone(), Arc::clone(&failure));
            move |offset: u64, window: BytesMut| {
                let store = store.clone();
                let path = path.clone();
                let failure = Arc::clone(&failure);
                async move {
                    let want = window.len() as u64;
                    let mut slot = Some(window);
                    let read = store
                        .try_read_range_direct_into(&path, offset, Some(want), &mut slot)
                        .await;
                    match read {
                        Ok(RangeRead::Filled(n)) => match slot.take() {
                            Some(window) => Ok((window, n)),
                            None => bail!("internal error: the range window was lost"),
                        },
                        Ok(RangeRead::Bytes(_)) => {
                            bail!("internal error: a window read returned bytes")
                        }
                        Err(e) => {
                            failure
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                .get_or_insert(e);
                            bail!("range read failed")
                        }
                    }
                }
            }
        };
        engine
            .download_into_master(object_size, false, fill_range, None)
            .await
            .map_err(|engine_error| {
                let cause = failure
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
                    .unwrap_or(engine_error);
                direct_failure("range read", &path, cause)
            })
    }

    /// Without O_DIRECT a `direct://` download is refused, never done buffered (#318).
    #[cfg(not(unix))]
    async fn o_direct_range_download(
        &self,
        _engine: &RangeEngine,
        _uri: &str,
        _object_size: u64,
    ) -> Result<(Bytes, crate::range_engine_generic::RangeDownloadStats)> {
        Err(direct_unsupported())
    }

    /// Get file using RangeEngine for concurrent downloads
    async fn get_with_range_engine(&self, uri: &str, object_size: u64) -> Result<Bytes> {
        debug!(
            "DirectIO using RangeEngine: uri={}, size={} MB, threshold={} MB",
            uri,
            object_size / (1024 * 1024),
            self.config.range_engine.min_split_size / (1024 * 1024)
        );

        let mut engine_config = self.config.range_engine.clone();
        if self.config.direct_io {
            // Whole blocks, so that every range can be read straight into the result.
            engine_config.chunk_size = engine_config
                .chunk_size
                .max(1)
                .checked_next_multiple_of(self.alignment())
                .unwrap_or(engine_config.chunk_size);
        }
        let engine = RangeEngine::new(engine_config);

        let (bytes, stats) = if self.config.direct_io {
            self.o_direct_range_download(&engine, uri, object_size)
                .await?
        } else {
            // Buffered mode (Rule #1): no alignment requirement, so every range is read with a
            // positional read straight into its segment of the master buffer, with no
            // per-range allocation and no copy.
            let path = Self::uri_to_path(uri)?;
            let fill_range = move |offset: u64, mut segment: BytesMut| {
                let path = path.clone();
                async move {
                    tokio::task::spawn_blocking(move || -> Result<(BytesMut, usize)> {
                        let file = std::fs::File::open(&path)?;
                        let read =
                            crate::file_store::read_full_at_std(&file, &mut segment, offset)?;
                        Ok((segment, read))
                    })
                    .await?
                }
            };
            engine
                .download_into_master(object_size, false, fill_range, None)
                .await?
        };

        info!(
            "DirectIO RangeEngine complete: {} MB in {:.2}s ({:.2} MB/s, {} ranges)",
            bytes.len() / (1024 * 1024),
            stats.elapsed_time.as_secs_f64(),
            stats.throughput_mbps(),
            stats.ranges_processed
        );

        Ok(bytes)
    }

    /// Simple file read without RangeEngine (for small files)
    async fn get_simple(&self, uri: &str, _size: u64) -> Result<Bytes> {
        let path = Self::uri_to_path(uri)?;
        trace!("DirectIO using simple read for file: {}", path.display());
        self.read_file_direct(&path).await
    }

    /// Recursively collect files in a directory. `scheme` is the scheme
    /// ("file" or "direct") the caller originally addressed this store
    /// with (audit #156 bug 6.2 / E4) -- see `path_to_uri`.
    async fn collect_files_recursive(
        dir: &Path,
        prefix: &str,
        scheme: &str,
        results: &mut Vec<String>,
    ) -> Result<()> {
        let mut entries = fs::read_dir(dir).await?;

        while let Some(entry) = entries.next_entry().await? {
            let entry_path = entry.path();
            let file_name = entry_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("");

            if entry_path.is_dir() {
                let new_prefix = if prefix.is_empty() {
                    file_name.to_string()
                } else {
                    format!("{}/{}", prefix, file_name)
                };
                Box::pin(Self::collect_files_recursive(
                    &entry_path,
                    &new_prefix,
                    scheme,
                    results,
                ))
                .await?;
            } else {
                let file_uri = Self::path_to_uri(&entry_path, scheme);
                results.push(file_uri);
            }
        }

        Ok(())
    }
}

#[async_trait]
impl ObjectStore for ConfigurableFileSystemObjectStore {
    async fn get(&self, uri: &str) -> Result<Bytes> {
        if !Self::is_valid_file_uri(uri) {
            bail!("FileSystemObjectStore expected file:// or direct:// URI");
        }
        let path = Self::uri_to_path(uri)?;
        debug!("ConfigurableFileSystemObjectStore::get uri='{}'", uri);

        if !path.exists() {
            bail!("File not found: {}", path.display());
        }

        if !path.is_file() {
            bail!("Path is not a file: {}", path.display());
        }

        // Get file size to determine if we should use RangeEngine
        let metadata = fs::metadata(&path).await?;
        let size = metadata.len();

        // Use RangeEngine for large files if enabled
        if self.config.enable_range_engine && size >= self.config.range_engine.min_split_size {
            return self.get_with_range_engine(uri, size).await;
        }

        // Use simple read for small files or when RangeEngine disabled
        self.get_simple(uri, size).await
    }

    /// Caller-buffer GET (#295, #267), for `file://` and `direct://` URIs alike, read the way
    /// this store's `get` reads: with O_DIRECT when `direct_io` is set (an aligned destination
    /// straight into the caller's buffer, an unaligned one through the bounce pool), with
    /// positional buffered reads otherwise. See `crate::file_get_into`.
    async fn get_into(&self, uri: &str, dst: &mut [u8], progress: &ReceiveProgress) -> Result<()> {
        if !Self::is_valid_file_uri(uri) {
            bail!("FileSystemObjectStore expected file:// or direct:// URI");
        }
        let path = Self::uri_to_path(uri)?;
        debug!(
            "ConfigurableFileSystemObjectStore::get_into uri='{}', expected_len={}",
            uri,
            dst.len()
        );
        let copied = self.check_caller_memory(dst.as_ptr(), dst.len(), "get_into")?;
        if let Some(copied) = copied {
            progress.set_copied_because_unaligned(copied);
        }
        let spec = crate::file_get_into::LocalRead {
            path: &path,
            provider: crate::file_get_into::provider_of(uri),
            direct: self
                .config
                .direct_io
                .then(|| crate::file_get_into::DirectParams {
                    alignment: self.alignment(),
                    min_io_size: self.config.min_io_size,
                }),
            page_cache: None,
        };
        crate::file_get_into::get_into(&spec, dst, progress).await?;
        if let Some(copied) = copied {
            note_transfer(copied);
        }
        Ok(())
    }

    /// Typed HEAD from `stat`: `Ok(None)` for a missing file, an error for a directory.
    async fn head(&self, uri: &str) -> Result<Option<HeadMetadata>> {
        if !Self::is_valid_file_uri(uri) {
            bail!("FileSystemObjectStore expected file:// or direct:// URI");
        }
        let path = Self::uri_to_path(uri)?;
        debug!("ConfigurableFileSystemObjectStore::head uri='{}'", uri);
        crate::file_get_into::head(&path, crate::file_get_into::provider_of(uri)).await
    }

    async fn get_range(&self, uri: &str, offset: u64, length: Option<u64>) -> Result<Bytes> {
        if !Self::is_valid_file_uri(uri) {
            bail!("FileSystemObjectStore expected file:// or direct:// URI");
        }
        let path = Self::uri_to_path(uri)?;
        debug!(
            "ConfigurableFileSystemObjectStore::get_range uri='{}', offset={}, length={:?}",
            uri, offset, length
        );

        if !path.exists() {
            bail!("File not found: {}", path.display());
        }

        if !path.is_file() {
            bail!("Path is not a file: {}", path.display());
        }

        self.read_range_direct(&path, offset, length).await
    }

    async fn put(&self, uri: &str, data: Bytes) -> Result<()> {
        self.put_with_report(uri, data).await.map(drop)
    }

    async fn put_with_report(&self, uri: &str, data: Bytes) -> Result<TransferReport> {
        if !Self::is_valid_file_uri(uri) {
            bail!("FileSystemObjectStore expected file:// or direct:// URI");
        }
        let path = Self::uri_to_path(uri)?;
        debug!(
            "ConfigurableFileSystemObjectStore::put uri='{}', {} bytes",
            uri,
            data.len()
        );

        let copied = self.check_caller_memory(data.as_ptr(), data.len(), "put")?;
        // Bytes→&[u8] via .as_ref() is zero-copy (just returns pointer to Arc'd buffer)
        self.write_file_direct(&path, data).await?;
        if let Some(copied) = copied {
            note_transfer(copied);
        }
        Ok(TransferReport {
            copied_because_unaligned: copied,
        })
    }

    async fn put_multipart(&self, uri: &str, data: Bytes, part_size: Option<usize>) -> Result<()> {
        if !Self::is_valid_file_uri(uri) {
            bail!("FileSystemObjectStore expected file:// or direct:// URI");
        }
        debug!(
            "ConfigurableFileSystemObjectStore::put_multipart uri='{}', {} bytes, part_size={:?}",
            uri,
            data.len(),
            part_size
        );

        // A local file has no parts: "multipart" is the same single write as `put`, with
        // the same large aligned O_DIRECT writes and the same errors. (It used to write
        // `part_size` chunks - 4 KiB by default - each zero-padded to the alignment, which
        // also put padding INSIDE the file when `part_size` was not an alignment multiple.)
        self.put(uri, data).await
    }

    async fn list(&self, uri_prefix: &str, recursive: bool) -> Result<Vec<String>> {
        if !Self::is_valid_file_uri(uri_prefix) {
            bail!("FileSystemObjectStore expected file:// or direct:// URI");
        }
        let base_path = Self::uri_to_path(uri_prefix)?;
        let scheme = Self::scheme_of(uri_prefix);
        debug!(
            "ConfigurableFileSystemObjectStore::list prefix='{}', recursive={}",
            uri_prefix, recursive
        );
        let mut results = Vec::new();

        if !base_path.exists() {
            return Ok(results); // Empty list for non-existent paths
        }

        if base_path.is_file() {
            // If the prefix points to a file, return just that file
            results.push(Self::path_to_uri(&base_path, scheme));
            return Ok(results);
        }

        if base_path.is_dir() {
            if recursive {
                Self::collect_files_recursive(&base_path, "", scheme, &mut results).await?;
            } else {
                // Non-recursive: only direct children
                let mut entries = fs::read_dir(&base_path).await?;
                while let Some(entry) = entries.next_entry().await? {
                    let entry_path = entry.path();
                    if entry_path.is_file() {
                        results.push(Self::path_to_uri(&entry_path, scheme));
                    }
                }
            }
        }

        Ok(results)
    }

    fn list_stream<'a>(
        &'a self,
        uri_prefix: &'a str,
        recursive: bool,
    ) -> std::pin::Pin<Box<dyn futures::stream::Stream<Item = Result<String>> + Send + 'a>> {
        Box::pin(async_stream::stream! {
            // For file://, delegate to buffered list() since filesystem operations are fast
            // Streaming doesn't provide significant benefit for local filesystem
            match self.list(uri_prefix, recursive).await {
                Ok(keys) => {
                    for key in keys {
                        yield Ok(key);
                    }
                }
                Err(e) => yield Err(e),
            }
        })
    }

    async fn stat(&self, uri: &str) -> Result<ObjectMetadata> {
        if !Self::is_valid_file_uri(uri) {
            bail!("FileSystemObjectStore expected file:// or direct:// URI");
        }
        let path = Self::uri_to_path(uri)?;
        debug!("ConfigurableFileSystemObjectStore::stat uri='{}'", uri);

        if !path.exists() {
            bail!("File not found: {}", path.display());
        }

        if !path.is_file() {
            bail!("Path is not a file: {}", path.display());
        }

        Self::metadata_from_path(&path).await
    }

    async fn delete(&self, uri: &str) -> Result<()> {
        if !Self::is_valid_file_uri(uri) {
            bail!("FileSystemObjectStore expected file:// or direct:// URI");
        }
        let path = Self::uri_to_path(uri)?;
        debug!("ConfigurableFileSystemObjectStore::delete uri='{}'", uri);

        if !path.exists() {
            // Already deleted, consider it success
            return Ok(());
        }

        if path.is_file() {
            fs::remove_file(&path).await?;
        } else if path.is_dir() {
            fs::remove_dir_all(&path).await?;
        }

        Ok(())
    }

    async fn delete_batch(&self, uris: &[String]) -> Result<()> {
        // FileSystemObjectStore: delete files concurrently
        use futures::stream::{self, StreamExt};
        debug!(
            "ConfigurableFileSystemObjectStore::delete_batch {} URIs",
            uris.len()
        );

        let max_concurrency = (uris.len() / 10).clamp(10, 100);
        let uris_owned: Vec<String> = uris.to_vec();

        let deletions = stream::iter(uris_owned)
            .map(|uri| async move { self.delete(&uri).await })
            .buffer_unordered(max_concurrency);

        let results: Vec<Result<()>> = deletions.collect().await;
        for result in results {
            result?;
        }

        Ok(())
    }

    async fn delete_prefix(&self, uri_prefix: &str) -> Result<()> {
        if !Self::is_valid_file_uri(uri_prefix) {
            bail!("FileSystemObjectStore expected file:// or direct:// URI");
        }
        let base_path = Self::uri_to_path(uri_prefix)?;
        debug!(
            "ConfigurableFileSystemObjectStore::delete_prefix prefix='{}'",
            uri_prefix
        );

        if !base_path.exists() {
            return Ok(()); // Nothing to delete
        }

        if base_path.is_file() {
            fs::remove_file(&base_path).await?;
        } else if base_path.is_dir() {
            // Collect all files under the prefix and delete them
            let files = self.list(uri_prefix, true).await?;
            for file_uri in files {
                self.delete(&file_uri).await?;
            }

            // Try to remove the directory if it's empty
            if (fs::remove_dir(&base_path).await).is_err() {
                // Directory might not be empty due to subdirectories
                // For now, we'll leave non-empty directories
            }
        }

        Ok(())
    }

    async fn create_container(&self, name: &str) -> Result<()> {
        let path = PathBuf::from(name);
        fs::create_dir_all(&path).await?;
        Ok(())
    }

    async fn delete_container(&self, name: &str) -> Result<()> {
        let path = PathBuf::from(name);

        if !path.exists() {
            return Ok(()); // Already deleted
        }

        if path.is_dir() {
            fs::remove_dir(&path).await?; // Only removes empty directories
        } else {
            bail!("Path is not a directory: {}", path.display());
        }

        Ok(())
    }

    /// `mkdir` is the `file://` behaviour (`create_dir_all`): O_DIRECT is irrelevant
    /// to a directory operation. Not recorded in the op-log (#229).
    async fn mkdir(&self, uri: &str) -> Result<()> {
        if !Self::is_valid_file_uri(uri) {
            bail!("FileSystemObjectStore expected file:// or direct:// URI");
        }
        crate::file_store::mkdir_path(&Self::uri_to_path(uri)?).await
    }

    /// `rmdir` is the `file://` behaviour: `remove_dir` (empty directories only) or
    /// `remove_dir_all`; a missing directory is success (#229).
    async fn rmdir(&self, uri: &str, recursive: bool) -> Result<()> {
        if !Self::is_valid_file_uri(uri) {
            bail!("FileSystemObjectStore expected file:// or direct:// URI");
        }
        crate::file_store::rmdir_path(&Self::uri_to_path(uri)?, recursive).await
    }

    /// `rename` is the filesystem's atomic `rename(2)` (below), not copy + delete.
    fn has_native_rename(&self) -> bool {
        true
    }

    async fn rename(&self, src_uri: &str, dst_uri: &str) -> Result<()> {
        if !Self::is_valid_file_uri(src_uri) {
            bail!("FileSystemObjectStore expected file:// or direct:// URI for source");
        }
        if !Self::is_valid_file_uri(dst_uri) {
            bail!("FileSystemObjectStore expected file:// or direct:// URI for destination");
        }

        let src_path = Self::uri_to_path(src_uri)?;
        let dst_path = Self::uri_to_path(dst_uri)?;

        if !src_path.exists() {
            bail!("Source file not found: {}", src_path.display());
        }

        // Create parent directories for destination if they don't exist
        if let Some(parent) = dst_path.parent() {
            fs::create_dir_all(parent).await?;
        }

        // Use tokio::fs::rename for atomic filesystem rename operation
        fs::rename(&src_path, &dst_path).await?;
        Ok(())
    }

    async fn get_writer(&self, uri: &str) -> Result<Box<dyn ObjectWriter>> {
        if !Self::is_valid_file_uri(uri) {
            bail!("FileSystemObjectStore expected file:// or direct:// URI");
        }

        let path = Self::uri_to_path(uri)?;

        // For direct I/O, we might want a specialized writer, but for now use the same
        // as regular filesystem with potential for future direct I/O optimization
        Ok(Box::new(
            DirectIOWriter::new(path, (*self.config).clone()).await?,
        ))
    }

    async fn get_writer_with_compression(
        &self,
        uri: &str,
        compression: CompressionConfig,
    ) -> Result<Box<dyn ObjectWriter>> {
        if !Self::is_valid_file_uri(uri) {
            bail!("FileSystemObjectStore expected file:// or direct:// URI");
        }

        let path = Self::uri_to_path(uri)?;

        // For direct I/O with compression
        Ok(Box::new(
            DirectIOWriter::new_with_compression(path, (*self.config).clone(), compression).await?,
        ))
    }

    async fn create_writer(
        &self,
        uri: &str,
        options: WriterOptions,
    ) -> Result<Box<dyn ObjectWriter>> {
        if !Self::is_valid_file_uri(uri) {
            bail!("FileSystemObjectStore expected file:// or direct:// URI");
        }

        let path = Self::uri_to_path(uri)?;

        // Create DirectIOWriter with optional compression
        if let Some(compression) = options.compression {
            Ok(Box::new(
                DirectIOWriter::new_with_compression(path, (*self.config).clone(), compression)
                    .await?,
            ))
        } else {
            Ok(Box::new(
                DirectIOWriter::new(path, (*self.config).clone()).await?,
            ))
        }
    }
}

impl ConfigurableFileSystemObjectStore {
    #[inline]
    pub fn boxed(config: FileSystemConfig) -> Box<dyn ObjectStore> {
        Box::new(Self::new(config))
    }

    #[inline]
    pub fn boxed_direct_io() -> Box<dyn ObjectStore> {
        Box::new(Self::with_direct_io())
    }

    #[inline]
    pub fn boxed_high_performance() -> Box<dyn ObjectStore> {
        Box::new(Self::high_performance())
    }
}

/// Test hook for the range-read admission tests: reads of files under an armed prefix park inside
/// the blocking read (after admission, before any I/O) until released.
#[cfg(test)]
pub(crate) mod range_read_hold {
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Condvar, Mutex, PoisonError};
    use std::time::{Duration, Instant};

    pub(crate) struct Hold {
        prefix: PathBuf,
        state: Mutex<(usize, bool)>, // (reads parked so far, released)
        cv: Condvar,
    }

    /// Arms a hold for its lifetime; dropping it releases every parked read and disarms.
    pub(crate) struct HoldGuard(pub(crate) Arc<Hold>);

    impl std::ops::Deref for HoldGuard {
        type Target = Hold;
        fn deref(&self) -> &Hold {
            &self.0
        }
    }

    impl Drop for HoldGuard {
        fn drop(&mut self) {
            self.0.release();
            ARMED
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .retain(|h| !Arc::ptr_eq(h, &self.0));
        }
    }

    static ARMED: Mutex<Vec<Arc<Hold>>> = Mutex::new(Vec::new());

    impl Hold {
        pub(crate) fn arm(prefix: &Path) -> HoldGuard {
            let hold = Arc::new(Hold {
                prefix: prefix.to_owned(),
                state: Mutex::new((0, false)),
                cv: Condvar::new(),
            });
            ARMED
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(hold.clone());
            HoldGuard(hold)
        }

        /// Wait until `n` reads are parked; false on timeout.
        pub(crate) fn wait_parked(&self, n: usize, timeout: Duration) -> bool {
            let deadline = Instant::now() + timeout;
            let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            while st.0 < n {
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return false;
                }
                st = self
                    .cv
                    .wait_timeout(st, left)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
            }
            true
        }

        pub(crate) fn parked(&self) -> usize {
            self.state.lock().unwrap_or_else(PoisonError::into_inner).0
        }

        pub(crate) fn release(&self) {
            self.state.lock().unwrap_or_else(PoisonError::into_inner).1 = true;
            self.cv.notify_all();
        }
    }

    pub(crate) fn hold_if_armed(path: &Path) {
        let hold = ARMED
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .find(|h| path.starts_with(&h.prefix))
            .cloned();
        let Some(hold) = hold else { return };
        let mut st = hold.state.lock().unwrap_or_else(PoisonError::into_inner);
        st.0 += 1;
        hold.cv.notify_all();
        while !st.1 {
            st = hold.cv.wait(st).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

#[cfg(test)]
mod try_read_range_direct_tests {
    use super::*;

    // RED-then-GREEN regression tests for s3dlio issue #156 bug 6.1 (C6).
    //
    // Bug: `try_read_range_direct`'s `length=None` branch computed the
    // read length as `std::fs::metadata(path).unwrap().len() - offset`.
    // Two independent panics:
    //   (a) `.unwrap()` on the metadata() call — panics if the file
    //       can't be stat'd, most notably the TOCTOU window where a
    //       caller's earlier `path.exists()` check passed but the file
    //       was unlinked before this call runs.
    //   (b) even when metadata() succeeds, `metadata.len() - offset`
    //       underflows (u64) whenever the caller passes an `offset`
    //       larger than the file's actual size.
    //
    // These are white-box unit tests (calling the private method
    // directly) because reliably forcing the TOCTOU race through the
    // public `get_range()` API — whose own `path.exists()` guard runs
    // first — isn't deterministic; see the adequacy note in
    // docs/implementation-plans/v0.9.109-audit-fix-plan.md §11 (C6/6.1b:
    // "TOCTOU race, hard to reproduce reliably"). Calling the vulnerable
    // function directly with a path that's already missing reproduces
    // the same failure mode deterministically. Neither panic requires
    // O_DIRECT to actually be supported by the underlying filesystem —
    // both occur in plain Rust code before any O_DIRECT syscall is
    // attempted, so a tmpfs-backed TempDir is sufficient.

    #[tokio::test]
    async fn missing_file_is_a_clean_error_not_a_panic() {
        let temp_dir = tempfile::TempDir::new().unwrap();
        let missing = temp_dir.path().join("does-not-exist.dat");
        let store = ConfigurableFileSystemObjectStore::with_direct_io();

        let result = store.try_read_range_direct(&missing, 0, None).await;
        assert!(
            result.is_err(),
            "a missing file (TOCTOU-equivalent: unlinked before this call) must be a clean \
             Err, not a panic from metadata().unwrap()"
        );
    }

    #[tokio::test]
    async fn offset_past_eof_is_empty_not_an_underflow_panic() {
        let temp_dir = tempfile::TempDir::new().unwrap();
        let path = temp_dir.path().join("small.dat");
        tokio::fs::write(&path, vec![0u8; 100]).await.unwrap();
        let store = ConfigurableFileSystemObjectStore::with_direct_io();

        let result = store.try_read_range_direct(&path, 1_000_000, None).await;
        assert!(
            result.expect("empty, as on file://").is_empty(),
            "offset (1_000_000) exceeding the file's actual size (100 bytes) is an empty result, \
             not a `metadata.len() - offset` u64 underflow panic"
        );
    }

    #[tokio::test]
    async fn offset_within_file_size_still_works() {
        // Sanity check: the fix must not break the normal case. A buffered store, so that the
        // test means the same on a filesystem without O_DIRECT.
        let temp_dir = tempfile::TempDir::new().unwrap();
        let store = ConfigurableFileSystemObjectStore::new(FileSystemConfig::default());
        let uri = format!("file://{}/normal.dat", temp_dir.path().to_str().unwrap());
        let data = vec![0xABu8; 4096];
        store.put(&uri, Bytes::from(data)).await.unwrap();

        let bytes = store
            .get_range(&uri, 100, None)
            .await
            .expect("a valid in-range offset must still succeed");
        assert_eq!(bytes.len(), 4096 - 100);
    }
}

/// R5: an oversized range read must decide its path by the required size BEFORE taking a pool
/// buffer. It used to take a pooled buffer (and permit) first, find it too small, allocate its own
/// and keep the unused lease for the whole read - enough oversized reads then held every permit
/// and starved the reads that fit.
#[cfg(test)]
mod oversized_range_admission_tests {
    use super::range_read_hold::Hold;
    use super::*;
    use std::sync::Arc;
    use std::time::Duration;

    const BUF: usize = 64 * 1024;
    const CAP: usize = 2;

    fn scratch() -> tempfile::TempDir {
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/tmp");
        std::fs::create_dir_all(&base).unwrap();
        tempfile::TempDir::new_in(base).unwrap()
    }

    fn pattern(len: usize, seed: usize) -> Vec<u8> {
        (0..len).map(|i| ((i * 31 + seed) % 251) as u8).collect()
    }

    fn store() -> (
        Arc<ConfigurableFileSystemObjectStore>,
        Arc<crate::memory::BufferPool>,
    ) {
        let pool = BufferPoolConfig {
            capacity: CAP,
            buffer_size: BUF,
            alignment: 4096,
        }
        .build()
        .unwrap();
        let config = FileSystemConfig {
            buffer_pool: Some(pool.clone()),
            ..FileSystemConfig::default() // buffered pread: no O_DIRECT needed for admission
        };
        (
            Arc::new(ConfigurableFileSystemObjectStore::new(config)),
            pool,
        )
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn held_oversized_reads_take_no_pool_buffer_and_do_not_starve_small_reads() {
        let dir = scratch();
        let big = dir.path().join("big.dat");
        let small = dir.path().join("small.dat");
        let big_data = pattern(4 * BUF, 1);
        let small_data = pattern(8192, 2);
        std::fs::write(&big, &big_data).unwrap();
        std::fs::write(&small, &small_data).unwrap();
        let (store, pool) = store();
        let hold = Hold::arm(&big);

        // More oversized reads than there are permits: all are held inside the blocking read.
        let want = 3 * BUF + 100; // needs 4 pool buffers' worth: cannot use a pooled buffer
        let mut oversized = Vec::new();
        for _ in 0..(2 * CAP) {
            let (store, big) = (store.clone(), big.clone());
            oversized.push(tokio::spawn(async move {
                store
                    .try_read_range_direct(&big, 0, Some(want as u64))
                    .await
            }));
        }
        let h = hold.0.clone();
        assert!(
            tokio::task::spawn_blocking(move || h.wait_parked(CAP, Duration::from_secs(20)))
                .await
                .unwrap(),
            "the oversized reads never got admitted"
        );
        assert_eq!(
            pool.capacity(),
            CAP,
            "oversized reads hold pooled permits/buffers they do not use"
        );
        assert_eq!(pool.private_available(), 0, "private admission is bounded");
        assert_eq!(
            hold.parked(),
            CAP,
            "more oversized reads than the admission bound"
        );

        // A read that fits is not starved by the held oversized reads.
        let small_read = tokio::time::timeout(
            Duration::from_secs(10),
            store.try_read_range_direct(&small, 0, Some(4096)),
        )
        .await
        .expect("a small read was starved by held oversized reads")
        .unwrap();
        assert_eq!(small_read.as_ref(), &small_data[..4096]);

        hold.release();
        for task in oversized {
            let got = task.await.unwrap().unwrap();
            assert_eq!(got.as_ref(), &big_data[..want]);
        }
        assert_eq!(pool.capacity(), CAP, "pooled permits not all returned");
        assert_eq!(
            pool.private_available(),
            CAP,
            "private permits not all returned"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_read_that_fits_takes_nothing_from_the_pool() {
        let dir = scratch();
        let file = dir.path().join("fits.dat");
        let data = pattern(BUF, 3);
        std::fs::write(&file, &data).unwrap();
        let (store, pool) = store();
        let hold = Hold::arm(&file);
        let read = {
            let (store, file) = (store.clone(), file.clone());
            tokio::spawn(async move {
                store
                    .try_read_range_direct(&file, 0, Some(BUF as u64))
                    .await
            })
        };
        let h = hold.0.clone();
        assert!(
            tokio::task::spawn_blocking(move || h.wait_parked(1, Duration::from_secs(20)))
                .await
                .unwrap()
        );
        assert_eq!(
            pool.capacity(),
            CAP,
            "a fitting read reads into the buffer it returns, not a pooled one"
        );
        assert_eq!(
            pool.private_available(),
            CAP,
            "and need no private admission"
        );
        hold.release();
        assert_eq!(read.await.unwrap().unwrap().as_ref(), &data[..]);
        assert_eq!(pool.capacity(), CAP);
    }
}

/// R6: when the shared bounce pool cannot serve a PUT (it could not be created, or it cannot give
/// the requested alignment) the PUT still succeeds - availability first - with a private per-call
/// bounce buffer. That memory is outside the pooled cap, so it must be COUNTED
/// (`BounceStats::implicit_fallbacks` / `implicit_fallback_bytes`, with the cause), not silent.
/// One test: the counters are process-wide, so the scenarios run one after the other.
#[cfg(all(test, unix))]
mod implicit_bounce_accounting_tests {
    use super::*;
    use crate::direct_bounce::{bounce_stats, test_seam::NoPool, PutStrategy};
    use std::sync::atomic::AtomicBool;

    fn scratch() -> tempfile::TempDir {
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/tmp");
        std::fs::create_dir_all(&base).unwrap();
        tempfile::TempDir::new_in(base).unwrap()
    }

    fn put(path: &Path, data: &[u8], alignment: usize) {
        let open = || {
            std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(path)
        };
        let cancel = AtomicBool::new(false);
        write_all_direct_with(
            &open,
            data,
            alignment,
            PutStrategy::Pooled,
            &AlignedBuf::new,
            false,
            &cancel,
        )
        .expect("the PUT must succeed without the pool (availability first)");
        assert_eq!(std::fs::read(path).unwrap(), data, "content");
    }

    #[test]
    fn implicit_private_bounce_allocations_are_counted_with_their_cause() {
        let cap = crate::direct_bounce::config().buffer_size;
        let dir = scratch();
        let len = 3 * 1024 * 1024 + 5;
        assert!(
            round_up(len, 8192) <= cap,
            "needs a bounce size of at least 4 MiB"
        );
        // Never page-aligned: the source must be bounced.
        let backing: Vec<u8> = (0..len + 1).map(|i| (i * 7 + 3) as u8).collect();
        let data = &backing[1..];

        // 1. A normal PUT is served by the pool: nothing implicit.
        let before = bounce_stats();
        put(&dir.path().join("pooled.bin"), data, 4096);
        let after = bounce_stats();
        assert_eq!(
            after.implicit_fallbacks, before.implicit_fallbacks,
            "pooled PUT counted"
        );
        assert_eq!(
            after.implicit_fallback_bytes,
            before.implicit_fallback_bytes
        );
        assert!(after.leases[0] > before.leases[0], "the pool was not used");

        // 2. The pool cannot be created (injected): one counted private buffer, cause recorded,
        //    (pool lease counters are process-wide and other tests lease concurrently, so the cause
        //    counters, not leases, prove the pool was not used).
        let before = bounce_stats();
        {
            let _no_pool = NoPool::inject();
            put(&dir.path().join("nopool.bin"), data, 4096);
        }
        let after = bounce_stats();
        assert_eq!(
            after.implicit_fallbacks[0],
            before.implicit_fallbacks[0] + 1
        );
        assert_eq!(after.implicit_fallbacks[1], before.implicit_fallbacks[1]);
        assert_eq!(
            after.implicit_fallback_bytes,
            before.implicit_fallback_bytes + round_up(len, 4096) as u64,
            "the bytes of the private buffer"
        );
        assert_eq!(after.pool_unavailable, before.pool_unavailable + 1);
        assert_eq!(after.alignment_mismatches, before.alignment_mismatches);
        assert_eq!(
            after.fallback_live_bytes, 0,
            "an implicit buffer is not a busy fallback"
        );

        // 3. The pool's buffers are page-aligned; a stricter alignment cannot be served by them.
        let before = bounce_stats();
        put(&dir.path().join("align.bin"), data, 8192);
        let after = bounce_stats();
        assert_eq!(
            after.implicit_fallbacks[0],
            before.implicit_fallbacks[0] + 1
        );
        assert_eq!(
            after.implicit_fallback_bytes,
            before.implicit_fallback_bytes + round_up(len, 8192) as u64
        );
        assert_eq!(after.alignment_mismatches, before.alignment_mismatches + 1);
        assert_eq!(after.pool_unavailable, before.pool_unavailable);

        // 4. A page-aligned source writes straight from memory and bounces only its one-page tail:
        //    that is by design (never pooled), not an implicit fallback.
        let mut aligned = AlignedBuf::new(8192 + 100, 4096).unwrap();
        let aligned_len = 8192 + 100;
        aligned.as_mut_slice()[..aligned_len].fill(0x5A);
        let before = bounce_stats();
        put(
            &dir.path().join("aligned.bin"),
            &aligned.as_slice()[..aligned_len],
            4096,
        );
        let after = bounce_stats();
        assert_eq!(
            after.implicit_fallbacks, before.implicit_fallbacks,
            "aligned tail counted"
        );
    }
}

#[cfg(test)]
mod path_to_uri_scheme_tests {
    use super::*;

    // RED-then-GREEN regression tests for s3dlio issue #156 bug 6.2 (E4).
    //
    // Bug: `path_to_uri` hardcoded the "file://" scheme unconditionally,
    // so `list()` on a `direct://`-addressed store returned `file://`
    // URIs for every entry. Round-tripping one of those URIs back through
    // `store_for_uri()` would silently route to the buffered `file://`
    // store instead of the O_DIRECT store the caller was actually using.

    #[test]
    fn scheme_of_direct_uri_is_direct() {
        assert_eq!(
            ConfigurableFileSystemObjectStore::scheme_of("direct:///tmp/x/"),
            "direct"
        );
    }

    #[test]
    fn scheme_of_file_uri_is_file() {
        assert_eq!(
            ConfigurableFileSystemObjectStore::scheme_of("file:///tmp/x/"),
            "file"
        );
    }

    #[test]
    fn path_to_uri_uses_the_given_scheme_not_a_hardcoded_one() {
        let path = Path::new("/tmp/x/data.bin");
        assert_eq!(
            ConfigurableFileSystemObjectStore::path_to_uri(path, "direct"),
            "direct:///tmp/x/data.bin"
        );
        assert_eq!(
            ConfigurableFileSystemObjectStore::path_to_uri(path, "file"),
            "file:///tmp/x/data.bin"
        );
    }

    #[tokio::test]
    async fn list_on_a_direct_scheme_store_returns_direct_scheme_uris() {
        let temp_dir = tempfile::TempDir::new().unwrap();
        let store = ConfigurableFileSystemObjectStore::with_direct_io();
        let base_uri = format!("direct://{}/", temp_dir.path().display());

        let file_uri = format!("{base_uri}data.bin");
        store
            .put(&file_uri, Bytes::from(vec![0u8; 4096]))
            .await
            .unwrap();

        let non_recursive = store.list(&base_uri, false).await.unwrap();
        assert!(
            non_recursive.iter().all(|u| u.starts_with("direct://")),
            "non-recursive list() on a direct:// store must return direct:// \
             URIs, got: {non_recursive:?}"
        );

        let recursive = store.list(&base_uri, true).await.unwrap();
        assert!(
            recursive.iter().all(|u| u.starts_with("direct://")),
            "recursive list() on a direct:// store must return direct:// \
             URIs, got: {recursive:?}"
        );
    }
}

#[cfg(test)]
mod direct_io_chunking_tests {
    //! Issue #244: a `direct://` PUT wrote ONE 4 KiB block per `write()` (512 MiB took 45 s).
    //! The planner tests are the structural proof (how many system calls, how large); the
    //! round-trip tests use a REAL O_DIRECT file.
    use super::*;
    use crate::constants::{DEFAULT_DIRECT_IO_BOUNCE_SIZE, DEFAULT_DIRECT_IO_WRITER_STAGING_SIZE};
    use crate::direct_bounce::{GetStrategy, PutStrategy, NEVER_CANCELLED};

    const A: usize = 4096;
    const MIB: usize = 1024 * 1024;
    const GIB: usize = 1024 * MIB;
    const BOUNCE: usize = 64 * MIB;
    const MAX_IO: usize = MAX_SINGLE_IO_BYTES;

    fn covered(steps: &[DirectIoStep], len: usize) {
        // Steps are contiguous from 0, in order, and cover exactly `len` payload bytes.
        let mut next = 0;
        for s in steps {
            let (offset, data_len, io_len) = match *s {
                DirectIoStep::FromSource { offset, len } => (offset, len, len),
                DirectIoStep::ViaBounce {
                    offset,
                    data_len,
                    io_len,
                } => (offset, data_len, io_len),
            };
            assert_eq!(offset, next, "gap or overlap in {steps:?}");
            assert_eq!(offset % A, 0, "every I/O offset must be aligned");
            assert_eq!(io_len % A, 0, "every I/O length must be aligned");
            assert!(data_len > 0 && data_len <= io_len);
            next += data_len;
        }
        assert_eq!(next, len);
    }

    #[test]
    fn aligned_gib_source_is_one_write() {
        let steps = plan_direct_write(GIB, 7 * A, A, BOUNCE, MAX_IO);
        assert_eq!(
            steps,
            vec![DirectIoStep::FromSource {
                offset: 0,
                len: GIB
            }]
        );
    }

    #[test]
    fn aligned_source_is_split_only_at_the_kernel_per_call_limit() {
        let len = 3 * GIB;
        let steps = plan_direct_write(len, 0, A, BOUNCE, MAX_IO);
        assert_eq!(steps.len(), 2, "{steps:?}");
        for s in &steps {
            match s {
                DirectIoStep::FromSource { len, .. } => assert!(*len <= MAX_IO),
                other => panic!("unexpected {other:?}"),
            }
        }
        covered(&steps, len);
    }

    #[test]
    fn aligned_source_with_unaligned_length_has_one_padded_tail_block() {
        let steps = plan_direct_write(GIB + 1, 0, A, BOUNCE, MAX_IO);
        assert_eq!(
            steps,
            vec![
                DirectIoStep::FromSource {
                    offset: 0,
                    len: GIB
                },
                DirectIoStep::ViaBounce {
                    offset: GIB,
                    data_len: 1,
                    io_len: A
                },
            ]
        );
    }

    /// The per-call arm with a 1 GiB cap (kept for comparison): an unaligned object up to 1 GiB
    /// is ONE write; the default pooled chunk is 16 MiB, so 1 GiB is 64 pipelined writes.
    #[test]
    fn per_call_gib_cap_is_one_write_and_the_default_pool_chunk_is_16_mib() {
        for len in [MIB + 3, 512 * MIB, GIB] {
            let steps = plan_direct_write(len, 16, A, GIB, MAX_IO);
            assert_eq!(steps.len(), 1, "{len}: {steps:?}");
        }
        assert_eq!(DEFAULT_DIRECT_IO_BOUNCE_SIZE, 16 * MIB);
        let steps = plan_direct_write(GIB, 16, A, DEFAULT_DIRECT_IO_BOUNCE_SIZE, MAX_IO);
        assert_eq!(steps.len(), 64);
    }

    #[test]
    fn unaligned_source_is_written_in_bounce_sized_writes() {
        let len = 512 * MIB;
        let steps = plan_direct_write(len, 16, A, BOUNCE, MAX_IO);
        assert_eq!(steps.len(), 8, "512 MiB at 64 MiB per write");
        for s in &steps {
            assert!(matches!(s, DirectIoStep::ViaBounce { io_len, .. } if *io_len == BOUNCE));
        }
        covered(&steps, len);
    }

    /// The regression itself: the old loop issued len/4096 writes.
    #[test]
    fn a_512_mib_payload_is_never_written_in_chunks_below_one_mib() {
        for src_addr in [0usize, 16, A, A + 1] {
            let len = 512 * MIB;
            let steps = plan_direct_write(len, src_addr, A, BOUNCE, MAX_IO);
            assert!(steps.len() <= 16, "{} writes for {len} bytes", steps.len());
            let (last, rest) = steps.split_last().unwrap();
            for s in rest.iter().chain(std::iter::once(last)) {
                let io = match s {
                    DirectIoStep::FromSource { len, .. } => *len,
                    DirectIoStep::ViaBounce { io_len, .. } => *io_len,
                };
                assert!(io >= MIB, "{s:?}");
            }
        }
    }

    #[test]
    fn tail_and_degenerate_sizes_are_planned_exactly() {
        for src_addr in [0usize, 16] {
            assert!(plan_direct_write(0, src_addr, A, BOUNCE, MAX_IO).is_empty());
            for len in [1, 4095, 4096, 4097, MIB + 3, 33 * MIB, 64 * MIB + 1] {
                let steps = plan_direct_write(len, src_addr, A, BOUNCE, MAX_IO);
                covered(&steps, len);
                assert!(steps.len() <= 2, "{len} -> {steps:?}");
            }
        }
        // A bounce smaller than the alignment is clamped to one alignment unit.
        let steps = plan_direct_write(3 * A + 5, 1, A, 1, MAX_IO);
        assert_eq!(steps.len(), 4);
        covered(&steps, 3 * A + 5);
    }

    #[test]
    fn planner_covers_every_size_around_the_boundaries() {
        let bounce = 8 * A;
        for src_addr in [0usize, 1] {
            for len in 0..(40 * A) {
                covered(&plan_direct_write(len, src_addr, A, bounce, 16 * A), len);
            }
        }
    }

    // --- real O_DIRECT round trips -------------------------------------------------

    #[cfg(unix)]
    mod real_files {
        use super::*;
        use std::os::unix::fs::OpenOptionsExt;

        /// A scratch dir on a filesystem that supports O_DIRECT (`S3DLIO_TEST_DIR`, else the
        /// cargo target dir). O_DIRECT is unsupported on tmpfs: then the test is SKIPPED with a
        /// message instead of failing in an unwrap.
        fn dir() -> Option<tempfile::TempDir> {
            let base = std::env::var_os("S3DLIO_TEST_DIR")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| {
                    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/tmp")
                });
            std::fs::create_dir_all(&base).unwrap();
            let d = tempfile::Builder::new()
                .prefix("direct-chunking-244-")
                .tempdir_in(base)
                .unwrap();
            let probe = std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .custom_flags(libc::O_DIRECT)
                .open(d.path().join("probe"));
            if let Err(e) = probe {
                let msg = format!(
                    "{} does not support O_DIRECT ({e}); set S3DLIO_TEST_DIR to a \
                     directory on a real filesystem (not tmpfs)",
                    d.path().display()
                );
                // CI sets S3DLIO_REQUIRE_ODIRECT_TESTS=1: a skip is then a failure.
                crate::test_env::skip(&msg);
                return None;
            }
            Some(d)
        }

        fn pattern(len: usize) -> Vec<u8> {
            (0..len)
                .map(|i| (i.wrapping_mul(131) ^ (i >> 8).wrapping_mul(7)) as u8)
                .collect()
        }

        fn open_direct_write(path: &Path) -> std::fs::File {
            std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .custom_flags(libc::O_DIRECT)
                .open(path)
                .expect("this filesystem must support O_DIRECT (not tmpfs)")
        }

        /// #296 review: a small PUT (own per-call buffer, no pool wait) that is cancelled before
        /// its blocking closure runs must not open the target: the old object stays intact.
        #[test]
        fn a_cancelled_small_put_leaves_the_old_object_intact() {
            let Some(d) = dir() else { return };
            let path = d.path().join("old.bin");
            let old = pattern(10_000);
            std::fs::write(&path, &old).unwrap();
            let cancelled = std::sync::atomic::AtomicBool::new(true);
            let opened = std::sync::atomic::AtomicBool::new(false);
            let open = || {
                opened.store(true, std::sync::atomic::Ordering::SeqCst);
                Ok(open_direct_write(&path))
            };
            let err = write_all_direct_with(
                &open,
                &pattern(3901),
                A,
                PutStrategy::Pooled,
                &AlignedBuf::new,
                false,
                &cancelled,
            )
            .expect_err("a cancelled small PUT must fail");
            assert!(crate::direct_bounce::is_cancelled(&err), "{err:#}");
            assert!(
                !opened.load(std::sync::atomic::Ordering::SeqCst),
                "the target was opened"
            );
            assert_eq!(std::fs::read(&path).unwrap(), old, "the old object changed");
        }

        /// #296: with `sync_writes` the whole-buffer PUT makes the TRUNCATE durable too (O_SYNC
        /// covers `write`, not `ftruncate`): exactly one fsync, and only when a truncate happened
        /// (an unaligned length); none without `sync_writes`.
        #[test]
        fn a_synced_put_fsyncs_after_the_truncate_only_when_it_truncated() {
            let Some(d) = dir() else { return };
            for (len, strategy) in [
                (1usize, PutStrategy::Pooled),
                (3901, PutStrategy::Pooled),
                (4096, PutStrategy::Pooled),
                (MIB + 3, PutStrategy::Pooled),
                (3901, PER_CALL_64MIB),
            ] {
                for sync in [false, true] {
                    let path = d.path().join("s.bin");
                    let raw = pattern(len);
                    let file = open_direct_write(&path);
                    let before = SYNC_CALLS.with(|c| c.get());
                    write_all_direct_with(
                        &|| file.try_clone(),
                        &raw,
                        A,
                        strategy,
                        &AlignedBuf::new,
                        sync,
                        &NEVER_CANCELLED,
                    )
                    .unwrap();
                    let syncs = SYNC_CALLS.with(|c| c.get()) - before;
                    let expected = u64::from(sync && len % A != 0);
                    assert_eq!(syncs, expected, "len {len} sync {sync}");
                    drop(file);
                    assert_eq!(std::fs::read(&path).unwrap(), raw);
                }
            }
        }

        const SIZES: [usize; 8] = [0, 1, 4095, 4096, 4097, MIB + 3, 33 * MIB, 64 * MIB + 5];

        fn check(len: usize, aligned_src: bool, strategy: PutStrategy) {
            let Some(d) = dir() else { return };
            let path = d.path().join("f.bin");
            let raw = pattern(len);

            // An aligned copy of the payload, or the plain Vec (16-byte aligned heap).
            let mut aligned = AlignedBuf::new(len.max(1), A).unwrap();
            let data: &[u8] = if aligned_src {
                aligned.as_mut_slice()[..len].copy_from_slice(&raw);
                &aligned.as_slice()[..len]
            } else {
                &raw
            };
            if aligned_src {
                assert_eq!(data.as_ptr() as usize % A, 0);
            }

            let file = open_direct_write(&path);
            write_all_direct_with(
                &|| file.try_clone(),
                data,
                A,
                strategy,
                &AlignedBuf::new,
                false,
                &NEVER_CANCELLED,
            )
            .expect("O_DIRECT write");
            drop(file);
            assert_eq!(std::fs::metadata(&path).unwrap().len() as usize, len);
            assert_eq!(std::fs::read(&path).unwrap(), raw, "len {len}");

            if len > 0 {
                let rf = std::fs::OpenOptions::new()
                    .read(true)
                    .custom_flags(libc::O_DIRECT)
                    .open(&path)
                    .unwrap();
                for get in [GetStrategy::Direct, GetStrategy::Pooled] {
                    let back = read_all_direct_with(&rf, len, A, get, &NEVER_CANCELLED)
                        .expect("O_DIRECT read");
                    assert_eq!(
                        back.as_ref(),
                        raw.as_slice(),
                        "read back {get:?}, len {len}"
                    );
                    assert_eq!(
                        back.as_ptr() as usize % A,
                        0,
                        "a direct GET must return page-aligned memory ({get:?}, len {len})"
                    );
                }
            }
        }

        const PER_CALL_1GIB: PutStrategy = PutStrategy::PerCall { cap: GIB };
        const PER_CALL_64MIB: PutStrategy = PutStrategy::PerCall { cap: BOUNCE };

        #[test]
        fn roundtrip_matrix_unaligned_source_pooled() {
            for len in SIZES {
                check(len, false, PutStrategy::Pooled);
            }
        }

        #[test]
        fn roundtrip_matrix_unaligned_source_per_call() {
            for len in SIZES {
                check(len, false, PER_CALL_1GIB);
                check(len, false, PER_CALL_64MIB);
            }
        }

        #[test]
        fn roundtrip_matrix_aligned_source() {
            for len in SIZES {
                check(len, true, PutStrategy::Pooled);
                check(len, true, PER_CALL_64MIB);
            }
        }

        /// Many pooled chunks through a real O_DIRECT file (130 MiB is nine chunks at the 16 MiB default).
        #[test]
        fn pooled_put_of_many_chunks_roundtrips() {
            check(130 * MIB + 7, false, PutStrategy::Pooled);
        }

        #[test]
        fn roundtrip_with_a_small_bounce_buffer_uses_many_steps_correctly() {
            for len in [1, 4097, MIB + 3, 5 * MIB + 17] {
                check(len, false, PutStrategy::PerCall { cap: 64 * A });
                check(len, true, PutStrategy::PerCall { cap: 64 * A });
            }
        }

        /// A caller-supplied destination of any alignment is filled through the shared pool
        /// (the building block of `get_into`), for objects above and below the pool threshold.
        #[test]
        fn read_into_an_unaligned_destination_through_the_pool() {
            let Some(d) = dir() else { return };
            for len in [4097, MIB + 3, 70 * MIB + 11] {
                let raw = pattern(len);
                let path = d.path().join("g.bin");
                std::fs::write(&path, &raw).unwrap();
                let rf = std::fs::OpenOptions::new()
                    .read(true)
                    .custom_flags(libc::O_DIRECT)
                    .open(&path)
                    .unwrap();
                for off in [0usize, 3, 16, A + 1] {
                    let mut dest = vec![0x77u8; len + off + 8];
                    // SAFETY: dest has room for len bytes at off.
                    unsafe {
                        read_direct_into(
                            &rf,
                            0,
                            len,
                            A,
                            dest.as_mut_ptr().add(off),
                            &NEVER_CANCELLED,
                            &mut |_, _| Ok(()),
                        )
                    }
                    .unwrap();
                    assert_eq!(&dest[off..off + len], raw.as_slice(), "len {len} off {off}");
                    assert!(dest[..off].iter().all(|&b| b == 0x77));
                    assert!(dest[off + len..].iter().all(|&b| b == 0x77));
                }
            }
        }

        /// A file that is shorter than its size claims (it shrank) is an error in every GET
        /// strategy, never short data.
        #[test]
        fn a_file_that_shrank_is_an_error_in_every_get_strategy() {
            let Some(d) = dir() else { return };
            let path = d.path().join("s.bin");
            std::fs::write(&path, pattern(8 * MIB)).unwrap();
            let rf = std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECT)
                .open(&path)
                .unwrap();
            for get in [GetStrategy::Direct, GetStrategy::Pooled] {
                let e = read_all_direct_with(&rf, 16 * MIB, A, get, &NEVER_CANCELLED)
                    .expect_err("claimed size is larger than the file");
                assert!(!e.to_string().is_empty(), "{get:?}");
            }
            let mut dest = vec![0u8; 16 * MIB];
            assert!(unsafe {
                read_direct_into(
                    &rf,
                    0,
                    16 * MIB,
                    A,
                    dest.as_mut_ptr(),
                    &NEVER_CANCELLED,
                    &mut |_, _| Ok(()),
                )
            }
            .is_err());
        }

        /// Round 2, item 3: a failed bounce allocation retries with half the size, and only
        /// gives up (an error, never a panic) when not even one alignment unit can be had.
        #[test]
        fn bounce_allocation_failure_falls_back_to_a_smaller_buffer_then_errors() {
            let Some(d) = dir() else { return };
            let raw = pattern(5 * MIB + 17);

            // Allocation of anything over 1 MiB "fails": the write must still succeed.
            let path = d.path().join("a.bin");
            let file = open_direct_write(&path);
            let limited = |len: usize, align: usize| {
                if len > MIB {
                    Err(AlignedAllocError { len, align })
                } else {
                    AlignedBuf::new(len, align)
                }
            };
            write_all_direct_with(
                &|| file.try_clone(),
                &raw,
                A,
                PER_CALL_64MIB,
                &limited,
                false,
                &NEVER_CANCELLED,
            )
            .expect("smaller bounce");
            drop(file);
            assert_eq!(std::fs::read(&path).unwrap(), raw);

            // Every allocation fails: an error, which `put` returns.
            let path = d.path().join("b.bin");
            let file = open_direct_write(&path);
            let never = |len: usize, align: usize| Err(AlignedAllocError { len, align });
            assert!(write_all_direct_with(
                &|| file.try_clone(),
                &raw,
                A,
                PER_CALL_64MIB,
                &never,
                false,
                &NEVER_CANCELLED
            )
            .is_err());
        }

        /// Round 2, item 5 (#249): the stream is made durable once, at finalize, not per flush.
        #[tokio::test]
        async fn streaming_writer_syncs_once_not_per_flush() {
            let Some(d) = dir() else { return };
            let path = d.path().join("w.bin");
            let cfg = FileSystemConfig::direct_io();
            let before = SYNC_CALLS.with(|c| c.get());
            let mut w = Box::new(DirectIOWriter::new(path.clone(), cfg).await.unwrap());
            let raw = pattern(200 * MIB + 17);
            for chunk in raw.chunks(MIB + 3) {
                w.write_chunk(chunk).await.unwrap();
            }
            w.finalize().await.unwrap();
            let syncs = SYNC_CALLS.with(|c| c.get()) - before;
            // EXACTLY one: the padded tail block is written with O_DIRECT through the same
            // descriptor and truncated before the single fsync (#296; it used to be a second
            // fsync of a separately opened buffered append). A bound like `<= 1` would also pass
            // with zero, i.e. with durability removed.
            assert_eq!(
                syncs, 1,
                "{syncs} fsyncs for an aligned-plus-tail stream (expected exactly 1)"
            );
            assert_eq!(std::fs::read(&path).unwrap(), raw);
        }

        /// A stream whose total length is page-aligned has no padded tail block: EXACTLY one fsync.
        #[tokio::test]
        async fn streaming_writer_aligned_only_stream_syncs_exactly_once() {
            let Some(d) = dir() else { return };
            let path = d.path().join("a.bin");
            let cfg = FileSystemConfig::direct_io();
            let before = SYNC_CALLS.with(|c| c.get());
            let mut w = Box::new(DirectIOWriter::new(path.clone(), cfg).await.unwrap());
            let mut buf = AlignedBuf::new(4 * MIB, A).unwrap();
            buf.as_mut_slice().fill(7);
            for _ in 0..3 {
                w.write_chunk(buf.as_slice()).await.unwrap();
            }
            w.finalize().await.unwrap();
            let syncs = SYNC_CALLS.with(|c| c.get()) - before;
            assert_eq!(
                syncs, 1,
                "{syncs} fsyncs for an aligned-only stream (expected exactly 1)"
            );
            assert_eq!(std::fs::metadata(&path).unwrap().len() as usize, 12 * MIB);
        }

        /// `sync_writes` is the explicit request for per-write durability and is honoured.
        #[tokio::test]
        async fn streaming_writer_honours_sync_writes() {
            let Some(d) = dir() else { return };
            let path = d.path().join("w.bin");
            let cfg = FileSystemConfig {
                sync_writes: true,
                ..FileSystemConfig::direct_io()
            };
            let before = SYNC_CALLS.with(|c| c.get());
            let mut w = Box::new(DirectIOWriter::new(path.clone(), cfg).await.unwrap());
            // Page-aligned chunks are written straight through, one write each.
            let mut buf = AlignedBuf::new(4 * MIB, A).unwrap();
            buf.as_mut_slice().fill(9);
            for _ in 0..3 {
                w.write_chunk(buf.as_slice()).await.unwrap();
            }
            w.finalize().await.unwrap();
            let syncs = SYNC_CALLS.with(|c| c.get()) - before;
            // Three page-aligned writes, each followed by an fsync, plus the one at finalize.
            assert_eq!(
                syncs, 4,
                "sync_writes must fsync after each write and at finalize ({syncs})"
            );
            assert_eq!(std::fs::metadata(&path).unwrap().len() as usize, 12 * MIB);
        }

        /// Round 3, item 8: after an unaligned chunk, a big chunk whose rest starts page-aligned
        /// is topped up to the boundary and written from the caller's memory (no staging copy).
        #[tokio::test]
        async fn streaming_writer_tops_up_then_writes_from_the_callers_memory() {
            let Some(d) = dir() else { return };
            let path = d.path().join("t.bin");
            let cfg = FileSystemConfig {
                direct_io: true,
                ..FileSystemConfig::default()
            };
            let mut w = Box::new(DirectIOWriter::new(path.clone(), cfg).await.unwrap());
            let head = pattern(100); // staged: 100 bytes
            w.write_chunk(&head).await.unwrap();
            // The big chunk starts 100 bytes into a page-aligned buffer, so after a 3996-byte
            // top-up the rest starts exactly on a page boundary.
            let big = pattern(3 * MIB + 500);
            let mut buf = AlignedBuf::new_zeroed(4 * MIB, A).unwrap();
            buf.as_mut_slice()[100..100 + big.len()].copy_from_slice(&big);
            let before = FROM_CALLER_WRITES.with(|c| c.get());
            w.write_chunk(&buf.as_slice()[100..100 + big.len()])
                .await
                .unwrap();
            assert!(
                FROM_CALLER_WRITES.with(|c| c.get()) > before,
                "the rest of the chunk was copied through staging"
            );
            w.finalize().await.unwrap();
            let mut expect = head;
            expect.extend_from_slice(&big);
            assert_eq!(std::fs::read(&path).unwrap(), expect);
        }

        /// A chunk whose rest does NOT start page-aligned keeps going through staging (the
        /// documented limit) and is still correct.
        #[tokio::test]
        async fn streaming_writer_unalignable_chunk_after_staged_data_is_still_correct() {
            let Some(d) = dir() else { return };
            let path = d.path().join("u.bin");
            let cfg = FileSystemConfig {
                direct_io: true,
                ..FileSystemConfig::default()
            };
            let mut w = Box::new(DirectIOWriter::new(path.clone(), cfg).await.unwrap());
            let head = pattern(100);
            w.write_chunk(&head).await.unwrap();
            let big = pattern(2 * MIB + 3);
            let before = FROM_CALLER_WRITES.with(|c| c.get());
            w.write_chunk(&big).await.unwrap(); // Vec memory: 16-byte aligned only
            assert_eq!(FROM_CALLER_WRITES.with(|c| c.get()), before);
            w.finalize().await.unwrap();
            let mut expect = head;
            expect.extend_from_slice(&big);
            assert_eq!(std::fs::read(&path).unwrap(), expect);
        }

        /// Round 3, item 7: documented partial-file behaviour. A writer dropped before
        /// `finalize()` leaves what was flushed (a multiple of the staging size); `cancel()`
        /// removes the file.
        #[tokio::test]
        async fn dropped_writer_leaves_a_partial_file_and_cancel_removes_it() {
            let Some(d) = dir() else { return };
            let cfg = FileSystemConfig {
                direct_io: true,
                ..FileSystemConfig::default()
            };
            let staging = round_down(DEFAULT_DIRECT_IO_WRITER_STAGING_SIZE, A);

            let kept = d.path().join("kept.bin");
            let mut w = Box::new(
                DirectIOWriter::new(kept.clone(), cfg.clone())
                    .await
                    .unwrap(),
            );
            let data = pattern(staging + 6 * MIB);
            w.write_chunk(&data).await.unwrap();
            drop(w); // no finalize
            let on_disk = std::fs::read(&kept).unwrap();
            assert_eq!(
                on_disk.len(),
                staging,
                "only the flushed staging buffers remain"
            );
            assert_eq!(on_disk, data[..staging]);

            let gone = d.path().join("gone.bin");
            let mut w = Box::new(DirectIOWriter::new(gone.clone(), cfg).await.unwrap());
            w.write_chunk(&data).await.unwrap();
            w.cancel().await.unwrap();
            assert!(!gone.exists(), "cancel() must remove the partial file");
        }

        /// Round 3, item 7: a configured alignment of 0 is clamped to 1, never a division by zero.
        #[tokio::test]
        async fn alignment_zero_in_the_config_does_not_panic() {
            let Some(d) = dir() else { return };
            let cfg = FileSystemConfig {
                direct_io: true,
                alignment: 0,
                ..FileSystemConfig::default()
            };
            let store = ConfigurableFileSystemObjectStore::new(cfg);
            let uri = format!("direct://{}/z.bin", d.path().display());
            let raw = pattern(3 * MIB + 5);
            store.put(&uri, Bytes::from(raw.clone())).await.unwrap();
            assert_eq!(store.get(&uri).await.unwrap().as_ref(), raw.as_slice());
            let part = store.get_range(&uri, 1000, Some(5000)).await.unwrap();
            assert_eq!(part.as_ref(), &raw[1000..6000]);
        }

        /// Round 3, item 7: offset + length arithmetic is checked: an absurd length is clamped
        /// to the end of the file, not a wrapped size (debug builds used to panic on the overflow).
        #[tokio::test]
        async fn absurd_range_is_clamped_not_an_overflow() {
            let Some(d) = dir() else { return };
            let store = ConfigurableFileSystemObjectStore::new(FileSystemConfig {
                direct_io: true,
                ..FileSystemConfig::default()
            });
            let path = d.path().join("r.bin");
            std::fs::write(&path, pattern(MIB)).unwrap();
            let got = store
                .try_read_range_direct(&path, 4097, Some(u64::MAX))
                .await
                .expect("clamped, as on file://");
            assert_eq!(got.as_ref(), &pattern(MIB)[4097..]);
        }
    }
}

/// G-F3 (stage G review), same defect class as the owned write in `file_store.rs`: a
/// `write_chunk` future that can be dropped between its write and its fsync lets the fsync
/// detach.
#[cfg(test)]
mod write_chunk_cancel_tests {
    use super::*;
    use futures::FutureExt;

    /// With `sync_writes` the write and its fsync complete inside ONE poll: there is no await
    /// point between them at which a dropped future could abandon the fsync (and its error).
    #[tokio::test]
    async fn buffered_write_chunk_with_sync_writes_has_no_await_point_after_the_write() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("w.bin");
        let cfg = FileSystemConfig {
            sync_writes: true,
            direct_io: false,
            ..FileSystemConfig::default()
        };
        let mut writer = DirectIOWriter::new(path.clone(), cfg)
            .await
            .expect("writer");
        let data = vec![0x5A_u8; 8192];
        let outcome = writer.write_chunk(&data).now_or_never();
        assert!(
            matches!(outcome, Some(Ok(()))),
            "write_chunk did not finish in one poll: {outcome:?}"
        );
        assert_eq!(std::fs::read(&path).expect("read file"), data);
        Box::new(writer).finalize().await.expect("finalize");
    }
}

/// Direct I/O needs page-aligned addresses, lengths and offsets (and 4 KiB-sector devices refuse
/// less): whatever is configured, `direct://` never aligns to less than the system page size.
#[cfg(test)]
mod direct_alignment_tests {
    use super::*;

    #[test]
    fn the_direct_alignment_is_never_below_a_page() {
        let page = page_size();
        for configured in [
            0,
            1,
            512,
            1000,
            page - 1,
            page,
            page + 1,
            3 * page,
            16 * page,
        ] {
            let store = ConfigurableFileSystemObjectStore::new(FileSystemConfig {
                direct_io: true,
                alignment: configured,
                ..FileSystemConfig::default()
            });
            let got = store.alignment();
            assert!(got >= page, "{configured}: {got}");
            assert!(got >= configured, "{configured}: {got}");
            assert!(got.is_power_of_two(), "{configured}: {got}");
        }
    }
}

#[cfg(all(test, unix))]
#[path = "file_store_direct_318_tests.rs"]
mod no_buffered_fallback_tests;
