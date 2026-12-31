// src/memory.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>

use crate::constants::ENV_DIRECT_IO_UNALIGNED;
use bytes::{Bytes, BytesMut};
use std::alloc::{alloc, alloc_zeroed, dealloc, Layout};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;
use tokio::sync::{mpsc, Semaphore};

/// What the reserve that [`AlignedBuf`] recycles its memory through holds. More may be added.
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct BufferReserveStats {
    /// Bytes kept, waiting to be used again.
    pub idle_bytes: usize,
    /// The most that are kept; 0: the reserve is off (`S3DLIO_BUFFER_RESERVE_MB`).
    pub limit_bytes: usize,
    /// Buffers served from the reserve since the process started.
    pub reused: u64,
}

/// Set how many bytes of dropped buffers may be kept for reuse, from now on, in place of
/// `S3DLIO_BUFFER_RESERVE_MB`; 0 turns recycling off.
pub fn set_buffer_reserve_limit(bytes: usize) {
    buffer_reserve::set_limit_bytes(bytes);
}

/// The state of the buffer reserve.
pub fn buffer_reserve_stats() -> BufferReserveStats {
    BufferReserveStats {
        idle_bytes: RESERVE.idle_bytes(),
        limit_bytes: limit_bytes(),
        reused: RESERVE.reused(),
    }
}

// Import global runtime handle so BufferPool pre-allocation uses the same
// dedicated s3dlio runtime as all other async operations (S3, file://, direct://).
use crate::buffer_reserve::{self, limit_bytes, Class, RESERVE};
use crate::constants::{DEFAULT_PAGE_SIZE, HUGE_PAGE_BYTES, HUGE_PAGE_MIN_BYTES};
use crate::s3_client::global_rt_handle;

/// `bytes` of memory aligned to `align`, from an ordinary `malloc` with room to align inside it.
///
/// Not `memalign`: glibc raises its `mmap` threshold to the size of a freed mapped block, so that
/// the next of that size comes from its arenas, already faulted in. An aligned request asks for
/// more (size plus alignment) than the block it leaves behind to free, so the threshold never
/// reaches it: every large buffer was mapped, faulted page by page and unmapped again. A `Vec`
/// (a plain `malloc`) is reused, and this is one.
///
/// Returns `None` when there is no memory. `bytes` must not be 0. Free with [`aligned_free`].
pub(crate) fn aligned_alloc(bytes: usize, align: usize, zeroed: bool) -> Option<NonNull<u8>> {
    let (layout, padded) = raw_layout(bytes, align)?;
    // SAFETY: `layout` has a non-zero size.
    let base = NonNull::new(unsafe {
        if zeroed {
            alloc_zeroed(layout)
        } else {
            alloc(layout)
        }
    })?;
    if !padded {
        return Some(base);
    }
    // SAFETY: `layout` has `align` bytes more than `bytes`, and `base` is at least pointer
    // aligned, so the next multiple of `align` past a pointer's room is inside them.
    unsafe {
        let past = base.as_ptr().add(size_of::<*mut u8>());
        let ptr = past.add(past.align_offset(align));
        ptr.cast::<*mut u8>().sub(1).write(base.as_ptr());
        NonNull::new(ptr)
    }
}

/// # Safety
/// `ptr` came from [`aligned_alloc`] with these `bytes` and `align`, and is not used again.
pub(crate) unsafe fn aligned_free(ptr: NonNull<u8>, bytes: usize, align: usize) {
    let Some((layout, padded)) = raw_layout(bytes, align) else {
        return; // no such allocation was ever made
    };
    // SAFETY: a padded block keeps its start just before `ptr`; `layout` is the one it was
    // allocated with.
    unsafe {
        let base = if padded {
            ptr.as_ptr().cast::<*mut u8>().sub(1).read()
        } else {
            ptr.as_ptr()
        };
        dealloc(base, layout);
    }
}

/// What is asked of the allocator for `bytes` aligned to `align`, and whether it is padded.
/// Alignments `malloc` gives by itself need nothing.
fn raw_layout(bytes: usize, align: usize) -> Option<(Layout, bool)> {
    if align <= 2 * size_of::<usize>() {
        return Layout::from_size_align(bytes, align)
            .ok()
            .map(|l| (l, false));
    }
    let size = bytes.checked_add(align)?;
    Layout::from_size_align(size, align_of::<usize>())
        .ok()
        .map(|l| (l, true))
}

/// Aligned memory buffer suitable for O_DIRECT I/O and zero-copy operations
///
/// This buffer is allocated with specific alignment requirements (typically 4096 bytes)
/// to satisfy O_DIRECT constraints when file I/O is needed, while also being optimal
/// for memory-only operations.
///
/// Deliberately NOT `Clone`: a derived clone would copy the pointer and free it twice.
///
/// # Where the memory comes from
/// Buffers above 32 MiB (less three pages) and up to 64 MiB, which the system allocator does not
/// reuse, are served from a process-wide reserve of dropped buffers where it has one, and go back
/// to it when dropped (see `S3DLIO_BUFFER_RESERVE_MB`). All others come from `malloc`, with room
/// to align inside. Such a buffer
/// may hold more memory than `len` (at most a quarter more). A slice kept of a large buffer
/// keeps all of it alive, as it always did.
///
/// # Initialisation
/// [`AlignedBuf::new`] does not touch the memory (so a 1 GiB buffer costs nothing until it is
/// used, and every page is first touched by the thread that fills it). Raw access
/// ([`as_ptr`](Self::as_ptr), [`as_mut_ptr`](Self::as_mut_ptr)) therefore sees uninitialised
/// bytes until you write them. The *slice* accessors ([`as_slice`](Self::as_slice),
/// [`as_mut_slice`](Self::as_mut_slice)) never expose uninitialised memory: the first call
/// zero-fills the buffer, once, unless the owner declared it fully written with the unsafe
/// [`assume_init`](Self::assume_init). [`AlignedBuf::new_zeroed`] zero-fills eagerly.
#[derive(Debug)]
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    len: usize,
    /// What was allocated.
    layout: Layout,
    /// The alignment that was asked for; the allocation's may be larger.
    align: usize,
    /// Set when the allocation is one of the reserve's, to go back there.
    class: Option<Class>,
    /// Set once every byte is initialised (zero-filled or declared written). A recycled
    /// allocation starts unset: it holds the last owner's bytes.
    init: OnceLock<()>,
}

unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    /// Create a new aligned buffer with the specified size and alignment.
    ///
    /// The memory is NOT initialised. Returns an error (never panics) when `align` is not
    /// a non-zero power of two, the size overflows, or the allocation fails, so callers
    /// can fall back to a smaller buffer or to buffered I/O.
    ///
    /// # Arguments
    /// * `len` - Buffer size in bytes (0 is allowed: an empty buffer that owns no memory)
    /// * `align` - Alignment requirement (typically 4096 for O_DIRECT)
    pub fn new(len: usize, align: usize) -> Result<Self, AlignedAllocError> {
        let err = AlignedAllocError { len, align };
        // Refuses a bad alignment or size, whatever serves the request.
        Layout::from_size_align(len, align).map_err(|_| err)?;
        buffer_reserve::tick();
        match Class::of(len).filter(|c| align <= c.align() && c.bytes <= limit_bytes()) {
            Some(class) => {
                let ptr = RESERVE
                    .take(class, Instant::now())
                    .or_else(|| buffer_reserve::allocate(class, len));
                let Some(ptr) = ptr else {
                    return Self::new_fresh(len, align);
                };
                Ok(Self {
                    ptr,
                    len,
                    // SAFETY: a class's size and alignment are a valid layout.
                    layout: unsafe {
                        Layout::from_size_align_unchecked(class.bytes, class.align())
                    },
                    align,
                    class: Some(class),
                    init: OnceLock::new(),
                })
            }
            None => Self::new_fresh(len, align),
        }
    }

    /// [`new`](Self::new) past the reserve: memory that no one has used, not rounded up, and
    /// freed on drop. For buffers that live as long as a pool, and those to be bound to a NUMA
    /// node by their first touch.
    pub(crate) fn new_fresh(len: usize, align: usize) -> Result<Self, AlignedAllocError> {
        let err = AlignedAllocError { len, align };
        let layout = Layout::from_size_align(len, align).map_err(|_| err)?;
        if len == 0 {
            // `alloc` with a zero-size layout is undefined behaviour: own nothing.
            let ptr = NonNull::new(align as *mut u8).ok_or(err)?;
            return Ok(Self {
                ptr,
                len,
                layout,
                align,
                class: None,
                init: OnceLock::from(()),
            });
        }
        let ptr = aligned_alloc(len, align, false).ok_or(err)?;
        Ok(Self {
            ptr,
            len,
            layout,
            align,
            class: None,
            init: OnceLock::new(),
        })
    }

    /// A buffer of length 0: owns no memory; its (dangling) address is `align` itself.
    fn empty(align: usize) -> Self {
        // `align` is a page size: a non-zero power of two.
        let ptr = NonNull::new(align as *mut u8).unwrap_or(NonNull::dangling());
        Self {
            ptr,
            len: 0,
            layout: Layout::from_size_align(0, align).unwrap_or(Layout::new::<()>()),
            align,
            class: None,
            init: OnceLock::from(()),
        }
    }

    /// Like [`new`](Self::new) but the memory is zero-filled (touching every page).
    pub fn new_zeroed(len: usize, align: usize) -> Result<Self, AlignedAllocError> {
        let err = AlignedAllocError { len, align };
        let layout = Layout::from_size_align(len, align).map_err(|_| err)?;
        if len == 0 {
            return Self::new(0, align);
        }
        let ptr = aligned_alloc(len, align, true).ok_or(err)?;
        Ok(Self {
            ptr,
            len,
            layout,
            align,
            class: None,
            init: OnceLock::from(()),
        })
    }

    /// Declare every byte of the buffer initialised (the owner wrote all of it through the raw
    /// pointer), so the slice accessors need not zero-fill it first.
    ///
    /// # Safety
    /// All `len()` bytes must have been written.
    pub unsafe fn assume_init(&self) {
        let _ = self.init.set(());
    }

    fn ensure_init(&self) {
        self.init.get_or_init(|| {
            // SAFETY: `ptr` is a live allocation of `len` bytes owned by `self`.
            unsafe { std::ptr::write_bytes(self.ptr.as_ptr(), 0, self.len) };
        });
    }

    /// Get a mutable slice view of the buffer (zero-fills it first if it was never written).
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.ensure_init();
        // SAFETY: initialised above, `len` bytes owned by `self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    /// Get an immutable slice view of the buffer (zero-fills it first if it was never written).
    pub fn as_slice(&self) -> &[u8] {
        self.ensure_init();
        // SAFETY: initialised above, `len` bytes owned by `self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Get the buffer length in bytes
    pub fn len(&self) -> usize {
        self.len
    }

    /// Check if the buffer is empty
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Get the buffer alignment
    pub fn align(&self) -> usize {
        self.align
    }

    /// Get raw pointer (for advanced use cases)
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    /// Get mutable raw pointer (for advanced use cases)
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if let Some(class) = self.class {
            if RESERVE.give(class, self.ptr, limit_bytes(), Instant::now()) {
                buffer_reserve::tick();
                return;
            }
        }
        buffer_reserve::tick();
        if self.layout.size() != 0 {
            // SAFETY: allocated with this size and alignment, and dropped once.
            unsafe { aligned_free(self.ptr, self.layout.size(), self.layout.align()) };
        }
    }
}

/// An aligned allocation could not be made (bad alignment, size overflow or out of memory).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlignedAllocError {
    /// Requested size in bytes.
    pub len: usize,
    /// Requested alignment in bytes.
    pub align: usize,
}

impl std::fmt::Display for AlignedAllocError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "cannot allocate {} bytes aligned to {}",
            self.len, self.align
        )
    }
}

impl std::error::Error for AlignedAllocError {}

/// A [`BufferPool`] could not be created or could not hand out a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferPoolError {
    /// `capacity` was 0: such a pool could never hand out a buffer.
    ZeroCapacity,
    /// The pool was shut down while waiting for a buffer.
    Closed,
    /// A new buffer could not be allocated.
    Alloc(AlignedAllocError),
}

impl std::fmt::Display for BufferPoolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ZeroCapacity => write!(f, "buffer pool capacity must be at least 1"),
            Self::Closed => write!(f, "buffer pool is closed"),
            Self::Alloc(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for BufferPoolError {}

impl From<AlignedAllocError> for BufferPoolError {
    fn from(e: AlignedAllocError) -> Self {
        Self::Alloc(e)
    }
}

/// High-performance buffer pool for aligned buffers
///
/// Maintains a pool of pre-allocated aligned buffers to eliminate allocation
/// overhead during high-throughput S3 operations. Buffers are reused across
/// multiple operations to minimize GC pressure and maintain consistent performance.
#[derive(Debug)]
pub struct BufferPool {
    tx: mpsc::Sender<AlignedBuf>,
    rx: tokio::sync::Mutex<mpsc::Receiver<AlignedBuf>>,
    permits: Arc<Semaphore>,
    /// Admission for PRIVATE allocations (a request larger than `buf_len`, which cannot use a
    /// pooled buffer): `capacity` permits of their own, so such requests are bounded in number
    /// but neither hold a pooled buffer or a pooled permit nor starve the requests that fit.
    private_permits: Arc<Semaphore>,
    buf_len: usize,
    align: usize,
}

impl BufferPool {
    /// Create a new buffer pool with the specified capacity and buffer parameters
    ///
    /// # Arguments
    /// * `capacity` - Number of buffers to maintain in the pool
    /// * `buf_len` - Size of each buffer in bytes
    /// * `align` - Alignment requirement (use 4096 for O_DIRECT compatibility)
    ///
    /// # Errors
    /// [`BufferPoolError::ZeroCapacity`] when `capacity` is 0.
    pub fn new(
        capacity: usize,
        buf_len: usize,
        align: usize,
    ) -> Result<Arc<Self>, BufferPoolError> {
        if capacity == 0 {
            return Err(BufferPoolError::ZeroCapacity);
        }
        let (tx, rx) = mpsc::channel(capacity);
        let permits = Arc::new(Semaphore::new(capacity));
        let private_permits = Arc::new(Semaphore::new(capacity));

        let pool = Arc::new(Self {
            tx,
            rx: tokio::sync::Mutex::new(rx),
            permits,
            private_permits,
            buf_len,
            align,
        });

        // Pre-allocate all buffers onto the global s3dlio Tokio runtime.
        //
        // Using global_rt_handle().spawn() (instead of tokio::spawn()) makes
        // file:// and direct:// behave exactly like S3: all async work goes
        // through the same dedicated background runtime regardless of URI scheme.
        // This is safe to call from any thread context — the global runtime is
        // always available once first accessed (lazy init via OnceLock).
        let pool_clone = pool.clone();
        global_rt_handle().spawn(async move {
            for _ in 0..capacity {
                let Ok(buf) = AlignedBuf::new_fresh(buf_len, align) else {
                    break; // out of memory: `take()` reports it to the caller that needs a buffer
                };
                if pool_clone.tx.send(buf).await.is_err() {
                    break; // Pool was dropped
                }
            }
        });

        Ok(pool)
    }

    /// Take a buffer from the pool (waits if `capacity` buffers are already checked out).
    ///
    /// The returned [`PooledBuf`] is an RAII lease: it carries the semaphore permit and gives
    /// the buffer back (and frees the permit) when it is DROPPED, however that happens (success,
    /// error, panic, a cancelled future). At most `capacity` buffers are CHECKED OUT at any
    /// time. (Earlier the permit was released when `take` returned, so any number of buffers
    /// could be checked out at once.) Idle buffers wait in the pool in addition: the asynchronous
    /// prefill started by `new` can add up to `capacity` of them while callers have already
    /// allocated some on demand, so the buffers alive can briefly reach `2 x capacity` (prefilled
    /// buffers are untouched until used: they cost address space, not resident memory).
    ///
    /// Errors (instead of aborting) when the pool is closed, or empty with a new buffer that
    /// cannot be allocated.
    pub async fn take(&self) -> Result<PooledBuf, BufferPoolError> {
        let permit = self
            .permits
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| BufferPoolError::Closed)?;

        // Try to get an idle buffer from the pool
        let idle = self.rx.lock().await.try_recv().ok();
        let buf = match idle {
            Some(buf) => buf,
            // Pool is temporarily empty, allocate a new one
            None => AlignedBuf::new_fresh(self.buf_len, self.align)?,
        };
        Ok(PooledBuf {
            buf: std::mem::ManuallyDrop::new(buf),
            tx: self.tx.clone(),
            buf_len: self.buf_len,
            align: self.align,
            _permit: permit,
        })
    }

    /// Size in bytes of every pooled buffer. A request needing more than this cannot use the pool
    /// and must be served by a private allocation admitted with
    /// [`acquire_private`](Self::acquire_private); decide by this size BEFORE calling
    /// [`take`](Self::take), so no pooled buffer is held for nothing.
    pub fn buffer_len(&self) -> usize {
        self.buf_len
    }

    /// Admission for ONE private allocation (a request larger than [`buffer_len`](Self::buffer_len)).
    /// At most `capacity` private allocations are admitted at a time; the permit is released when
    /// dropped, so hold it for as long as the allocation lives. It is independent of the pooled
    /// permits taken by [`take`](Self::take): oversized requests cannot starve pooled ones.
    pub async fn acquire_private(
        &self,
    ) -> Result<tokio::sync::OwnedSemaphorePermit, BufferPoolError> {
        self.private_permits
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| BufferPoolError::Closed)
    }

    /// Private-allocation permits available right now (diagnostics and tests).
    pub fn private_available(&self) -> usize {
        self.private_permits.available_permits()
    }

    /// Return a buffer to the pool now (equivalent to dropping it).
    pub fn give(&self, buf: PooledBuf) {
        drop(buf);
    }

    /// Get pool statistics
    pub fn capacity(&self) -> usize {
        self.permits.available_permits()
    }
}

/// A buffer checked out of a [`BufferPool`]: dereferences to the [`AlignedBuf`], and on drop
/// returns it to the pool and releases its permit. See [`BufferPool::take`].
#[derive(Debug)]
pub struct PooledBuf {
    /// Taken exactly once, in `drop` (so it is always present while the value can be used).
    buf: std::mem::ManuallyDrop<AlignedBuf>,
    tx: mpsc::Sender<AlignedBuf>,
    buf_len: usize,
    align: usize,
    _permit: tokio::sync::OwnedSemaphorePermit,
}

impl std::ops::Deref for PooledBuf {
    type Target = AlignedBuf;
    fn deref(&self) -> &AlignedBuf {
        &self.buf
    }
}

impl std::ops::DerefMut for PooledBuf {
    fn deref_mut(&mut self) -> &mut AlignedBuf {
        &mut self.buf
    }
}

impl Drop for PooledBuf {
    fn drop(&mut self) {
        // SAFETY: `buf` is taken only here, and `drop` runs once.
        let buf = unsafe { std::mem::ManuallyDrop::take(&mut self.buf) };
        // Only buffers with the pool's size and alignment are reused. `try_send` never blocks:
        // if the idle queue is full the buffer is simply freed. The permit is released after this
        // body, i.e. after the buffer is back in the pool.
        if buf.len() == self.buf_len && buf.align() == self.align {
            let _ = self.tx.try_send(buf);
        }
    }
}

/// Configuration for buffer pool creation
#[derive(Debug, Clone)]
pub struct BufferPoolConfig {
    /// Number of buffers to maintain in the pool
    pub capacity: usize,
    /// Size of each buffer in bytes (should match part size for S3 operations)
    pub buffer_size: usize,
    /// Alignment requirement (4096 for O_DIRECT compatibility)
    pub alignment: usize,
}

impl Default for BufferPoolConfig {
    fn default() -> Self {
        Self {
            capacity: 64,                  // 64 buffers
            buffer_size: 16 * 1024 * 1024, // 16 MiB per buffer
            alignment: 4096,               // 4 KiB alignment for O_DIRECT
        }
    }
}

impl BufferPoolConfig {
    /// Create a buffer pool from this configuration
    pub fn build(self) -> Result<Arc<BufferPool>, BufferPoolError> {
        BufferPool::new(self.capacity, self.buffer_size, self.alignment)
    }

    /// Set the pool capacity (number of buffers)
    pub fn with_capacity(mut self, capacity: usize) -> Self {
        self.capacity = capacity;
        self
    }

    /// Set the buffer size in bytes
    pub fn with_buffer_size(mut self, size: usize) -> Self {
        self.buffer_size = size;
        self
    }

    /// Set the alignment requirement
    pub fn with_alignment(mut self, alignment: usize) -> Self {
        self.alignment = alignment;
        self
    }
}

// ---------------------------------------------------------------------------
// Page-aligned buffers for object data (#312)
//
// Every buffer s3dlio allocates to hold object data starts on a page. They all come from here:
//   PageVec        append-only, becomes `Bytes` without a copy
//   PageZeroed     fixed size, zero-filled by the allocator (large ones lazily)
//   zeroed_master  a `BytesMut` to be cut into segments and joined again
//   page_bytes_mut an empty `BytesMut` to be appended to
// Memory that others allocate (Python, NumPy, the HTTP library) is not moved: a copy made only
// to align it would cost more than it gives.
// ---------------------------------------------------------------------------

/// The system page size (never less than [`DEFAULT_PAGE_SIZE`]).
pub fn page_size() -> usize {
    static PAGE: OnceLock<usize> = OnceLock::new();
    *PAGE.get_or_init(|| {
        #[cfg(unix)]
        {
            // SAFETY: sysconf has no preconditions.
            let n = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            usize::try_from(n)
                .ok()
                .filter(|n| n.is_power_of_two() && *n > DEFAULT_PAGE_SIZE)
                .unwrap_or(DEFAULT_PAGE_SIZE)
        }
        #[cfg(not(unix))]
        {
            DEFAULT_PAGE_SIZE
        }
    })
}

/// Whether `data` starts on a page boundary (the system page size). An empty slice does.
///
/// Only the start is looked at: a `direct://` transfer of an aligned buffer of any length is
/// not copied, apart from a last partial block.
pub fn is_page_aligned(data: &[u8]) -> bool {
    data.is_empty() || address_is_page_aligned(data.as_ptr())
}

/// Whether the address `ptr` is on a page boundary.
pub(crate) fn address_is_page_aligned(ptr: *const u8) -> bool {
    (ptr as usize).is_multiple_of(page_size())
}

/// A warning the caller must see: to `tracing` if logging was set up (which then decides, by the
/// level chosen, whether to show it), else one line on stderr (a program, a Python one above all,
/// that set up no logging would hear nothing). Written with a raw `write(2)`, as the fork warning
/// is: no lock that a fork could have left held.
fn warn_visibly(message: &str) {
    if tracing::dispatcher::has_been_set() {
        tracing::warn!("{message}");
        return;
    }
    let line = format!("s3dlio: warning: {message}\n");
    #[cfg(unix)]
    {
        // SAFETY: a plain write of a live buffer to fd 2; a failure is ignored.
        let _ = unsafe { libc::write(2, line.as_ptr().cast(), line.len()) };
    }
    #[cfg(not(unix))]
    eprint!("{line}");
}

/// What to do with memory of the CALLER's that does not start on a page, where a `direct://`
/// transfer of it needs a copy: `S3DLIO_DIRECT_IO_UNALIGNED` =
/// `warn` (default), `allow` or `error`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum UnalignedPolicy {
    /// Use it, and say so once per process.
    #[default]
    Warn,
    /// Use it silently.
    Allow,
    /// Refuse with [`UnalignedBuffer`], before anything is read or written.
    Error,
}

impl UnalignedPolicy {
    /// The value of the variable; `None` when it is none of the three words.
    fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "warn" => Some(Self::Warn),
            "allow" => Some(Self::Allow),
            "error" => Some(Self::Error),
            _ => None,
        }
    }

    /// The policy of the environment (and of an opted-in `.env` file).
    pub fn from_env() -> Self {
        crate::dotenv::apply();
        let Ok(raw) = std::env::var(ENV_DIRECT_IO_UNALIGNED) else {
            return Self::default();
        };
        Self::parse(&raw).unwrap_or_else(|| {
            static REPORTED: AtomicBool = AtomicBool::new(false);
            if !REPORTED.swap(true, Ordering::Relaxed) {
                warn_visibly(&format!(
                    "{ENV_DIRECT_IO_UNALIGNED}={raw:?} is not warn, allow or error: using warn"
                ));
            }
            Self::default()
        })
    }
}

/// The refusal of [`UnalignedPolicy::Error`]. In an `anyhow` chain:
/// `err.downcast_ref::<UnalignedBuffer>()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct UnalignedBuffer {
    /// The call that was given the buffer.
    pub what: &'static str,
    /// How far past a page boundary it starts.
    pub offset: usize,
    /// Its length.
    pub len: usize,
    /// The page size.
    pub page_size: usize,
}

impl std::fmt::Display for UnalignedBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}: the caller's buffer starts {} bytes past a page boundary ({} bytes, page size \
             {}), and {ENV_DIRECT_IO_UNALIGNED}=error refuses it",
            self.what, self.offset, self.len, self.page_size
        )
    }
}

impl std::error::Error for UnalignedBuffer {}

/// Look at a buffer of the CALLER's before `what` uses it. It is used in place either way; an
/// unaligned one needs a copy in a `direct://` transfer, and `policy` says what to do about it.
/// Returns whether it is aligned (an empty one is; only the start is looked at).
///
/// The one place that decides what happens to unaligned caller memory.
pub fn check_caller_buffer(
    ptr: *const u8,
    len: usize,
    what: &'static str,
    policy: UnalignedPolicy,
) -> Result<bool, UnalignedBuffer> {
    static REPORTED: AtomicBool = AtomicBool::new(false);
    if len == 0 || address_is_page_aligned(ptr) {
        return Ok(true);
    }
    match policy {
        UnalignedPolicy::Allow => {}
        UnalignedPolicy::Warn => {
            if !REPORTED.swap(true, Ordering::Relaxed) {
                warn_visibly(&format!(
                    "{what}: the caller's buffer does not start on a page ({len} bytes): a \
                     direct:// transfer of it needs a copy. s3dlio.aligned_buffer(size) gives a \
                     buffer that does not. {ENV_DIRECT_IO_UNALIGNED}=allow silences this, \
                     =error refuses such buffers. Reported once per process."
                ));
            }
        }
        UnalignedPolicy::Error => {
            return Err(UnalignedBuffer {
                what,
                offset: ptr as usize % page_size(),
                len,
                page_size: page_size(),
            })
        }
    }
    Ok(false)
}

mod sealed {
    pub trait Sealed {
        /// Where the memory starts and how long it is, without reading or writing it: a slice
        /// of an `AlignedBuf` zero-fills one that is not yet declared initialised, losing what
        /// was written through the raw pointer.
        fn extent(&self) -> (*const u8, usize);
    }
}

/// The buffer types that [`PageAligned`] can hold: ones that give the same memory on every
/// call. Sealed, because a type of anyone's could answer the check with one buffer and hand out
/// another later.
pub trait PageSource: sealed::Sealed {
    /// The buffer's bytes.
    fn source_bytes(&self) -> &[u8];
}

macro_rules! page_sources {
    ($($t:ty),+) => {$(
        impl sealed::Sealed for $t {
            fn extent(&self) -> (*const u8, usize) {
                (self.as_ptr(), self.len())
            }
        }
        impl PageSource for $t {
            fn source_bytes(&self) -> &[u8] {
                self.as_ref()
            }
        }
        impl TryFrom<$t> for PageAligned<$t> {
            type Error = NotPageAligned<$t>;
            fn try_from(buffer: $t) -> Result<Self, Self::Error> {
                PageAligned::check(buffer)
            }
        }
    )+};
}

page_sources!(Bytes, Vec<u8>);

impl sealed::Sealed for &[u8] {
    fn extent(&self) -> (*const u8, usize) {
        (self.as_ptr(), self.len())
    }
}
impl PageSource for &[u8] {
    fn source_bytes(&self) -> &[u8] {
        self
    }
}
impl<'a> TryFrom<&'a [u8]> for PageAligned<&'a [u8]> {
    type Error = NotPageAligned<&'a [u8]>;
    fn try_from(buffer: &'a [u8]) -> Result<Self, Self::Error> {
        PageAligned::check(buffer)
    }
}
impl sealed::Sealed for &mut [u8] {
    fn extent(&self) -> (*const u8, usize) {
        (self.as_ptr(), self.len())
    }
}
impl PageSource for &mut [u8] {
    fn source_bytes(&self) -> &[u8] {
        self
    }
}
impl<'a> TryFrom<&'a mut [u8]> for PageAligned<&'a mut [u8]> {
    type Error = NotPageAligned<&'a mut [u8]>;
    fn try_from(buffer: &'a mut [u8]) -> Result<Self, Self::Error> {
        PageAligned::check(buffer)
    }
}

// An `AlignedBuf` (and so a `PooledBuf`) may have been made with an alignment below the page
// size, so these are checked too; with `align >= page_size()` the check cannot fail.
impl sealed::Sealed for AlignedBuf {
    fn extent(&self) -> (*const u8, usize) {
        (self.as_ptr(), self.len())
    }
}
impl PageSource for AlignedBuf {
    fn source_bytes(&self) -> &[u8] {
        self.as_slice()
    }
}
impl TryFrom<AlignedBuf> for PageAligned<AlignedBuf> {
    type Error = NotPageAligned<AlignedBuf>;
    fn try_from(buffer: AlignedBuf) -> Result<Self, Self::Error> {
        PageAligned::check(buffer)
    }
}
impl sealed::Sealed for PooledBuf {
    fn extent(&self) -> (*const u8, usize) {
        (self.as_ptr(), self.len())
    }
}
impl PageSource for PooledBuf {
    fn source_bytes(&self) -> &[u8] {
        self.as_slice()
    }
}
impl TryFrom<PooledBuf> for PageAligned<PooledBuf> {
    type Error = NotPageAligned<PooledBuf>;
    fn try_from(buffer: PooledBuf) -> Result<Self, Self::Error> {
        PageAligned::check(buffer)
    }
}

/// A buffer that is known to start on a page: the only way to make one is the check.
///
/// ```no_run
/// use s3dlio::memory::{page_size, AlignedBuf, PageAligned};
/// use s3dlio::object_store::{store_for_uri, ObjectStore};
///
/// # async fn run() -> anyhow::Result<()> {
/// let mut buffer = AlignedBuf::new(8 << 20, page_size())?;
/// buffer.as_mut_slice().fill(7);
/// let aligned = PageAligned::try_from(buffer).map_err(|e| anyhow::anyhow!("{e}"))?;
/// let uri = "direct:///mnt/data/object";
/// store_for_uri(uri)?.put(uri, aligned.into()).await?; // no copy
/// # Ok(())
/// # }
/// ```
///
/// It cannot be built around the check:
///
/// ```compile_fail
/// let unchecked = s3dlio::memory::PageAligned(bytes::Bytes::new());
/// ```
///
/// and the buffer inside cannot be moved, for example by growing a `Vec`:
///
/// ```compile_fail
/// let mut aligned = s3dlio::memory::PageAligned::try_from(Vec::<u8>::new()).unwrap();
/// aligned.push(1);
/// ```
///
/// Slicing gives a plain `&[u8]`; check the slice again if the type is wanted.
#[derive(Debug)]
pub struct PageAligned<T: PageSource>(T);

impl<T: PageSource> PageAligned<T> {
    fn check(buffer: T) -> Result<Self, NotPageAligned<T>> {
        let (ptr, len) = buffer.extent();
        if len == 0 || address_is_page_aligned(ptr) {
            Ok(Self(buffer))
        } else {
            let offset = ptr as usize % page_size();
            Err(NotPageAligned {
                offset,
                page_size: page_size(),
                buffer,
            })
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        self.0.source_bytes()
    }

    /// The buffer back.
    pub fn into_inner(self) -> T {
        self.0
    }
}

impl<T: PageSource> std::ops::Deref for PageAligned<T> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl Clone for PageAligned<Bytes> {
    fn clone(&self) -> Self {
        Self(self.0.clone()) // the same memory
    }
}

impl PageAligned<Vec<u8>> {
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

impl PageAligned<&mut [u8]> {
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.0
    }
}

impl PageAligned<AlignedBuf> {
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.0.as_mut_slice()
    }
}

impl PageAligned<PooledBuf> {
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.0.as_mut_slice()
    }
}

/// Into `Bytes` over the same memory: no copy.
impl From<PageAligned<Bytes>> for Bytes {
    fn from(aligned: PageAligned<Bytes>) -> Bytes {
        aligned.0
    }
}

impl From<PageAligned<Vec<u8>>> for Bytes {
    fn from(aligned: PageAligned<Vec<u8>>) -> Bytes {
        Bytes::from(aligned.0)
    }
}

impl From<PageAligned<AlignedBuf>> for Bytes {
    fn from(aligned: PageAligned<AlignedBuf>) -> Bytes {
        Bytes::from_owner(Owned(aligned.0))
    }
}

/// The pool gets the buffer back when the last clone of the `Bytes` is dropped.
impl From<PageAligned<PooledBuf>> for Bytes {
    fn from(aligned: PageAligned<PooledBuf>) -> Bytes {
        Bytes::from_owner(Owned(aligned.0))
    }
}

struct Owned<T: PageSource>(T);

impl<T: PageSource> AsRef<[u8]> for Owned<T> {
    fn as_ref(&self) -> &[u8] {
        self.0.source_bytes()
    }
}

/// The buffer does not start on a page. It is handed back.
pub struct NotPageAligned<T> {
    /// How far past a page boundary the buffer starts.
    pub offset: usize,
    pub page_size: usize,
    pub buffer: T,
}

impl<T> std::fmt::Debug for NotPageAligned<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NotPageAligned")
            .field("offset", &self.offset)
            .field("page_size", &self.page_size)
            .finish_non_exhaustive()
    }
}

impl<T> std::fmt::Display for NotPageAligned<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "buffer starts {} bytes past a {}-byte page boundary",
            self.offset, self.page_size
        )
    }
}

impl<T> std::error::Error for NotPageAligned<T> {}

/// An append-only buffer whose first byte is on a page, growing like a `Vec<u8>` (amortised,
/// each growth copies what is there). Only bytes that were written can be read.
#[derive(Debug)]
pub struct PageVec {
    buf: AlignedBuf,
    len: usize,
}

impl Default for PageVec {
    fn default() -> Self {
        Self::new()
    }
}

impl PageVec {
    /// An empty buffer that owns no memory yet.
    pub fn new() -> Self {
        let align = page_size();
        Self {
            // What `AlignedBuf::new(0, align)` builds, without its `Result`.
            buf: AlignedBuf::empty(align),
            len: 0,
        }
    }

    /// An empty buffer with room for exactly `capacity` bytes (not zero-filled).
    pub fn with_capacity(capacity: usize) -> Result<Self, AlignedAllocError> {
        Ok(Self {
            buf: AlignedBuf::new(capacity, page_size())?,
            len: 0,
        })
    }

    /// Like [`with_capacity`](Self::with_capacity), but an impossible size gives an empty buffer
    /// that grows as data arrives (for a length that a server announced).
    pub fn with_capacity_hint(capacity: usize) -> Self {
        Self::with_capacity(capacity).unwrap_or_default()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Make room for `additional` more bytes.
    pub fn try_reserve(&mut self, additional: usize) -> Result<(), AlignedAllocError> {
        let align = page_size();
        let needed = self.len.checked_add(additional).ok_or(AlignedAllocError {
            len: usize::MAX,
            align,
        })?;
        if needed <= self.buf.len() {
            return Ok(());
        }
        let doubled = self.buf.len().saturating_mul(2).max(needed);
        let mut grown =
            AlignedBuf::new(doubled, align).or_else(|_| AlignedBuf::new(needed, align))?;
        // SAFETY: both allocations hold at least `len` bytes and are distinct; the first `len`
        // bytes of the old one are initialised.
        unsafe { std::ptr::copy_nonoverlapping(self.buf.as_ptr(), grown.as_mut_ptr(), self.len) };
        self.buf = grown;
        Ok(())
    }

    /// Append a copy of `data`.
    pub fn try_extend_from_slice(&mut self, data: &[u8]) -> Result<(), AlignedAllocError> {
        self.try_reserve(data.len())?;
        // SAFETY: room was just made for `data.len()` bytes after the first `len`; `data` cannot
        // overlap a buffer that `self` owns exclusively.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                self.buf.as_mut_ptr().add(self.len),
                data.len(),
            )
        };
        self.len += data.len();
        Ok(())
    }

    /// The first byte after the written ones, and how many fit there.
    pub(crate) fn spare(&mut self) -> (*mut u8, usize) {
        // SAFETY: `len <= capacity`, so the offset stays inside (or at the end of) the buffer.
        let ptr = unsafe { self.buf.as_mut_ptr().add(self.len) };
        (ptr, self.buf.len() - self.len)
    }

    /// Declare the first `len` bytes written.
    ///
    /// # Safety
    /// `len <= capacity()`, and every one of the first `len` bytes has been written.
    pub(crate) unsafe fn set_len(&mut self, len: usize) {
        debug_assert!(len <= self.buf.len());
        self.len = len;
    }

    /// `len` bytes written in place by `fill`, without zero-filling them first.
    ///
    /// # Safety
    /// `fill` must write every byte of the slice it is given, and read none before writing it.
    pub(crate) unsafe fn filled(
        len: usize,
        fill: impl FnOnce(&mut [u8]),
    ) -> Result<Self, AlignedAllocError> {
        let mut out = Self::with_capacity(len)?;
        if len >= HUGE_PAGE_MIN_BYTES {
            advise_huge_pages(out.buf.as_mut_ptr(), len);
        }
        // The slice covers memory that `fill` only writes (the caller's promise).
        fill(std::slice::from_raw_parts_mut(out.buf.as_mut_ptr(), len));
        out.len = len;
        Ok(out)
    }

    /// The bytes written, to change them in place.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: the first `len` bytes are initialised and borrowed exclusively.
        unsafe { std::slice::from_raw_parts_mut(self.buf.as_mut_ptr(), self.len) }
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: the first `len` bytes are initialised and owned by `self`.
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr(), self.len) }
    }

    /// The bytes written, as `Bytes` over this very memory.
    pub fn into_bytes(self) -> Bytes {
        if self.len == 0 {
            return Bytes::new();
        }
        Bytes::from_owner(self)
    }
}

impl AsRef<[u8]> for PageVec {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::ops::Deref for PageVec {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::io::Write for PageVec {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        self.try_extend_from_slice(data)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::OutOfMemory, e))?;
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

// SAFETY: `as_mut_ptr` points at `capacity` writable bytes owned by `self`; `filled_until` is
// only told how far zstd has written.
unsafe impl zstd::zstd_safe::WriteBuf for PageVec {
    fn as_slice(&self) -> &[u8] {
        PageVec::as_slice(self)
    }
    fn capacity(&self) -> usize {
        self.buf.len()
    }
    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.buf.as_mut_ptr()
    }
    unsafe fn filled_until(&mut self, n: usize) {
        self.set_len(n);
    }
}

/// Ask for huge pages for the whole ones inside `ptr..ptr + len`: a large new buffer costs a
/// page fault for every page of it.
pub(crate) fn advise_huge_pages(ptr: *mut u8, len: usize) {
    #[cfg(target_os = "linux")]
    {
        let before = ptr.align_offset(HUGE_PAGE_BYTES);
        let whole = len.saturating_sub(before) / HUGE_PAGE_BYTES * HUGE_PAGE_BYTES;
        if whole > 0 {
            // SAFETY: the range lies inside the allocation; the advice changes no contents.
            unsafe { libc::madvise(ptr.add(before).cast(), whole, libc::MADV_HUGEPAGE) };
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (ptr, len);
}

/// `value` as pretty JSON, written straight into a page-aligned buffer: what s3dlio builds and
/// puts itself must never be refused as the caller's unaligned memory.
pub(crate) fn page_json<T: serde::Serialize>(value: &T) -> serde_json::Result<Bytes> {
    let mut out = PageVec::new();
    serde_json::to_writer_pretty(&mut out, value)?;
    Ok(out.into_bytes())
}

/// `src` copied into a page-aligned buffer, for the places that have to copy anyway.
/// Aborts when the memory cannot be had, as `Bytes::copy_from_slice` does.
pub fn page_copy(src: &[u8]) -> Bytes {
    let mut out = PageVec::new();
    if out.try_extend_from_slice(src).is_err() {
        std::alloc::handle_alloc_error(Layout::new::<u8>());
    }
    out.into_bytes()
}

/// A fixed block of zeros starting on a page. The zeros come from the allocator (`calloc`), so
/// the operating system supplies those of a large block only when it is touched.
#[derive(Debug)]
pub struct PageZeroed {
    /// What was allocated: `len` plus one page, alignment 1.
    base: NonNull<u8>,
    layout: Layout,
    /// The first page boundary in it.
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: a plain heap allocation that is never moved or resized.
unsafe impl Send for PageZeroed {}
unsafe impl Sync for PageZeroed {}

impl PageZeroed {
    /// `None` when `len` bytes cannot be had (never an abort).
    pub fn new(len: usize) -> Option<Self> {
        let page = page_size();
        let layout = Layout::array::<u8>(len.checked_add(page)?).ok()?;
        // SAFETY: the layout has a non-zero size (at least one page).
        let base = NonNull::new(unsafe { alloc_zeroed(layout) })?;
        let pad = base.as_ptr().align_offset(page);
        // SAFETY: `pad < page`, and the block is `len + page` long.
        let ptr = unsafe { NonNull::new_unchecked(base.as_ptr().add(pad)) };
        Some(Self {
            base,
            layout,
            ptr,
            len,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The address of the block (on a page), for buffer exports.
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `len` initialised (zeroed) bytes, borrowed exclusively through `self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    /// The block as `Bytes` over this very memory.
    pub fn into_bytes(self) -> Bytes {
        if self.len == 0 {
            return Bytes::new();
        }
        Bytes::from_owner(self)
    }
}

impl AsRef<[u8]> for PageZeroed {
    fn as_ref(&self) -> &[u8] {
        // SAFETY: `len` initialised bytes owned by `self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for PageZeroed {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with exactly this layout.
        unsafe { dealloc(self.base.as_ptr(), self.layout) };
    }
}

/// `len` zero bytes starting on a page, as a `BytesMut` (for `split_to` / `unsplit`). One page
/// more is allocated and left unused in front. Aborts like `BytesMut::zeroed`.
pub(crate) fn zeroed_master(len: usize) -> BytesMut {
    let page = page_size();
    let mut all = BytesMut::zeroed(len.saturating_add(page));
    let pad = all.as_ptr().align_offset(page);
    let mut out = all.split_off(pad);
    out.truncate(len);
    out
}

/// An empty `BytesMut` with room for `capacity` bytes, starting on a page. It stays there only
/// while it is not grown beyond `capacity`.
pub(crate) fn page_bytes_mut(capacity: usize) -> BytesMut {
    let page = page_size();
    let mut all = BytesMut::with_capacity(capacity.saturating_add(page));
    let pad = all.as_ptr().align_offset(page);
    all.split_off(pad)
}

/// The rest of `file`, read into a page-aligned buffer sized from `len_hint`. One copy (the
/// kernel's), no zero-filling.
pub(crate) fn read_to_page_vec(
    file: &mut std::fs::File,
    len_hint: u64,
) -> std::io::Result<PageVec> {
    let oom = |e: AlignedAllocError| std::io::Error::new(std::io::ErrorKind::OutOfMemory, e);
    let hint = usize::try_from(len_hint).map_err(|_| std::io::ErrorKind::OutOfMemory)?;
    let mut out = PageVec::with_capacity(hint).map_err(oom)?;
    loop {
        if out.len() == out.capacity() {
            // Full: see whether the file goes on (it may have grown) before making room.
            let mut probe = [0u8; 64];
            match std::io::Read::read(file, &mut probe) {
                Ok(0) => return Ok(out),
                Ok(n) => out.try_extend_from_slice(&probe[..n]).map_err(oom)?,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        } else if read_some(file, &mut out, usize::MAX)? == 0 {
            return Ok(out);
        }
    }
}

/// Append exactly `len` bytes of `file`, from where it stands, to `out` (which has room for
/// them). An early end of file is an error.
pub(crate) fn read_exact_into(
    file: &mut std::fs::File,
    out: &mut PageVec,
    len: usize,
) -> std::io::Result<()> {
    let end = out.len() + len;
    while out.len() < end {
        if read_some(file, out, end - out.len())? == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
    }
    Ok(())
}

/// One read of at most `most` bytes into the free room of `out`; the number read.
fn read_some(file: &mut std::fs::File, out: &mut PageVec, most: usize) -> std::io::Result<usize> {
    let (ptr, room) = out.spare();
    let room = room.min(most);
    loop {
        #[cfg(unix)]
        let got = {
            use std::os::unix::io::AsRawFd;
            // SAFETY: `ptr` has `room` writable bytes; `read` writes them without reading them.
            let n = unsafe { libc::read(file.as_raw_fd(), ptr.cast(), room) };
            usize::try_from(n).map_err(|_| std::io::Error::last_os_error())
        };
        #[cfg(not(unix))]
        let got = {
            // SAFETY: zero-filled before the slice is made.
            unsafe { std::ptr::write_bytes(ptr, 0, room) };
            std::io::Read::read(file, unsafe { std::slice::from_raw_parts_mut(ptr, room) })
        };
        match got {
            Ok(n) => {
                // SAFETY: `n` bytes were written after the first `len`.
                unsafe { out.set_len(out.len() + n) };
                return Ok(n);
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
}

/// The whole file at `path`, on a page. Blocking.
pub(crate) fn read_file_blocking(path: &std::path::Path) -> std::io::Result<Bytes> {
    let mut file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    Ok(read_to_page_vec(&mut file, len)?.into_bytes())
}

/// [`read_file_blocking`] on a blocking thread (what `tokio::fs::read` does, aligned).
pub(crate) async fn read_file(path: std::path::PathBuf) -> std::io::Result<Bytes> {
    tokio::task::spawn_blocking(move || read_file_blocking(&path))
        .await
        .map_err(std::io::Error::other)?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_buf_creation() {
        let mut buf = AlignedBuf::new(8192, 4096).unwrap();
        assert_eq!(buf.len(), 8192);
        assert_eq!(buf.align(), 4096);
        assert_eq!(buf.as_ptr() as usize % 4096, 0); // Check alignment

        // Ensure we can write to the buffer
        let slice = buf.as_mut_slice();
        slice[0] = 42;
        assert_eq!(slice[0], 42);
    }

    #[tokio::test]
    async fn buffer_pool_basic() {
        // Timeout guard: this test must complete in under 5 seconds.
        // A hang here means give() is blocking on a full channel (deadlock) —
        // that is a real production bug, not just a test issue.
        let result = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            let pool = BufferPool::new(2, 4096, 4096).unwrap();

            // Take buffer
            let mut buf1 = pool.take().await.unwrap();
            assert_eq!(buf1.len(), 4096);

            // Modify buffer
            buf1.as_mut_slice()[0] = 123;

            // Return buffer (non-blocking try_send — must not deadlock even if pool is full)
            pool.give(buf1);

            // Take again - should get a buffer (possibly reused)
            let buf2 = pool.take().await.unwrap();
            assert_eq!(buf2.len(), 4096);
        })
        .await;
        assert!(
            result.is_ok(),
            "buffer_pool_basic timed out — give() deadlocked on full channel"
        );
    }

    #[test]
    fn buffer_pool_config() {
        let config = BufferPoolConfig::default()
            .with_capacity(32)
            .with_buffer_size(8 * 1024 * 1024)
            .with_alignment(4096);

        assert_eq!(config.capacity, 32);
        assert_eq!(config.buffer_size, 8 * 1024 * 1024);
        assert_eq!(config.alignment, 4096);
    }
}

#[cfg(test)]
mod aligned_alloc_tests {
    use super::*;

    /// Round 2, item 3: allocation problems are errors, never panics or aborts.
    #[test]
    fn impossible_allocations_are_errors_not_panics() {
        assert!(AlignedBuf::new(usize::MAX, 4096).is_err(), "size overflow");
        assert!(
            AlignedBuf::new(1 << 20, 3).is_err(),
            "alignment not a power of two"
        );
        assert!(AlignedBuf::new(1 << 20, 0).is_err(), "zero alignment");
        let e = AlignedBuf::new(usize::MAX / 2, 4096).unwrap_err();
        assert_eq!(e.align, 4096);
        assert!(e.to_string().contains("4096"));
    }

    #[test]
    fn zero_length_buffer_owns_nothing_and_drops_cleanly() {
        let b = AlignedBuf::new(0, 4096).unwrap();
        assert!(b.is_empty());
        assert!(b.as_slice().is_empty());
    }
}

#[cfg(test)]
mod aligned_init_tests {
    use super::*;

    /// Round 3: slice accessors never expose uninitialised memory.
    #[test]
    fn slices_over_a_fresh_buffer_are_zero() {
        let mut b = AlignedBuf::new(1 << 20, 4096).unwrap();
        // Poison the raw memory first, as a recycled allocation might look.
        unsafe { std::ptr::write_bytes(b.as_mut_ptr(), 0xEE, b.len()) };
        // (assume_init was NOT called, so the first slice access zero-fills.)
        assert!(b.as_slice().iter().all(|&x| x == 0));
        b.as_mut_slice()[7] = 9;
        assert_eq!(b.as_slice()[7], 9, "zero-fill must happen only once");
    }

    #[test]
    fn assume_init_keeps_what_the_owner_wrote() {
        let mut b = AlignedBuf::new(8192, 4096).unwrap();
        unsafe {
            std::ptr::write_bytes(b.as_mut_ptr(), 0x5A, 8192);
            b.assume_init();
        }
        assert!(b.as_slice().iter().all(|&x| x == 0x5A));
    }

    #[test]
    fn new_zeroed_is_zero_and_aligned() {
        let b = AlignedBuf::new_zeroed(1 << 20, 4096).unwrap();
        assert_eq!(b.as_ptr() as usize % 4096, 0);
        assert!(b.as_slice().iter().all(|&x| x == 0));
        assert!(AlignedBuf::new_zeroed(usize::MAX, 4096).is_err());
        assert!(AlignedBuf::new_zeroed(0, 4096).unwrap().is_empty());
    }

    #[tokio::test]
    async fn zero_capacity_pool_is_an_error_not_a_panic() {
        assert_eq!(
            BufferPool::new(0, 4096, 4096).unwrap_err(),
            BufferPoolError::ZeroCapacity
        );
        assert!(BufferPoolConfig::default()
            .with_capacity(0)
            .build()
            .is_err());
    }

    /// Round 4: the permit travels with the buffer. With capacity 2, a third `take` must wait
    /// until one of the first two is dropped. The pool bounds buffers CHECKED OUT at once, not all
    /// allocations: the asynchronous prefill and on-demand allocation can coexist (see `take`).
    #[tokio::test]
    async fn checked_out_buffers_are_bounded_by_capacity() {
        let pool = BufferPool::new(2, 4096, 4096).unwrap();
        let a = pool.take().await.unwrap();
        let b = pool.take().await.unwrap();
        assert_eq!(
            pool.capacity(),
            0,
            "no permit left while two buffers are out"
        );
        let third = tokio::time::timeout(std::time::Duration::from_millis(150), pool.take()).await;
        assert!(
            third.is_err(),
            "a third buffer was handed out beyond capacity"
        );
        drop(a);
        let c = tokio::time::timeout(std::time::Duration::from_secs(2), pool.take())
            .await
            .expect("dropping a lease frees its permit")
            .unwrap();
        assert_eq!(pool.capacity(), 0);
        drop((b, c));
        assert_eq!(pool.capacity(), 2);
    }

    /// A cancelled holder (its future dropped while it holds a lease) frees the permit too.
    #[tokio::test]
    async fn dropping_a_waiting_or_holding_task_frees_the_budget() {
        let pool = BufferPool::new(1, 4096, 4096).unwrap();
        let p2 = pool.clone();
        let holder = tokio::spawn(async move {
            let _b = p2.take().await.unwrap();
            tokio::time::sleep(std::time::Duration::from_secs(60)).await;
        });
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert_eq!(pool.capacity(), 0);
        holder.abort();
        let _ = holder.await;
        let again = tokio::time::timeout(std::time::Duration::from_secs(2), pool.take()).await;
        assert!(again.is_ok(), "an aborted holder leaked its permit");
    }

    #[tokio::test]
    async fn closed_pool_take_is_an_error_not_a_panic() {
        let pool = BufferPool::new(1, 4096, 4096).unwrap();
        pool.permits.close();
        assert_eq!(pool.take().await.unwrap_err(), BufferPoolError::Closed);
    }
}
