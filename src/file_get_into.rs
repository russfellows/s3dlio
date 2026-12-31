// src/file_get_into.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>
//
// Caller-buffer GET (`ObjectStore::get_into`) and typed HEAD (`ObjectStore::head`) for the
// local file stores, `file://` and `direct://` (#295, #267). One implementation serves
// `FileSystemObjectStore` and `ConfigurableFileSystemObjectStore`; the contract is the one #264
// gives the network stores:
//
// * `dst.len()` is the expected length. `Ok(())` means exactly that many bytes were written AND
//   the file has exactly that size. A different size is `LengthMismatch` (decided from the
//   file's size BEFORE anything is read, so nothing is written, and re-checked afterwards in
//   case the file changed under the read). Nothing is ever written past `dst`.
// * A file that CHANGES while it is read is an error, never `Ok` with mixed data: the open
//   file's size, `mtime` and `ctime` are compared with what they were at open ([`FileId`]).
//   A different size is `LengthMismatch`, the same size with new timestamps (an in-place
//   overwrite, truncate-and-regrow, a rename-replace, an unlink, a chmod) is `VersionChanged`.
//   Limits: a write in the same kernel timestamp tick as the last change before the open, made
//   while the read runs, and a shared-`mmap` write that is not yet written back, are not seen.
//   On NETWORK and CLUSTER filesystems (NFS, Lustre, GPFS, BeeGFS, CephFS, SMB) the timestamps
//   are those the client has cached: attribute caching (`actimeo`, `lookupcache`, the
//   revalidation interval) and server/client clock or mtime lag mean a write by ANOTHER client
//   can be missed for seconds, and many of them stamp with 1 s or coarser granularity. Same-size
//   overwrites by another node are therefore detected only on a best-effort basis there; the
//   size check (`LengthMismatch`) is as good as the client's cached size. Use a
//   version-pinning store (an object store) or an external lock/handshake when another node may
//   rewrite a file that is being read.
//   `head`'s etag (`stat_etag`) is `file-<size>-<mtime in whole seconds>`: second granularity,
//   so two same-size rewrites within one second share an etag. That format predates #295 and is
//   unchanged; the open-file check above uses nanoseconds and is not affected.
// * A missing file is `NotFound`, an unreadable one `Forbidden`, a directory (or any other
//   non-regular file) `Other`. A HEAD of a missing file is `Ok(None)`.
// * Progress reports the DISTINCT destination positions filled, recorded after each copy.
//
// ## Zero copy
//
// * `file://` (and any store with direct I/O off): `pread(2)` straight into the caller's
//   buffer. No other buffer is allocated.
// * `direct://` with a destination whose ADDRESS is a multiple of the store's alignment: the
//   alignment-multiple part is read with O_DIRECT straight into the caller's buffer. No copy.
// * `direct://` otherwise (unaligned address, or the unaligned tail of an aligned one, which is
//   less than one alignment unit): the read goes through the shared bounce pool
//   (`read_direct_into`): the kernel fills an aligned bounce buffer and the bytes are copied
//   once into the destination. That copy cannot be avoided (O_DIRECT forbids unaligned memory),
//   it is the documented exception to Rule #1, and it is bounded: the pool's own buffers,
//   never a buffer of the object's size. `get_into` ALWAYS uses the pool for these bytes and
//   ignores `S3DLIO_DIRECT_IO_GET_MODE` (whose `direct` mode allocates an object-sized buffer,
//   which a caller-buffer GET must not do); the pool is tuned by `S3DLIO_DIRECT_IO_BOUNCE_*`.
//
// ## Cancellation
//
// `dst` is a borrowed `&mut [u8]`, so it is never handed to `spawn_blocking` (the future could
// be dropped while a thread still wrote into it). Every read runs INSIDE the poll of the
// returned future, through [`blocking_io`] (`block_in_place` on a marked worker of a multi-thread runtime, inline
// everywhere else, see `runtime_support`), one bounded chunk at a time ([`GET_INTO_CHUNK_BYTES`]), with a yield between
// chunks. A running read is therefore never separated from its future: when the future is
// dropped (or its task aborted) it is dropped at a chunk boundary, with no writer left.

use crate::data_loader::options::PageCacheMode;
use crate::object_error::{attach_object_error, ObjectError, ObjectErrorKind};
use crate::object_store::HeadMetadata;
use crate::receive_progress::{ReceiveProgress, SpanMark};
use crate::runtime_support::blocking_io;
use anyhow::Result;
use std::fs::File;
use std::io;
use std::path::Path;
use std::time::SystemTime;

/// The most bytes one read call asks for. Bounds how long a read runs without yielding to the
/// runtime (the granularity of cancellation), and the size of one pass through the bounce pool.
pub(crate) const GET_INTO_CHUNK_BYTES: usize = 16 * 1024 * 1024;

/// O_DIRECT parameters of a store that reads with direct I/O.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DirectParams {
    /// The store's alignment for addresses, lengths and file offsets; raised to at least the page
    /// size before use.
    pub(crate) alignment: usize,
    /// Opt-out: a file smaller than this is read buffered (as `get` does). 0 (the default of
    /// `direct_io()`): every file is read with O_DIRECT (issue #296).
    pub(crate) min_io_size: usize,
}

/// What a store asks of [`get_into`].
pub(crate) struct LocalRead<'a> {
    pub(crate) path: &'a Path,
    /// The provider named in errors: `"file"` or `"direct"` (the URI's scheme).
    pub(crate) provider: &'static str,
    /// `Some` when the store reads with O_DIRECT.
    pub(crate) direct: Option<DirectParams>,
    /// The `posix_fadvise` hint for a buffered read, when the store applies one.
    pub(crate) page_cache: Option<PageCacheMode>,
}

/// The provider a URI names.
pub(crate) fn provider_of(uri: &str) -> &'static str {
    if uri.starts_with("direct://") {
        "direct"
    } else {
        "file"
    }
}

/// The identity of a file for `stat` and `head`: its size and modification time in whole
/// seconds. Not a content hash; it changes when the file is rewritten.
pub(crate) fn stat_etag(len: u64, modified: Option<SystemTime>) -> String {
    format!(
        "file-{}-{}",
        len,
        modified
            .unwrap_or(SystemTime::UNIX_EPOCH)
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
    )
}

// ---------------------------------------------------------------------------------------
// Typed errors
// ---------------------------------------------------------------------------------------

fn kind_of_io(e: &io::Error) -> ObjectErrorKind {
    match e.kind() {
        io::ErrorKind::NotFound | io::ErrorKind::NotADirectory => ObjectErrorKind::NotFound,
        io::ErrorKind::PermissionDenied => ObjectErrorKind::Forbidden,
        _ => ObjectErrorKind::Other,
    }
}

/// A failed system call on `path`, classified from the OS error and keeping it as the source.
fn io_failure(provider: &'static str, path: &Path, what: &str, e: io::Error) -> anyhow::Error {
    let kind = kind_of_io(&e);
    attach_object_error(
        anyhow::Error::new(e),
        kind,
        provider,
        format!("cannot {what} {}", path.display()),
    )
}

fn other_error(provider: &'static str, message: String) -> anyhow::Error {
    anyhow::Error::new(ObjectError::new(ObjectErrorKind::Other, provider, message))
}

fn length_mismatch(
    provider: &'static str,
    path: &Path,
    expected: u64,
    actual: u64,
) -> anyhow::Error {
    anyhow::Error::new(ObjectError::new(
        ObjectErrorKind::LengthMismatch {
            expected,
            actual: Some(actual),
        },
        provider,
        format!(
            "{} is {actual} bytes but the destination holds {expected}",
            path.display()
        ),
    ))
}

fn not_a_regular_file(provider: &'static str, path: &Path) -> anyhow::Error {
    other_error(
        provider,
        format!("{} is not a regular file", path.display()),
    )
}

// ---------------------------------------------------------------------------------------
// HEAD
// ---------------------------------------------------------------------------------------

/// Typed HEAD of the local file at `path`: `Ok(None)` when it does not exist (or a parent is
/// not a directory), an error for a directory or any other non-regular file and for every
/// failure of `stat` (a refusal is `Forbidden`). The identity is [`stat_etag`]; a local file
/// has no version.
pub(crate) async fn head(path: &Path, provider: &'static str) -> Result<Option<HeadMetadata>> {
    match tokio::fs::metadata(path).await {
        Ok(md) if md.is_file() => Ok(Some(HeadMetadata {
            size: md.len(),
            etag: Some(stat_etag(md.len(), md.modified().ok())),
            version_id: None,
        })),
        Ok(_) => Err(not_a_regular_file(provider, path)),
        Err(e) if kind_of_io(&e) == ObjectErrorKind::NotFound => Ok(None),
        Err(e) => Err(io_failure(provider, path, "stat", e)),
    }
}

// ---------------------------------------------------------------------------------------
// GET into the caller's buffer
// ---------------------------------------------------------------------------------------

/// Why one chunk could not be read.
enum ChunkError {
    /// The file ended before the chunk was full: it shrank after its size was checked.
    Short,
    /// A system call failed.
    Io(io::Error),
    /// Progress could not be recorded (an internal invariant).
    Progress(anyhow::Error),
}

#[derive(Clone, Copy)]
enum Mode {
    /// Positional reads into the caller's buffer.
    Buffered,
    /// O_DIRECT reads, aligned to `alignment`.
    #[cfg(unix)]
    Direct { alignment: usize },
}

/// The content version of the OPEN file: its modification and status-change times, with
/// nanoseconds, from `fstat` of the descriptor, taken when the file is opened and compared again
/// after the last chunk. (Device and inode are deliberately not part of it: `fstat` of one open
/// descriptor always returns the same pair, so comparing them would test nothing. A file that is
/// replaced by `rename` over its path, or unlinked, has its LINK COUNT change, and the kernel
/// moves the `ctime` of that inode when it does, so those are seen through `ctime`.) Any
/// in-place write, truncate or extend moves `mtime` and `ctime`; a `chmod`, `chown`, hard link
/// or rename moves `ctime`. See the module docs for what this cannot see.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct FileId {
    #[cfg(unix)]
    mtime: (i64, i64),
    #[cfg(unix)]
    ctime: (i64, i64),
}

impl FileId {
    #[cfg(unix)]
    fn of(md: &std::fs::Metadata) -> Self {
        use std::os::unix::fs::MetadataExt;
        Self {
            mtime: (md.mtime(), md.mtime_nsec()),
            ctime: (md.ctime(), md.ctime_nsec()),
        }
    }

    /// Without `fstat` timestamps there is nothing to compare (the size check still runs).
    #[cfg(not(unix))]
    fn of(_md: &std::fs::Metadata) -> Self {
        Self {}
    }

    /// Which attributes differ from `now`, for the error message.
    #[cfg(unix)]
    fn differences(&self, now: &Self) -> String {
        let mut what = Vec::new();
        if self.mtime != now.mtime {
            what.push("modification time");
        }
        if self.ctime != now.ctime {
            what.push("status-change time");
        }
        what.join(", ")
    }

    #[cfg(not(unix))]
    fn differences(&self, _now: &Self) -> String {
        String::new()
    }
}

/// An open file being read into a destination, chunk by chunk.
struct Reader<'a> {
    spec: &'a LocalRead<'a>,
    file: File,
    expected: usize,
    mode: Mode,
    /// The file as it was when it was opened.
    id: FileId,
}

/// A failed O_DIRECT system call on `path`: typed like [`io_failure`], keeping the OS error. The
/// read is never retried buffered (#318).
fn direct_failure(
    provider: &'static str,
    path: &Path,
    operation: &str,
    e: io::Error,
) -> anyhow::Error {
    let kind = kind_of_io(&e);
    attach_object_error(
        anyhow::Error::new(e),
        kind,
        provider,
        format!("O_DIRECT {operation} failed for {}", path.display()),
    )
}

#[cfg(all(unix, test))]
thread_local! {
    /// Test hook: every page-cache hint this thread applied.
    pub(crate) static HINTS_APPLIED: std::cell::RefCell<Vec<PageCacheMode>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The `open(2)` flag for direct I/O. Linux only: other Unixes have no `O_DIRECT` (macOS uses
/// `fcntl(F_NOCACHE)`, which has different alignment rules), so there [`open_direct`] reports
/// the same refusal a filesystem without O_DIRECT gives. (The rest of the crate\'s `direct://`
/// write path still assumes Linux.)
#[cfg(target_os = "linux")]
const O_DIRECT_FLAG: libc::c_int = libc::O_DIRECT;
#[cfg(all(unix, not(target_os = "linux")))]
const O_DIRECT_FLAG: libc::c_int = 0;

#[cfg(unix)]
pub(crate) fn open_direct(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    if O_DIRECT_FLAG == 0 {
        return Err(io::Error::from_raw_os_error(libc::EINVAL));
    }
    #[cfg(test)]
    crate::direct_fault::on_open(path)?;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(O_DIRECT_FLAG)
        .open(path)
}

/// One `read` at `offset` into `buf`; returns the bytes read (0 at the end of the file).
#[cfg(unix)]
fn read_some_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(file, buf, offset)
}

#[cfg(not(unix))]
fn read_some_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::io::{Read, Seek};
    let mut file = file;
    file.seek(io::SeekFrom::Start(offset))?;
    file.read(buf)
}

impl<'a> Reader<'a> {
    /// Stat the file, check its size against `expected`, and open it for reading. `None` when
    /// there is nothing to read (an empty file into an empty destination).
    fn open(spec: &'a LocalRead<'a>, expected: usize) -> Result<Option<Self>> {
        let provider = spec.provider;
        let md =
            std::fs::metadata(spec.path).map_err(|e| io_failure(provider, spec.path, "stat", e))?;
        if !md.is_file() {
            return Err(not_a_regular_file(provider, spec.path));
        }
        let size = md.len();
        if size != expected as u64 {
            return Err(length_mismatch(provider, spec.path, expected as u64, size));
        }
        if expected == 0 {
            return Ok(None);
        }
        let (file, mode) = Self::open_file(spec, size)?;
        // The size was checked on the PATH; the file that was opened may be another one (the path
        // can change between `stat` and `open`). What is read is the OPEN file, so judge that.
        let opened = file
            .metadata()
            .map_err(|e| io_failure(provider, spec.path, "stat", e))?;
        if !opened.is_file() {
            return Err(not_a_regular_file(provider, spec.path));
        }
        if opened.len() != expected as u64 {
            return Err(length_mismatch(
                provider,
                spec.path,
                expected as u64,
                opened.len(),
            ));
        }
        Ok(Some(Self {
            spec,
            file,
            expected,
            mode,
            id: FileId::of(&opened),
        }))
    }

    fn open_file(spec: &LocalRead<'_>, size: u64) -> Result<(File, Mode)> {
        // A file at or above the store's opt-out size is read with O_DIRECT or not at all.
        if let Some(direct) = spec.direct {
            if size >= direct.min_io_size as u64 {
                #[cfg(unix)]
                return match open_direct(spec.path) {
                    Ok(file) => Ok((
                        file,
                        Mode::Direct {
                            alignment: crate::file_store_direct::direct_alignment(direct.alignment),
                        },
                    )),
                    Err(e) => Err(direct_failure(spec.provider, spec.path, "open", e)),
                };
                #[cfg(not(unix))]
                return Err(direct_failure(
                    spec.provider,
                    spec.path,
                    "open",
                    io::Error::new(
                        io::ErrorKind::Unsupported,
                        "O_DIRECT is not available on this platform",
                    ),
                ));
            }
        }
        let file =
            File::open(spec.path).map_err(|e| io_failure(spec.provider, spec.path, "open", e))?;
        if let Some(mode) = spec.page_cache {
            // A hint only: failing to apply it changes nothing about the read.
            let _ = crate::page_cache::apply_page_cache_hint(&file, mode, size);
            #[cfg(test)]
            HINTS_APPLIED.with(|h| h.borrow_mut().push(mode));
        }
        Ok((file, Mode::Buffered))
    }

    /// Read `dst` (the chunk at `offset` of the object) and record what was filled.
    fn read_chunk(&self, dst: &mut [u8], offset: usize, span: &mut SpanMark<'_>) -> Result<()> {
        let read = match self.mode {
            Mode::Buffered => self.read_buffered(dst, offset, span),
            #[cfg(unix)]
            Mode::Direct { alignment } => self.read_direct(dst, offset, alignment, span),
        };
        read.map_err(|e| self.classify(e, span.mark()))
    }

    /// `pread` until `dst` is full, straight into it.
    fn read_buffered(
        &self,
        dst: &mut [u8],
        offset: usize,
        span: &mut SpanMark<'_>,
    ) -> Result<(), ChunkError> {
        let mut done = 0;
        while done < dst.len() {
            let n = match read_some_at(&self.file, &mut dst[done..], (offset + done) as u64) {
                Ok(0) => return Err(ChunkError::Short),
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(ChunkError::Io(e)),
            };
            span.record_copy((offset + done) as u64, n as u64)
                .map_err(ChunkError::Progress)?;
            done += n;
        }
        Ok(())
    }

    /// O_DIRECT: the alignment-multiple part of an aligned destination is read straight into
    /// it; whatever remains (all of an unaligned destination, or the sub-alignment tail of an
    /// aligned one) goes through the bounce pool.
    #[cfg(unix)]
    fn read_direct(
        &self,
        dst: &mut [u8],
        offset: usize,
        alignment: usize,
        span: &mut SpanMark<'_>,
    ) -> Result<(), ChunkError> {
        use crate::direct_bounce::{SendPtr, NEVER_CANCELLED};
        use crate::file_store_direct::{pread_raw, read_direct_into};

        let len = dst.len();
        let head = if (dst.as_ptr() as usize).is_multiple_of(alignment) {
            len / alignment * alignment
        } else {
            0
        };

        if head > 0 {
            let max_io =
                (crate::constants::MAX_SINGLE_IO_BYTES / alignment * alignment).max(alignment);
            let base = dst.as_mut_ptr();
            let mut done = 0;
            while done < head {
                let want = (head - done).min(max_io);
                // SAFETY: `[done, done + want)` lies inside `dst` (done + want <= head <= len),
                // which is valid for writes and exclusively ours; its address and `want` are
                // multiples of the alignment, as O_DIRECT requires.
                let got = pread_raw(
                    &self.file,
                    SendPtr(unsafe { base.add(done) }),
                    want,
                    (offset + done) as u64,
                )
                .map_err(ChunkError::Io)?;
                if got == 0 {
                    return Err(ChunkError::Short);
                }
                span.record_copy((offset + done) as u64, got as u64)
                    .map_err(ChunkError::Progress)?;
                done += got;
            }
        }

        if head < len {
            // The documented bounce copy of an unaligned destination (see the module docs). The
            // future runs this inside its own poll, so nothing can cancel it midway: the flag
            // that would only abandon a wait for buffers is never set.
            let tail = len - head;
            let start = offset + head;
            let mut record = |at: usize, n: usize| {
                span.record_copy((start + at) as u64, n as u64)
                    .map(|_| ())
                    .map_err(io::Error::other)
            };
            // SAFETY: `dst[head..]` is `tail` bytes valid for writes and exclusively ours.
            unsafe {
                read_direct_into(
                    &self.file,
                    start as u64,
                    tail,
                    alignment,
                    dst.as_mut_ptr().add(head),
                    &NEVER_CANCELLED,
                    &mut record,
                )
            }
            .map_err(|e| {
                if e.kind() == io::ErrorKind::UnexpectedEof {
                    ChunkError::Short
                } else {
                    ChunkError::Io(e)
                }
            })?;
        }
        Ok(())
    }

    /// `filled`: the destination positions that were filled when the chunk failed.
    fn classify(&self, e: ChunkError, filled: u64) -> anyhow::Error {
        let spec = self.spec;
        match e {
            ChunkError::Short => {
                // The file ended early: say where, and what size it has now.
                let actual = self.file.metadata().map(|m| m.len()).unwrap_or(0);
                let expected = self.expected as u64;
                let (kind, how) = if actual == expected {
                    // It shrank during the read and was refilled to its old size since: the
                    // numbers agree, the file does not.
                    (
                        ObjectErrorKind::VersionChanged,
                        format!("and has been refilled to {actual} bytes since, so it changed during the read"),
                    )
                } else {
                    (
                        ObjectErrorKind::LengthMismatch {
                            expected,
                            actual: Some(actual),
                        },
                        format!(
                            "its size is now {actual} bytes but the destination holds {expected}"
                        ),
                    )
                };
                anyhow::Error::new(ObjectError::new(
                    kind,
                    spec.provider,
                    format!(
                        "{} ended during the read, after {filled} bytes had been read; {how}",
                        spec.path.display()
                    ),
                ))
            }
            ChunkError::Io(e) => match self.mode {
                Mode::Buffered => io_failure(spec.provider, spec.path, "read", e),
                #[cfg(unix)]
                Mode::Direct { .. } => direct_failure(spec.provider, spec.path, "read", e),
            },
            ChunkError::Progress(e) => {
                attach_object_error(e, ObjectErrorKind::Other, spec.provider, "progress")
            }
        }
    }

    /// After the last chunk the OPEN file must still be exactly `expected` bytes (else
    /// `LengthMismatch`) and still the same file version: same inode, same modification and
    /// status-change times (else `VersionChanged`: it was modified, replaced or deleted while
    /// being read, so the destination may mix versions).
    fn finish(&self) -> Result<()> {
        let spec = self.spec;
        let now = self
            .file
            .metadata()
            .map_err(|e| io_failure(spec.provider, spec.path, "stat", e))?;
        if now.len() != self.expected as u64 {
            return Err(length_mismatch(
                spec.provider,
                spec.path,
                self.expected as u64,
                now.len(),
            ));
        }
        let id = FileId::of(&now);
        if id != self.id {
            return Err(anyhow::Error::new(ObjectError::new(
                ObjectErrorKind::VersionChanged,
                spec.provider,
                format!(
                    "{} changed while it was being read ({} differ from when it was opened; the file was modified, replaced or deleted)",
                    spec.path.display(),
                    self.id.differences(&id)
                ),
            )));
        }
        #[cfg(unix)]
        if matches!(self.mode, Mode::Direct { .. }) {
            crate::file_store_direct::note_direct_get();
        }
        Ok(())
    }
}

/// Read the whole file at `spec.path` into `dst` (see the module docs for the contract).
///
/// Every write into `dst` happens inside this future, chunk by chunk, so dropping it stops
/// every writer.
pub(crate) async fn get_into(
    spec: &LocalRead<'_>,
    dst: &mut [u8],
    progress: &ReceiveProgress,
) -> Result<()> {
    let expected = dst.len();
    let Some(reader) = blocking_io(|| Reader::open(spec, expected))? else {
        return Ok(());
    };
    let mut span = SpanMark::new(progress);
    let mut offset = 0;
    while offset < expected {
        let n = GET_INTO_CHUNK_BYTES.min(expected - offset);
        blocking_io(|| reader.read_chunk(&mut dst[offset..offset + n], offset, &mut span))?;
        offset += n;
        if offset < expected {
            // The cancellation point: a dropped future or aborted task stops here, between
            // chunks, with no read in flight.
            tokio::task::yield_now().await;
        }
    }
    blocking_io(|| reader.finish())
}

#[cfg(all(test, unix))]
#[path = "file_get_into_tests.rs"]
mod mid_read_tests;

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn pattern(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| ((i % 160) + (i / 160) % 5) as u8)
            .collect()
    }

    fn spec<'a>(path: &'a Path, direct: Option<DirectParams>) -> LocalRead<'a> {
        LocalRead {
            path,
            provider: if direct.is_some() { "direct" } else { "file" },
            direct,
            page_cache: None,
        }
    }

    fn direct_params() -> Option<DirectParams> {
        Some(DirectParams {
            alignment: 4096,
            min_io_size: 4096,
        })
    }

    /// A directory is a plain typed failure, not an O_DIRECT transfer.
    #[tokio::test(flavor = "current_thread")]
    async fn a_directory_is_a_typed_error() {
        let dir = tempfile::tempdir().unwrap();
        let err = get_into(
            &spec(dir.path(), direct_params()),
            &mut [0u8; 8],
            &ReceiveProgress::new(),
        )
        .await
        .unwrap_err();
        assert_eq!(
            crate::object_error::object_error(&err).map(|e| e.kind),
            Some(ObjectErrorKind::Other)
        );
    }

    /// The reader records every copy as one contiguous run: the total is the destination
    /// length whatever the chunking.
    #[tokio::test(flavor = "current_thread")]
    async fn progress_totals_the_destination_across_chunks() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f.bin");
        let len = 2 * GET_INTO_CHUNK_BYTES + 12_345;
        std::fs::write(&path, pattern(len)).unwrap();
        for direct in [None, direct_params()] {
            let mut dst = vec![0u8; len + 8];
            let progress = ReceiveProgress::new();
            get_into(&spec(&path, direct), &mut dst[8..], &progress)
                .await
                .unwrap();
            assert_eq!(progress.filled(), len as u64);
        }
    }
}
