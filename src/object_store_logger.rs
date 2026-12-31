// src/object_store_logger.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>

//! Logging wrapper for ObjectStore trait to enable op-log tracing for all backends.
//!
//! This module provides a decorator pattern wrapper that adds operation logging
//! to any ObjectStore implementation without modifying the underlying implementations.
//! Enables trace logging for file://, s3://, az://, and direct:// backends.

use anyhow::Result;
use async_trait::async_trait;
use bytes::Bytes;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::time::SystemTime;

use crate::object_store::{
    HeadMetadata, ObjectMetadata, ObjectStore, ObjectWriter, ReceiveProgress, TransferReport,
    WriterOptions,
};
use crate::s3_logger::{LogEntry, Logger};

/// Extract the scheme and container/bucket from a URI for endpoint logging.
/// Examples:
///   "s3://bucket/key" → "s3://bucket"
///   "file:///path/to/file" → "file://"
///   "az://container/blob" → "az://container"
///   "direct:///mnt/storage/file" → "direct://"
fn extract_endpoint(uri: &str) -> String {
    if let Some(scheme_end) = uri.find("://") {
        let after_scheme = scheme_end + 3;

        // For file:// and direct://, just return the scheme
        if uri.starts_with("file://") || uri.starts_with("direct://") {
            return uri[..after_scheme].to_string();
        }

        // For s3:// and az://, include the bucket/container name
        if let Some(path_start) = uri[after_scheme..].find('/') {
            return uri[..after_scheme + path_start].to_string();
        }

        // If no path separator, return entire URI
        return uri.to_string();
    }

    // Fallback for malformed URIs
    "unknown".to_string()
}

/// Strip the URI scheme prefix to get just the path for the "file" column.
/// Examples:
///   "s3://bucket/key.txt" → "bucket/key.txt"
///   "file:///tmp/data/file.dat" → "/tmp/data/file.dat"
///   "az://container/blob" → "container/blob"
///   "direct:///mnt/storage/file" → "/mnt/storage/file"
fn strip_uri_scheme(uri: &str) -> String {
    if let Some(scheme_end) = uri.find("://") {
        return uri[scheme_end + 3..].to_string();
    }

    // If no scheme found, return as-is
    uri.to_string()
}

/// `true` for the URIs of the stores that have real directories (`file://`,
/// `direct://`); `false` for object stores, where `mkdir` / `rmdir` are no-ops
/// (issue #229).
fn is_filesystem_uri(uri: &str) -> bool {
    uri.starts_with("file://") || uri.starts_with("direct://")
}

/// Get a numeric thread identifier for logging.
/// Uses a hash of the thread ID to produce a stable usize.
fn get_thread_id() -> usize {
    let mut hasher = DefaultHasher::new();
    std::thread::current().id().hash(&mut hasher);
    hasher.finish() as usize
}

/// Wrapper that adds operation logging to any ObjectStore implementation.
///
/// This decorator intercepts all ObjectStore method calls, logs them via the
/// provided Logger, and then delegates to the inner store. No changes are
/// needed to existing ObjectStore implementations.
///
/// # Example
///
/// ```rust,no_run
/// use s3dlio::{store_for_uri, LoggedObjectStore, init_op_logger, global_logger, ObjectStore};
/// use std::sync::Arc;
///
/// # async fn example() -> anyhow::Result<()> {
/// // Initialize logger
/// init_op_logger("trace.tsv.zst")?;
/// let logger = global_logger().unwrap();
///
/// // Create store and wrap with logging
/// let store = store_for_uri("file:///tmp/data")?;
/// let logged_store = LoggedObjectStore::new(Arc::from(store), logger);
///
/// // All operations now logged
/// let data = logged_store.get("file:///tmp/data/test.txt").await?;
/// # Ok(())
/// # }
/// ```
pub struct LoggedObjectStore {
    inner: Arc<dyn ObjectStore>,
    logger: Logger,
    /// What a bare container name (`create_container("bucket")`) is joined to
    /// to form the URI the row is derived from: `s3://`, `file://`,
    /// `s3://host:port/`, ... `None` when the scheme is not known (a store
    /// wrapped by hand with [`LoggedObjectStore::new`]).
    container_prefix: Option<String>,
}

impl LoggedObjectStore {
    /// Create a new LoggedObjectStore wrapping the given store.
    ///
    /// # Arguments
    /// * `inner` - The underlying ObjectStore implementation to wrap
    /// * `logger` - The Logger instance to use for recording operations
    pub fn new(inner: Arc<dyn ObjectStore>, logger: Logger) -> Self {
        Self {
            inner,
            logger,
            container_prefix: None,
        }
    }

    /// Like [`LoggedObjectStore::new`], for a store built for URIs that start
    /// with `container_prefix` (the scheme, plus the authority for an S3 host-form
    /// store: `s3://`, `file://`, `s3://10.0.0.1:9000/`).
    ///
    /// `create_container` / `delete_container` receive a bare name, not a URI.
    /// With the prefix the wrapper writes their rows with the endpoint and file
    /// the store's other rows have (`s3://bkt` + `bkt`, `file://` + `/dir`) instead
    /// of endpoint `unknown` and a bare name (issue #182).
    pub fn with_container_prefix(
        inner: Arc<dyn ObjectStore>,
        logger: Logger,
        container_prefix: String,
    ) -> Self {
        Self {
            inner,
            logger,
            container_prefix: Some(container_prefix),
        }
    }

    /// The URI a container operation's row is derived from.
    fn container_uri(&self, name: &str) -> String {
        match &self.container_prefix {
            Some(prefix) if !name.contains("://") => format!("{prefix}{name}"),
            _ => name.to_string(),
        }
    }

    /// Helper to log an operation with standard fields.
    ///
    /// # First Byte Tracking Strategy (v0.9.22+)
    ///
    /// The `first_byte_time` parameter provides approximate time-to-first-byte tracking:
    ///
    /// **For GET operations:**
    /// - Simple get() calls: first_byte ≈ end time (entire object returned at once)
    /// - We capture timestamp immediately after inner.get().await completes
    /// - This is when data first becomes available to caller
    /// - For network operations (S3/Azure/GCS), this approximates when HTTP response
    ///   headers are received and body streaming completes
    /// - Limitation: Can't distinguish header receipt from body completion without
    ///   deeper instrumentation or streaming APIs
    ///
    /// **For PUT operations:**
    /// - first_byte_time represents when upload acknowledges first chunk sent
    /// - Currently set to start time (upload begins immediately)
    /// - Future: Could track when first chunk ACK received for multipart uploads
    ///
    /// **Why this approach:**
    /// - The ObjectStore trait returns Bytes (complete data), not a Stream
    /// - To capture true first-byte timing, we'd need:
    ///   1. Streaming GET API that yields Stream<Bytes>
    ///   2. Internal instrumentation in all backend implementations
    ///   3. Access to HTTP response header timing
    /// - Current approach provides useful approximation without major refactoring
    /// - For large objects, first_byte ≈ end is acceptable for throughput analysis
    /// - For true TTFB metrics, use dedicated HTTP timing tools
    ///
    /// **Future enhancements:**
    /// - Add streaming get_stream() API to ObjectStore trait
    /// - Instrument backend implementations (s3_store, azure_store, gcs_store)
    /// - Track per-chunk timing in RangeEngine for large object analysis
    #[allow(clippy::too_many_arguments)]
    fn log_operation(
        &self,
        operation: &str,
        uri: &str,
        bytes: u64,
        num_objects: u32,
        start_time: SystemTime,
        first_byte_time: Option<SystemTime>,
        end_time: SystemTime,
        error: Option<String>,
    ) {
        record_call(
            &self.logger,
            operation,
            uri,
            bytes,
            num_objects,
            start_time,
            first_byte_time,
            end_time,
            error,
        );
    }
}

/// Build and submit ONE op-log row for a call on `uri`.
///
/// This is the single place that turns a call into a row: `client_id` from
/// [`crate::s3_logger::get_client_id`], `endpoint`/`file` derived from the URI
/// ([`extract_endpoint`], [`strip_uri_scheme`]), the calling thread. The store
/// wrappers (this one and the ones that build on it) go through it. The public S3
/// helper functions do NOT: they keep their own serializer (`S3Ops::log_op`), whose
/// row shape the golden tests pin separately, so one call writes one row whichever
/// layer wrote it (issue #169).
#[allow(clippy::too_many_arguments)] // one field per column of the row
pub(crate) fn record_call(
    logger: &Logger,
    operation: &str,
    uri: &str,
    bytes: u64,
    num_objects: u32,
    start_time: SystemTime,
    first_byte_time: Option<SystemTime>,
    end_time: SystemTime,
    error: Option<String>,
) {
    let entry = LogEntry {
        idx: 0, // Set by logger
        thread_id: get_thread_id(),
        operation: operation.to_string(),
        client_id: crate::s3_logger::get_client_id(), // Use global client_id
        num_objects,
        bytes,
        endpoint: extract_endpoint(uri),
        file: strip_uri_scheme(uri), // Strip scheme prefix from file column
        error,
        start_time,
        first_byte_time, // Actual timestamp or None
        end_time,
    };

    logger.log(entry);
}

/// One call row that is written exactly once, whichever way the call ends.
///
/// Created when a call starts and consumed by [`CallRow::finish_get`] or
/// [`CallRow::finish_head`] when it returns. If it is dropped first, the call never
/// completed: the future was dropped (cancellation) or the inner future panicked and the
/// stack unwound. Its `Drop` then writes the row as `error = "cancelled"`, so every
/// call that started is one row, never zero and never two. The row goes through
/// [`record_call`], the same builder as every other row; no column is added.
///
/// `recorded` is set before the row is built, so a failure while writing it can never lead to
/// a second row.
struct CallRow<'a> {
    logger: &'a Logger,
    operation: &'static str,
    uri: &'a str,
    start: SystemTime,
    /// The receive progress of a GET; `None` for a HEAD, which has no payload.
    progress: Option<&'a ReceiveProgress>,
    recorded: bool,
}

impl<'a> CallRow<'a> {
    /// The row of a caller-buffer GET on `uri`: its byte count is `progress.filled()`.
    fn get(logger: &'a Logger, uri: &'a str, progress: &'a ReceiveProgress) -> Self {
        Self {
            logger,
            operation: "GET",
            uri,
            start: SystemTime::now(),
            progress: Some(progress),
            recorded: false,
        }
    }

    /// The row of a typed HEAD on `uri`: metadata only, so no first byte on any outcome.
    fn head(logger: &'a Logger, uri: &'a str) -> Self {
        Self {
            logger,
            operation: "HEAD",
            uri,
            start: SystemTime::now(),
            progress: None,
            recorded: false,
        }
    }

    fn record(
        &mut self,
        bytes: u64,
        first_byte: Option<SystemTime>,
        end: SystemTime,
        error: Option<String>,
    ) {
        self.recorded = true;
        record_call(
            self.logger,
            self.operation,
            self.uri,
            bytes,
            1,
            self.start,
            first_byte,
            end,
            error,
        );
    }

    /// Record the outcome of a GET that returned: `bytes` is what the receive filled, which
    /// can be non-zero with an error. The first byte is the receive's own, or the end time
    /// when none was recorded (as for every other GET row).
    fn finish_get<T>(mut self, result: &Result<T>) {
        let end = SystemTime::now();
        let (bytes, first_byte) = self
            .progress
            .map_or((0, None), |p| (p.filled(), p.first_byte()));
        let error = result.as_ref().err().map(|e| e.to_string());
        self.record(bytes, Some(first_byte.unwrap_or(end)), end, error);
    }

    /// Record the outcome of a HEAD that returned: success is the size, absence is a
    /// successful row with 0 bytes, an error is an error row with 0 bytes.
    fn finish_head(mut self, result: &Result<Option<HeadMetadata>>) {
        let end = SystemTime::now();
        let bytes = result
            .as_ref()
            .ok()
            .and_then(Option::as_ref)
            .map_or(0, |m| m.size);
        let error = result.as_ref().err().map(|e| e.to_string());
        self.record(bytes, None, end, error);
    }
}

// This Drop writes through the same (possibly blocking, in lossless mode) logger path as a
// normal row, via `record_call`.
impl Drop for CallRow<'_> {
    fn drop(&mut self) {
        if self.recorded {
            return;
        }
        // The call did not complete. A GET keeps what was filled and its first byte when one
        // arrived, else the end time (as `finish_get` does, so a GET row's column is never
        // empty); a HEAD has neither.
        let now = SystemTime::now();
        let (bytes, first_byte) = self.progress.map_or((0, None), |p| {
            (p.filled(), Some(p.first_byte().unwrap_or(now)))
        });
        self.record(bytes, first_byte, now, Some("cancelled".to_string()));
    }
}

#[async_trait]
impl ObjectStore for LoggedObjectStore {
    async fn get(&self, uri: &str) -> Result<Bytes> {
        let start = SystemTime::now();
        let result = self.inner.get(uri).await;
        // Capture first_byte time immediately after get() completes.
        // For network operations, this approximates when the full HTTP response
        // (headers + body) has been received. For local files, this is essentially
        // the same as end time since file I/O is typically synchronous.
        let first_byte = SystemTime::now();
        let end = first_byte; // For simple get(), first_byte ≈ end

        let bytes = result.as_ref().map(|d| d.len() as u64).unwrap_or(0);
        let error = result.as_ref().err().map(|e| e.to_string());

        self.log_operation("GET", uri, bytes, 1, start, Some(first_byte), end, error);

        result
    }

    async fn get_range(&self, uri: &str, offset: u64, length: Option<u64>) -> Result<Bytes> {
        let start = SystemTime::now();
        let result = self.inner.get_range(uri, offset, length).await;
        let first_byte = SystemTime::now();
        let end = first_byte; // Range requests also return complete data

        let bytes = result.as_ref().map(|d| d.len() as u64).unwrap_or(0);
        let error = result.as_ref().err().map(|e| e.to_string());

        self.log_operation(
            "GET_RANGE",
            uri,
            bytes,
            1,
            start,
            Some(first_byte),
            end,
            error,
        );

        result
    }

    async fn put(&self, uri: &str, data: Bytes) -> Result<()> {
        let start = SystemTime::now();
        let bytes = data.len() as u64;
        // Bytes is zero-copy (reference counted, can be cloned cheaply)
        let result = self.inner.put(uri, data).await;
        let end = SystemTime::now();

        let error = result.as_ref().err().map(|e| e.to_string());

        // For PUT, first_byte represents when upload begins (start time)
        // Future: Could track when first chunk ACK received for better accuracy
        self.log_operation("PUT", uri, bytes, 1, start, Some(start), end, error);

        result
    }

    async fn put_with_report(&self, uri: &str, data: Bytes) -> Result<TransferReport> {
        let start = SystemTime::now();
        let bytes = data.len() as u64;
        // Bytes is zero-copy (reference counted, can be cloned cheaply)
        let result = self.inner.put_with_report(uri, data).await;
        let end = SystemTime::now();

        let error = result.as_ref().err().map(|e| e.to_string());

        // For PUT, first_byte represents when upload begins (start time)
        // Future: Could track when first chunk ACK received for better accuracy
        self.log_operation("PUT", uri, bytes, 1, start, Some(start), end, error);

        result
    }

    async fn put_multipart(&self, uri: &str, data: Bytes, part_size: Option<usize>) -> Result<()> {
        let start = SystemTime::now();
        let bytes = data.len() as u64;
        // Bytes is zero-copy (reference counted, can be cloned cheaply)
        let result = self.inner.put_multipart(uri, data, part_size).await;
        let end = SystemTime::now();

        let error = result.as_ref().err().map(|e| e.to_string());

        // Still log as PUT (multipart is implementation detail)
        // For multipart, first_byte = start (upload begins immediately)
        self.log_operation("PUT", uri, bytes, 1, start, Some(start), end, error);

        result
    }

    async fn list(&self, uri_prefix: &str, recursive: bool) -> Result<Vec<String>> {
        let start = SystemTime::now();
        let result = self.inner.list(uri_prefix, recursive).await;
        let end = SystemTime::now();

        let num_objects = result.as_ref().map(|v| v.len() as u32).unwrap_or(0);
        let error = result.as_ref().err().map(|e| e.to_string());

        // LIST is metadata-only operation, first_byte not applicable
        self.log_operation("LIST", uri_prefix, 0, num_objects, start, None, end, error);

        result
    }

    fn list_stream<'a>(
        &'a self,
        uri_prefix: &'a str,
        recursive: bool,
    ) -> std::pin::Pin<Box<dyn futures::stream::Stream<Item = Result<String>> + Send + 'a>> {
        use futures::stream::StreamExt;

        let start_time = SystemTime::now();
        let mut inner_stream = self.inner.list_stream(uri_prefix, recursive);
        let uri_str = uri_prefix.to_string();
        let logger = self.logger.clone();

        // Wrap stream to count objects and log when complete
        Box::pin(async_stream::stream! {
            let mut count = 0u32;
            let mut stream_error: Option<String> = None;

            while let Some(result) = inner_stream.next().await {
                match &result {
                    Ok(_) => {
                        count += 1;
                        yield result;
                    }
                    Err(e) => {
                        stream_error = Some(e.to_string());
                        yield result;
                        break;
                    }
                }
            }

            // Log the complete operation: the same row builder as every other
            // call, so this row cannot differ from list()'s (issue #181).
            record_call(
                &logger,
                "LIST",
                &uri_str,
                0,
                count,
                start_time,
                None,
                SystemTime::now(),
                stream_error,
            );
        })
    }

    async fn stat(&self, uri: &str) -> Result<ObjectMetadata> {
        let start = SystemTime::now();
        let result = self.inner.stat(uri).await;
        let end = SystemTime::now();

        let bytes = result.as_ref().map(|m| m.size).unwrap_or(0);
        let error = result.as_ref().err().map(|e| e.to_string());

        // STAT/HEAD is metadata-only, first_byte not applicable
        self.log_operation("HEAD", uri, bytes, 1, start, None, end, error);

        result
    }

    // The caller-buffer GET and the typed HEAD are forwarded explicitly, so the trait
    // default can never make a logged store look unsupported or skip the log. Each call
    // is exactly one row (see `CallRow`), whether it returns, fails or is dropped.
    async fn get_into(&self, uri: &str, dst: &mut [u8], progress: &ReceiveProgress) -> Result<()> {
        let row = CallRow::get(&self.logger, uri, progress);
        let result = self.inner.get_into(uri, dst, progress).await;
        row.finish_get(&result);
        result
    }

    async fn head(&self, uri: &str) -> Result<Option<HeadMetadata>> {
        let row = CallRow::head(&self.logger, uri);
        let result = self.inner.head(uri).await;
        row.finish_head(&result);
        result
    }

    fn list_objects_with_prefix<'a>(
        &'a self,
        uri_prefix: &'a str,
    ) -> std::pin::Pin<Box<dyn futures::stream::Stream<Item = Result<String>> + Send + 'a>> {
        use futures::stream::StreamExt;

        let start_time = SystemTime::now();
        let mut inner_stream = self.inner.list_objects_with_prefix(uri_prefix);
        let uri_str = uri_prefix.to_string();
        let logger = self.logger.clone();

        // Same wrapper as list_stream(): count the objects, log one LIST row
        // when the stream ends.
        Box::pin(async_stream::stream! {
            let mut count = 0u32;
            let mut stream_error: Option<String> = None;

            while let Some(result) = inner_stream.next().await {
                match &result {
                    Ok(_) => {
                        count += 1;
                        yield result;
                    }
                    Err(e) => {
                        stream_error = Some(e.to_string());
                        yield result;
                        break;
                    }
                }
            }

            record_call(
                &logger,
                "LIST",
                &uri_str,
                0,
                count,
                start_time,
                None,
                SystemTime::now(),
                stream_error,
            );
        })
    }

    async fn delete(&self, uri: &str) -> Result<()> {
        let start = SystemTime::now();
        let result = self.inner.delete(uri).await;
        let end = SystemTime::now();

        let error = result.as_ref().err().map(|e| e.to_string());

        // DELETE is metadata-only operation, no data transfer
        self.log_operation("DELETE", uri, 0, 1, start, None, end, error);

        result
    }

    async fn delete_batch(&self, uris: &[String]) -> Result<()> {
        let start = SystemTime::now();
        let result = self.inner.delete_batch(uris).await;
        let end = SystemTime::now();

        let error = result.as_ref().err().map(|e| e.to_string());

        // Log batch delete with object count (metadata-only, no first_byte)
        let uri_str = if uris.is_empty() { "(empty)" } else { &uris[0] };
        self.log_operation(
            "DELETE_BATCH",
            uri_str,
            0,
            uris.len() as u32,
            start,
            None,
            end,
            error,
        );

        result
    }

    async fn delete_prefix(&self, uri_prefix: &str) -> Result<()> {
        let start = SystemTime::now();
        let result = self.inner.delete_prefix(uri_prefix).await;
        let end = SystemTime::now();

        let error = result.as_ref().err().map(|e| e.to_string());

        // Don't know exact count, use 0 to indicate prefix operation (no first_byte)
        self.log_operation("DELETE_PREFIX", uri_prefix, 0, 0, start, None, end, error);

        result
    }

    async fn create_container(&self, name: &str) -> Result<()> {
        let start = SystemTime::now();
        let result = self.inner.create_container(name).await;
        let end = SystemTime::now();

        let error = result.as_ref().err().map(|e| e.to_string());

        // CREATE_CONTAINER is metadata-only operation
        self.log_operation(
            "CREATE_CONTAINER",
            &self.container_uri(name),
            0,
            1,
            start,
            None,
            end,
            error,
        );

        result
    }

    async fn delete_container(&self, name: &str) -> Result<()> {
        let start = SystemTime::now();
        let result = self.inner.delete_container(name).await;
        let end = SystemTime::now();

        let error = result.as_ref().err().map(|e| e.to_string());

        // DELETE_CONTAINER is metadata-only operation
        self.log_operation(
            "DELETE_CONTAINER",
            &self.container_uri(name),
            0,
            1,
            start,
            None,
            end,
            error,
        );

        result
    }

    async fn exists(&self, uri: &str) -> Result<bool> {
        let start = SystemTime::now();
        // `exists` is defined as "stat() succeeds" (the trait default, and no store
        // overrides it). Ask the inner store's stat so that a negative answer can be
        // recorded the way the same failed HEAD is recorded by `stat`: the error
        // column holds the error the HEAD returned (issue #189). Calling
        // `inner.exists()` would hide that error, and probing again to recover it
        // would add a request the op-log does not show.
        let stat = self.inner.stat(uri).await;
        let end = SystemTime::now();

        let (exists, error) = match stat {
            Ok(_) => (true, None),
            Err(e) => (false, Some(e.to_string())),
        };

        // Log as HEAD operation (existence check, metadata-only)
        self.log_operation("HEAD", uri, 0, 1, start, None, end, error);

        Ok(exists)
    }

    async fn get_with_validation(
        &self,
        uri: &str,
        expected_checksum: Option<&str>,
    ) -> Result<Bytes> {
        let start = SystemTime::now();
        let result = self.inner.get_with_validation(uri, expected_checksum).await;
        let first_byte = SystemTime::now();
        let end = first_byte;

        let bytes = result.as_ref().map(|d| d.len() as u64).unwrap_or(0);
        let error = result.as_ref().err().map(|e| e.to_string());

        // Log as GET with validation (capture first_byte like regular GET)
        self.log_operation("GET", uri, bytes, 1, start, Some(first_byte), end, error);

        result
    }

    async fn get_range_with_validation(
        &self,
        uri: &str,
        offset: u64,
        length: Option<u64>,
        expected_checksum: Option<&str>,
    ) -> Result<Bytes> {
        let start = SystemTime::now();
        let result = self
            .inner
            .get_range_with_validation(uri, offset, length, expected_checksum)
            .await;
        let first_byte = SystemTime::now();
        let end = first_byte;

        let bytes = result.as_ref().map(|d| d.len() as u64).unwrap_or(0);
        let error = result.as_ref().err().map(|e| e.to_string());

        self.log_operation(
            "GET_RANGE",
            uri,
            bytes,
            1,
            start,
            Some(first_byte),
            end,
            error,
        );

        result
    }

    async fn load_checkpoint_with_validation(
        &self,
        checkpoint_uri: &str,
        expected_checksum: Option<&str>,
    ) -> Result<Vec<u8>> {
        let start = SystemTime::now();
        let result = self
            .inner
            .load_checkpoint_with_validation(checkpoint_uri, expected_checksum)
            .await;
        let first_byte = SystemTime::now();
        let end = first_byte;

        let bytes = result.as_ref().map(|d| d.len() as u64).unwrap_or(0);
        let error = result.as_ref().err().map(|e| e.to_string());

        // Checkpoint load is a GET operation
        self.log_operation(
            "GET",
            checkpoint_uri,
            bytes,
            1,
            start,
            Some(first_byte),
            end,
            error,
        );

        result
    }

    async fn create_writer(
        &self,
        uri: &str,
        options: WriterOptions,
    ) -> Result<Box<dyn ObjectWriter>> {
        // Note: We log the final write, not the writer creation
        // The writer itself will handle logging when finalized
        self.inner.create_writer(uri, options).await
    }

    // ------------------------------------------------------------------
    // Methods with a trait default. The wrapper must never change what the
    // inner store does (issue #177), AND must never hide a real request from the
    // op-log. Which of the two applies depends on whether the inner store's
    // implementation is a native backend operation or just the trait default:
    //
    // * `get_optimized`, `get_range_optimized`: forwarded, and recorded as the GET
    //   and GET_RANGE they are (they were recorded as such, through the default
    //   calling `get`/`get_range`, before).
    // * `copy`, `rename`: a NATIVE implementation (`has_native_copy`,
    //   `has_native_rename`: today only the `rename(2)` of `file://` and
    //   `direct://`) is forwarded and NOT recorded (no op name describes it). When
    //   the inner store uses the trait default (every S3, Azure, GCS and
    //   multi-endpoint copy and rename), the default algorithm runs over THIS
    //   wrapper, so its real GET, PUT and DELETE requests are recorded, one row each.
    // * `pre_stat_objects`: not overridden; the default stats through this wrapper
    //   (one HEAD row per URI). `pre_stat_and_cache` additionally hands the sizes
    //   to the inner store's cache (`seed_size_cache`) without a request.
    // * `rmdir` on `file://` / `direct://`: recorded as ONE `DELETE_PREFIX` row on
    //   the directory URI (bytes 0, count 0, no first byte, the error on failure),
    //   recursive or not, exactly as `delete_prefix` is, so a whole tree removed
    //   through s3dlio is never missing from the log (issue #228). `DELETE_PREFIX` is
    //   an op name the format already has, so this is NOT a format change. The inner
    //   store's `rmdir` never routes back through a logger, so there is exactly one
    //   row per call.
    // * `rmdir` on an object store (`s3://`, `az://`, `gs://`): forwarded SILENTLY.
    //   It is a no-op (an object store has no directories): no request is sent and
    //   nothing is deleted, so a `DELETE_PREFIX` row would claim a deletion that did
    //   not happen (issue #229).
    // * `mkdir` (every backend), `update_metadata`, `update_properties`: forwarded
    //   SILENTLY. They have no op name in the format, and adding one is a format
    //   change (a `mkdir` can be inferred from the writes that follow it). `mkdir` on an object store is a no-op that
    //   sends no request (issue #229).
    // ------------------------------------------------------------------

    async fn get_optimized(&self, uri: &str) -> Result<Bytes> {
        let start = SystemTime::now();
        let result = self.inner.get_optimized(uri).await;
        let first_byte = SystemTime::now();
        let end = first_byte;

        let bytes = result.as_ref().map(|d| d.len() as u64).unwrap_or(0);
        let error = result.as_ref().err().map(|e| e.to_string());

        self.log_operation("GET", uri, bytes, 1, start, Some(first_byte), end, error);

        result
    }

    async fn get_range_optimized(
        &self,
        uri: &str,
        offset: u64,
        length: Option<u64>,
        chunk_size: Option<usize>,
        max_concurrency: Option<usize>,
    ) -> Result<Bytes> {
        let start = SystemTime::now();
        let result = self
            .inner
            .get_range_optimized(uri, offset, length, chunk_size, max_concurrency)
            .await;
        let first_byte = SystemTime::now();
        let end = first_byte;

        let bytes = result.as_ref().map(|d| d.len() as u64).unwrap_or(0);
        let error = result.as_ref().err().map(|e| e.to_string());

        self.log_operation(
            "GET_RANGE",
            uri,
            bytes,
            1,
            start,
            Some(first_byte),
            end,
            error,
        );

        result
    }

    // `pre_stat_objects` is NOT overridden: the trait default stats every URI through
    // `self.stat`, i.e. through this wrapper, so each URI is one recorded `HEAD` row,
    // exactly as before W2, and the inner store (whatever it is) answers each `stat`.

    async fn pre_stat_and_cache(&self, uris: &[String], max_concurrent: usize) -> Result<usize> {
        // The stats go through this wrapper (one recorded HEAD per URI). Then the sizes
        // they found are handed to the inner store's size cache, which is what the
        // inner store's own `pre_stat_and_cache` would have filled (issue #177), with
        // no further request.
        let size_map = self.pre_stat_objects(uris, max_concurrent).await?;
        self.inner.seed_size_cache(&size_map).await;
        Ok(size_map.len())
    }

    async fn seed_size_cache(&self, sizes: &std::collections::HashMap<String, u64>) {
        self.inner.seed_size_cache(sizes).await
    }

    fn has_native_copy(&self) -> bool {
        self.inner.has_native_copy()
    }

    fn has_native_rename(&self) -> bool {
        self.inner.has_native_rename()
    }

    async fn copy(&self, src_uri: &str, dst_uri: &str) -> Result<()> {
        if self.inner.has_native_copy() {
            // A native copy is one backend call that no op name describes: forwarded,
            // not recorded.
            return self.inner.copy(src_uri, dst_uri).await;
        }
        // The trait default (`get` then `put`), run over THIS wrapper so that the real
        // GET and PUT requests it makes are recorded, one row each.
        let data = self.get(src_uri).await?;
        self.put(dst_uri, data).await
    }

    async fn rename(&self, src_uri: &str, dst_uri: &str) -> Result<()> {
        if self.inner.has_native_rename() {
            // `rename(2)`: atomic, no op name describes it: forwarded, not recorded.
            return self.inner.rename(src_uri, dst_uri).await;
        }
        // The trait default (`copy` then `delete`), run over THIS wrapper so that the
        // GET + PUT (or the native copy) and the DELETE are recorded, one row each.
        self.copy(src_uri, dst_uri).await?;
        self.delete(src_uri).await
    }

    async fn mkdir(&self, uri: &str) -> Result<()> {
        self.inner.mkdir(uri).await
    }

    async fn rmdir(&self, uri: &str, recursive: bool) -> Result<()> {
        // An object-store `rmdir` is a no-op (issue #229): nothing is deleted and no
        // request is sent, so a DELETE_PREFIX row ("everything under this prefix was
        // deleted") would be false. Forward it unrecorded.
        if !is_filesystem_uri(uri) {
            return self.inner.rmdir(uri, recursive).await;
        }

        let start = SystemTime::now();
        let result = self.inner.rmdir(uri, recursive).await;
        let end = SystemTime::now();

        let error = result.as_ref().err().map(|e| e.to_string());

        // Same shape as `delete_prefix`: the directory URI, bytes 0, count 0 (the
        // number of entries removed is not known), no first_byte. Recorded whether
        // the removal succeeds or fails, recursive or not (issue #228), on file://
        // and direct:// -- the stores where a directory really is removed.
        self.log_operation("DELETE_PREFIX", uri, 0, 0, start, None, end, error);

        result
    }

    async fn update_metadata(
        &self,
        uri: &str,
        metadata: &std::collections::HashMap<String, String>,
    ) -> Result<()> {
        self.inner.update_metadata(uri, metadata).await
    }

    async fn update_properties(
        &self,
        uri: &str,
        properties: &crate::object_store::ObjectProperties,
    ) -> Result<()> {
        self.inner.update_properties(uri, properties).await
    }

    async fn get_writer(&self, uri: &str) -> Result<Box<dyn ObjectWriter>> {
        // Delegate to inner store - writer operations logged at write time
        self.inner.get_writer(uri).await
    }

    async fn get_writer_with_compression(
        &self,
        uri: &str,
        compression: crate::object_store::CompressionConfig,
    ) -> Result<Box<dyn ObjectWriter>> {
        // Delegate to inner store - writer operations logged at write time
        self.inner
            .get_writer_with_compression(uri, compression)
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_endpoint() {
        assert_eq!(
            extract_endpoint("s3://my-bucket/path/to/key"),
            "s3://my-bucket"
        );
        assert_eq!(extract_endpoint("s3://bucket"), "s3://bucket");
        assert_eq!(extract_endpoint("file:///tmp/test.txt"), "file://");
        assert_eq!(extract_endpoint("file:///path/to/file"), "file://");
        assert_eq!(
            extract_endpoint("az://container/blob/path"),
            "az://container"
        );
        assert_eq!(extract_endpoint("direct:///mnt/storage/file"), "direct://");
        assert_eq!(extract_endpoint("malformed"), "unknown");
    }

    #[test]
    fn test_strip_uri_scheme() {
        assert_eq!(
            strip_uri_scheme("s3://bucket/path/to/key.txt"),
            "bucket/path/to/key.txt"
        );
        assert_eq!(strip_uri_scheme("file:///tmp/test.txt"), "/tmp/test.txt");
        assert_eq!(strip_uri_scheme("file:///path/to/file"), "/path/to/file");
        assert_eq!(
            strip_uri_scheme("az://container/blob/path"),
            "container/blob/path"
        );
        assert_eq!(
            strip_uri_scheme("direct:///mnt/storage/file.dat"),
            "/mnt/storage/file.dat"
        );
        assert_eq!(strip_uri_scheme("no-scheme-path"), "no-scheme-path");
    }

    #[test]
    fn test_get_thread_id() {
        let id1 = get_thread_id();
        let id2 = get_thread_id();
        // Same thread should produce same ID
        assert_eq!(id1, id2);
    }
}
