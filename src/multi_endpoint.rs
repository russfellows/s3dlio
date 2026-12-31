// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>

//! Multi-endpoint storage support with configurable load balancing and per-endpoint thread/process control.
//!
//! This module provides a wrapper around multiple ObjectStore instances, enabling:
//! - Load balancing across multiple storage endpoints (round-robin, least-connections)
//! - Per-endpoint statistics tracking (requests, bytes, errors, latency)
//! - Configurable thread counts per endpoint for optimal scaling
//! - Process affinity hints for multi-process scenarios
//!
//! # Examples
//!
//! ## Simple usage with round-robin:
//! ```no_run
//! # use anyhow::Result;
//! use s3dlio::multi_endpoint::{MultiEndpointStore, LoadBalanceStrategy};
//!
//! # fn main() -> Result<()> {
//! let uris = vec![
//!     "s3://endpoint1:9000/bucket/".to_string(),
//!     "s3://endpoint2:9000/bucket/".to_string(),
//!     "s3://endpoint3:9000/bucket/".to_string(),
//! ];
//! let store = MultiEndpointStore::new(uris, LoadBalanceStrategy::RoundRobin, None)?;
//! # Ok(())
//! # }
//! ```
//!
//! ## Advanced usage with per-endpoint thread configuration:
//! ```no_run
//! # use anyhow::Result;
//! use s3dlio::multi_endpoint::{MultiEndpointStore, MultiEndpointStoreConfig, EndpointConfig, LoadBalanceStrategy};
//!
//! # fn main() -> Result<()> {
//! let config = MultiEndpointStoreConfig {
//!     endpoints: vec![
//!         EndpointConfig {
//!             uri: "s3://fast-ssd:9000/bucket/".to_string(),
//!             thread_count: Some(32),  // High-performance endpoint gets more threads
//!             process_affinity: Some(0),
//!         },
//!         EndpointConfig {
//!             uri: "s3://slow-hdd:9000/bucket/".to_string(),
//!             thread_count: Some(8),   // Slower endpoint gets fewer threads
//!             process_affinity: Some(1),
//!         },
//!     ],
//!     strategy: LoadBalanceStrategy::LeastConnections,
//!     default_thread_count: Some(16),  // Fallback for endpoints without explicit config
//! };
//! let store = MultiEndpointStore::from_config(config)?;
//! # Ok(())
//! # }
//! ```

use crate::object_store::{
    store_for_uri, ObjectMetadata, ObjectStore, S3ObjectStore, TransferReport,
};
use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use bytes::Bytes;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

/// Load balancing strategy for distributing requests across endpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadBalanceStrategy {
    /// Simple round-robin: cycle through endpoints sequentially.
    /// Low overhead, good for uniform endpoints with similar performance.
    RoundRobin,

    /// Least connections: route to endpoint with fewest active requests.
    /// Better for heterogeneous endpoints or when request latencies vary.
    /// Slightly higher overhead due to active connection tracking.
    LeastConnections,
}

/// Configuration for a single storage endpoint.
#[derive(Debug, Clone)]
pub struct EndpointConfig {
    /// Storage URI (e.g., "s3://host:9000/bucket/", "file:///mnt/storage1/")
    pub uri: String,

    /// Optional thread count override for this endpoint.
    /// If None, uses the default_thread_count from MultiEndpointStoreConfig.
    /// This allows dedicating more threads to faster endpoints or
    /// limiting threads for slower/rate-limited endpoints.
    pub thread_count: Option<usize>,

    /// Optional process affinity hint for multi-process scenarios.
    /// When running multiple processes, this hints which process should
    /// primarily handle this endpoint. Useful for:
    /// - NUMA optimization (process on same NUMA node as storage)
    /// - CPU pinning (dedicate cores to specific endpoints)
    /// - Resource isolation (separate processes for different storage tiers)
    pub process_affinity: Option<usize>,
}

impl EndpointConfig {
    /// Create a simple endpoint config with just a URI (uses defaults for thread/process settings).
    pub fn new(uri: impl Into<String>) -> Self {
        Self {
            uri: uri.into(),
            thread_count: None,
            process_affinity: None,
        }
    }

    /// Create an endpoint config with custom thread count.
    pub fn with_threads(uri: impl Into<String>, thread_count: usize) -> Self {
        Self {
            uri: uri.into(),
            thread_count: Some(thread_count),
            process_affinity: None,
        }
    }

    /// Create an endpoint config with process affinity hint.
    pub fn with_process_affinity(uri: impl Into<String>, process_id: usize) -> Self {
        Self {
            uri: uri.into(),
            thread_count: None,
            process_affinity: Some(process_id),
        }
    }
}

/// Configuration for multi-endpoint store with global defaults and per-endpoint overrides.
#[derive(Debug, Clone)]
pub struct MultiEndpointStoreConfig {
    /// List of storage endpoints with optional per-endpoint settings.
    pub endpoints: Vec<EndpointConfig>,

    /// Load balancing strategy to use.
    pub strategy: LoadBalanceStrategy,

    /// Default thread count for endpoints that don't specify thread_count.
    /// If None, lets the underlying ObjectStore implementation choose.
    pub default_thread_count: Option<usize>,
}

impl MultiEndpointStoreConfig {
    /// Create a simple config from URIs with round-robin strategy and default threading.
    pub fn from_uris(uris: Vec<String>) -> Self {
        Self {
            endpoints: uris.into_iter().map(EndpointConfig::new).collect(),
            strategy: LoadBalanceStrategy::RoundRobin,
            default_thread_count: None,
        }
    }

    /// Create a config with a specific load balancing strategy.
    pub fn with_strategy(uris: Vec<String>, strategy: LoadBalanceStrategy) -> Self {
        Self {
            endpoints: uris.into_iter().map(EndpointConfig::new).collect(),
            strategy,
            default_thread_count: None,
        }
    }
}

/// Per-endpoint statistics tracked with lock-free atomic operations.
#[derive(Debug)]
pub struct EndpointStats {
    /// Total number of requests sent to this endpoint.
    pub total_requests: AtomicU64,

    /// Total bytes read from this endpoint.
    pub bytes_read: AtomicU64,

    /// Total bytes written to this endpoint.
    pub bytes_written: AtomicU64,

    /// Number of errors encountered on this endpoint.
    pub error_count: AtomicU64,

    /// Current number of active requests to this endpoint.
    /// Used by LeastConnections strategy to route to least-loaded endpoint.
    pub active_requests: AtomicUsize,
}

impl EndpointStats {
    fn new() -> Self {
        Self {
            total_requests: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            bytes_written: AtomicU64::new(0),
            error_count: AtomicU64::new(0),
            active_requests: AtomicUsize::new(0),
        }
    }

    /// Get a snapshot of current statistics (non-atomic, may be slightly inconsistent).
    pub fn snapshot(&self) -> EndpointStatsSnapshot {
        EndpointStatsSnapshot {
            total_requests: self.total_requests.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            bytes_written: self.bytes_written.load(Ordering::Relaxed),
            error_count: self.error_count.load(Ordering::Relaxed),
            active_requests: self.active_requests.load(Ordering::Relaxed),
        }
    }
}

/// Snapshot of endpoint statistics at a point in time.
#[derive(Debug, Clone, Copy)]
pub struct EndpointStatsSnapshot {
    pub total_requests: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub error_count: u64,
    pub active_requests: usize,
}

/// Internal endpoint information combining ObjectStore instance with metadata.
struct EndpointInfo {
    /// Underlying ObjectStore implementation for this endpoint.
    store: Box<dyn ObjectStore>,

    /// Original URI for this endpoint.
    uri: String,

    /// Statistics for this endpoint.
    stats: Arc<EndpointStats>,

    /// Configured thread count for this endpoint.
    thread_count: usize,

    /// Process affinity hint (if configured).
    process_affinity: Option<usize>,

    /// The endpoint URL used to create a dedicated per-endpoint S3 client, if applicable.
    /// `None` for non-S3 backends or S3 URIs routed through the global singleton client.
    store_endpoint_url: Option<String>,
}

/// Decide the per-endpoint client URL for a configured S3 endpoint URI.
///
/// Returns `Ok(Some(url))` when the URI's first segment names a server (an
/// explicit `host:port` / `[ipv6]:port`), `Ok(None)` when it is a bucket, and an
/// error for a portless IP literal (add `:port`). This is the same function
/// the single-endpoint store factory uses
/// ([`crate::object_store::s3_endpoint_url_from_uri`]), so the two can never
/// disagree about server vs bucket (issues #178, #180): `:443` and ports listed
/// in `S3DLIO_S3_ENDPOINT_TLS_PORTS` are https, everything else http.
fn s3_store_endpoint_url(uri: &str) -> Result<Option<String>> {
    crate::object_store::s3_endpoint_url_from_uri(uri)
}

/// The warning for an endpoint whose first segment is classified as a bucket but
/// contains a dot (`None` for every other endpoint).
///
/// Before issue #178 a portless `s3://minio.example.com/bucket/` endpoint named a
/// server; it now names a bucket and routes through the global client
/// (`AWS_ENDPOINT_URL`). A dotted name with no port is most likely such an old
/// endpoint, so the message says what changed and how to fix it. A genuine
/// dotted bucket name (`s3://my.bucket.name/prefix/`) triggers the same warning;
/// the text covers that case too.
fn portless_host_form_warning(uri: &str) -> Option<String> {
    let first_segment = uri.strip_prefix("s3://")?.split('/').next()?;
    match crate::s3_utils::classify_s3_first_segment(first_segment) {
        Ok(crate::s3_utils::S3FirstSegment::Bucket(name)) if name.contains('.') => Some(format!(
            "multi-endpoint S3 endpoint '{uri}': '{name}' has no port, so it is treated as a \
             BUCKET name and requests use the global client (AWS_ENDPOINT_URL), not a server \
             named '{name}'. If '{name}' is a server, add its port: s3://{name}:PORT/<bucket>/ \
             (issue #178)"
        )),
        _ => None,
    }
}

/// Multi-endpoint ObjectStore wrapper with load balancing and per-endpoint configuration.
///
/// This wrapper implements the ObjectStore trait and distributes requests across
/// multiple backend storage endpoints according to the configured load balancing strategy.
///
/// ## Replication assumption (see issue #162)
///
/// **`RoundRobin` and `LeastConnections` assume every configured endpoint is a true
/// replica exposing the same object namespace** -- e.g. several gateways or network
/// paths in front of one shared backend cluster, where any endpoint can serve any
/// object. This is a real, confirmed production usage pattern (mlp-storage's
/// `S3DLIOStorageWriter` uses it exactly this way, and its own
/// `docs/MULTI_ENDPOINT_GUIDE.md` states the same requirement explicitly: "All
/// endpoints must expose the same bucket and object namespace, or the workload will
/// see missing objects").
///
/// **This is *not* a sharding mechanism.** If your endpoints are independent,
/// non-replicated storage pools (each object lives on exactly one endpoint, used to
/// scale out capacity rather than throughput), `get`/`put`/`delete` on the standard
/// `ObjectStore` trait methods will silently route to whichever endpoint the
/// load-balancing strategy selects for *that specific call* -- which is very likely
/// not the endpoint that holds (or should hold) the object, since there is no
/// consistent/deterministic routing tied to the key. A caller in this situation must
/// either replicate every write (see [`MultiEndpointStore::put_all_endpoints`]) or
/// pin operations to a specific endpoint explicitly (see
/// [`MultiEndpointStore::get_from_endpoint`], [`MultiEndpointStore::put_to_endpoint`],
/// [`MultiEndpointStore::delete_from_endpoint`]) -- do not rely on the round-robin
/// `get`/`put`/`delete` methods for sharded, non-replicated data. (A prior consumer,
/// DLIO's `dlio_benchmark/storage/obj_store_lib.py`, worked around exactly this gap by
/// implementing its own external rank-based endpoint pinning rather than using
/// `MultiEndpointStore` at all -- the explicit pinning methods above are the native
/// equivalent of that workaround.)
///
/// ## URI Handling (v0.9.31+)
///
/// The store supports automatic URI rewriting for transparent load balancing:
///
/// - **Full URIs matching an endpoint**: If a URI starts with any configured endpoint prefix,
///   the path component is extracted and rewritten to target the selected endpoint.
///   Example: `file:///tmp/ep1/data/obj.dat` with endpoints `[file:///tmp/ep1/, file:///tmp/ep2/]`
///   becomes `file:///tmp/ep2/data/obj.dat` when routed to endpoint 2.
///
/// - **Relative paths**: Passed through unchanged to the selected endpoint's store.
///   The underlying store handles path resolution.
///
/// - **URIs not matching any endpoint**: Passed through unchanged (backward compatible).
///
/// This enables transparent multi-endpoint operation where callers can use URIs
/// constructed with any endpoint prefix, and the store will correctly route
/// operations to the load-balanced endpoint.
pub struct MultiEndpointStore {
    /// List of configured endpoints.
    endpoints: Vec<EndpointInfo>,

    /// Load balancing strategy.
    strategy: LoadBalanceStrategy,

    /// Round-robin counter (used by RoundRobin strategy).
    next_index: AtomicUsize,

    /// Normalized endpoint prefixes for URI matching (with trailing slash).
    /// Used to extract path components from full URIs for rewriting.
    endpoint_prefixes: Vec<String>,

    /// The op-log logger of the session that was Active when the store was CONSTRUCTED (`None`: the
    /// op-log was off). The bucket-form S3 endpoints write their GET/PUT helper rows through it for
    /// every operation, never to a session that is Active later (issue #294: stores capture the
    /// logger at construction).
    logger: Option<crate::s3_logger::Logger>,
}

impl MultiEndpointStore {
    /// Create a new multi-endpoint store from a list of URIs.
    ///
    /// # Arguments
    /// * `uris` - List of storage URIs (all must use the same scheme)
    /// * `strategy` - Load balancing strategy to use
    /// * `default_thread_count` - Optional default thread count per endpoint
    ///
    /// # Errors
    /// Returns an error if:
    /// - URI list is empty
    /// - URIs use different schemes (e.g., mixing s3:// and file://)
    /// - Any URI is invalid or store creation fails
    pub fn new(
        uris: Vec<String>,
        strategy: LoadBalanceStrategy,
        default_thread_count: Option<usize>,
    ) -> Result<Self> {
        let config = MultiEndpointStoreConfig {
            endpoints: uris.into_iter().map(EndpointConfig::new).collect(),
            strategy,
            default_thread_count,
        };
        Self::from_config(config)
    }

    /// Create a new multi-endpoint store from a full configuration.
    ///
    /// This allows per-endpoint thread count and process affinity configuration.
    ///
    /// # Errors
    /// Returns an error if:
    /// - Endpoint list is empty
    /// - Endpoints use different URI schemes
    /// - Any store creation fails
    pub fn from_config(config: MultiEndpointStoreConfig) -> Result<Self> {
        if config.endpoints.is_empty() {
            return Err(anyhow!(
                "Multi-endpoint store requires at least one endpoint"
            ));
        }

        if config.endpoints.len() > crate::constants::MAX_ENDPOINTS {
            return Err(anyhow!(
                "Too many endpoints: {} exceeds maximum of {} (MAX_ENDPOINTS)",
                config.endpoints.len(),
                crate::constants::MAX_ENDPOINTS
            ));
        }

        // Validate all endpoints use the same scheme
        let first_scheme = crate::uri_utils::infer_scheme_from_uri(&config.endpoints[0].uri)?;
        for endpoint in &config.endpoints[1..] {
            let scheme = crate::uri_utils::infer_scheme_from_uri(&endpoint.uri)?;
            if scheme != first_scheme {
                return Err(anyhow!(
                    "All endpoints must use the same URI scheme. Found {} and {}",
                    first_scheme,
                    scheme
                ));
            }
        }

        // Create ObjectStore instances for each endpoint
        let mut endpoints = Vec::with_capacity(config.endpoints.len());
        for endpoint_config in &config.endpoints {
            let mut store_endpoint_url: Option<String> = None;
            let store: Box<dyn ObjectStore> = 'store: {
                // For S3 URIs with an explicit endpoint host, create a dedicated per-endpoint
                // client (own connection pool, correct base URL) instead of routing through
                // the global singleton.
                if endpoint_config.uri.starts_with("s3://") {
                    if let Some(endpoint_url) = s3_store_endpoint_url(&endpoint_config.uri)? {
                        let url_for_store = endpoint_url.clone();
                        let result = crate::s3_client::run_on_global_rt(async move {
                            S3ObjectStore::for_endpoint(&url_for_store)
                                .await
                                .map(|s| Box::new(s) as Box<dyn ObjectStore>)
                        })
                        .with_context(|| {
                            format!(
                                "Failed to create per-endpoint S3 store for: {}",
                                endpoint_config.uri
                            )
                        })?;
                        store_endpoint_url = Some(endpoint_url);
                        break 'store result;
                    }
                    if let Some(warning) = portless_host_form_warning(&endpoint_config.uri) {
                        tracing::warn!("{warning}");
                    }
                    // Bucket-form endpoint on the process-wide client. A
                    // MultiEndpointStore is never wrapped in a LoggedObjectStore, so
                    // its get/put keep the S3 helper row they wrote before W2
                    // (issue #175); its other operations never wrote one.
                    break 'store Box::new(S3ObjectStore::new().with_helper_rows());
                }
                store_for_uri(&endpoint_config.uri).with_context(|| {
                    format!("Failed to create store for URI: {}", endpoint_config.uri)
                })?
            };

            let thread_count = endpoint_config
                .thread_count
                .or(config.default_thread_count)
                .unwrap_or_else(num_cpus::get);

            endpoints.push(EndpointInfo {
                store,
                uri: endpoint_config.uri.clone(),
                stats: Arc::new(EndpointStats::new()),
                thread_count,
                process_affinity: endpoint_config.process_affinity,
                store_endpoint_url,
            });
        }

        // Build normalized endpoint prefixes for URI rewriting (v0.9.31+)
        // Ensure all prefixes end with '/' for consistent matching
        let endpoint_prefixes: Vec<String> = config
            .endpoints
            .iter()
            .map(|ep| {
                if ep.uri.ends_with('/') {
                    ep.uri.clone()
                } else {
                    format!("{}/", ep.uri)
                }
            })
            .collect();

        Ok(Self {
            endpoints,
            strategy: config.strategy,
            next_index: AtomicUsize::new(0),
            endpoint_prefixes,
            logger: crate::s3_logger::global_logger(),
        })
    }

    /// Rewrite a URI for the target endpoint if it matches any configured endpoint prefix.
    ///
    /// This enables transparent load balancing where callers can use URIs constructed
    /// with any endpoint prefix, and we correctly route to the selected endpoint.
    ///
    /// # Arguments
    /// * `uri` - The input URI (may be full URI with endpoint prefix, or relative path)
    /// * `target_endpoint` - The endpoint to rewrite the URI for
    ///
    /// # Returns
    /// * If URI matches an endpoint prefix: new URI with target endpoint's prefix
    /// * If URI is relative or doesn't match: returns the original URI unchanged
    ///
    /// # Examples
    /// ```ignore
    /// // Endpoints: ["file:///tmp/ep1/", "file:///tmp/ep2/"]
    /// // URI "file:///tmp/ep1/data/obj.dat" targeting ep2 → "file:///tmp/ep2/data/obj.dat"
    /// // URI "data/obj.dat" (relative) targeting ep1 → "file:///tmp/ep1/data/obj.dat"
    /// // URI "s3://other/path" → "s3://other/path" (unchanged, no match)
    /// ```
    fn rewrite_uri_for_endpoint(&self, uri: &str, target_endpoint: &EndpointInfo) -> String {
        // v0.9.31: Handle relative paths (no scheme like "file://" or "s3://")
        // If the URI doesn't contain "://", treat it as a relative path
        // and prepend the target endpoint's URI
        if !uri.contains("://") {
            // Relative path - combine with target endpoint. A relative path
            // is anchored at the endpoint, so its leading '/' (if any) is not
            // part of the key; strip it on BOTH branches of the join so the
            // result never carries an accidental '//' (issue #172 audit).
            let path = uri.trim_start_matches('/');
            return join_endpoint_path(&target_endpoint.uri, path);
        }

        // Check if URI matches any configured endpoint prefix
        for prefix in &self.endpoint_prefixes {
            if uri.starts_with(prefix) {
                // Extract path component after the prefix
                let path = &uri[prefix.len()..];

                // Construct new URI with target endpoint's prefix. `path` is
                // the remainder after the matched prefix and is kept verbatim
                // (a key that itself starts with '/' must survive the rewrite).
                return join_endpoint_path(&target_endpoint.uri, path);
            }

            // Also check without trailing slash (e.g., "file:///tmp/ep1" matches "file:///tmp/ep1/data")
            let prefix_no_slash = prefix.trim_end_matches('/');
            if uri.starts_with(prefix_no_slash) && uri[prefix_no_slash.len()..].starts_with('/') {
                let path = &uri[prefix_no_slash.len() + 1..]; // Skip the '/'
                return join_endpoint_path(&target_endpoint.uri, path);
            }
        }

        // No match - return URI unchanged (backward compatible)
        uri.to_string()
    }

    /// Bounds-checked accessor for explicit per-endpoint pinning (issue #162).
    /// Unlike `select_endpoint`, this never consults or advances load-balancer
    /// state -- the caller names the endpoint directly.
    fn endpoint_at(&self, index: usize) -> Result<&EndpointInfo> {
        self.endpoints.get(index).ok_or_else(|| {
            anyhow!(
                "endpoint index {index} out of range: {} endpoint(s) configured",
                self.endpoints.len()
            )
        })
    }

    /// Select the next endpoint to use based on load balancing strategy.
    ///
    /// Every call advances shared load-balancer state (the round-robin counter, or
    /// the least-connections snapshot) independently of any previous call -- there is
    /// no per-key affinity. Two calls for the *same* URI can land on two *different*
    /// endpoints. See the "Replication assumption" section on [`MultiEndpointStore`]
    /// for why this is safe only when endpoints are true replicas.
    fn select_endpoint(&self) -> &EndpointInfo {
        match self.strategy {
            LoadBalanceStrategy::RoundRobin => {
                let idx = self.next_index.fetch_add(1, Ordering::Relaxed);
                &self.endpoints[idx % self.endpoints.len()]
            }
            LoadBalanceStrategy::LeastConnections => {
                // Find endpoint with minimum active requests
                self.endpoints
                    .iter()
                    .min_by_key(|e| e.stats.active_requests.load(Ordering::Acquire))
                    .expect("endpoints list is non-empty")
            }
        }
    }

    /// Create a multi-endpoint store from the `S3_ENDPOINT_URIS` environment variable.
    ///
    /// The variable must contain a comma-separated list of storage URIs.
    /// The list is subject to the same validation as [`MultiEndpointStore::new`]:
    /// - At least 1 URI required
    /// - At most [`crate::constants::MAX_ENDPOINTS`] URIs allowed
    /// - All URIs must use the same scheme
    ///
    /// # Errors
    /// Returns an error if the variable is unset, empty, contains more than
    /// `MAX_ENDPOINTS` entries, or contains URIs with mixed schemes.
    ///
    /// # Examples
    /// ```no_run
    /// use s3dlio::multi_endpoint::{MultiEndpointStore, LoadBalanceStrategy};
    /// // S3_ENDPOINT_URIS="s3://host1:9000/bucket/,s3://host2:9000/bucket/"
    /// let store = MultiEndpointStore::from_env(LoadBalanceStrategy::RoundRobin, None).unwrap();
    /// ```
    pub fn from_env(
        strategy: LoadBalanceStrategy,
        default_thread_count: Option<usize>,
    ) -> Result<Self> {
        crate::dotenv::apply();
        let raw = std::env::var("S3_ENDPOINT_URIS")
            .map_err(|_| anyhow!("S3_ENDPOINT_URIS environment variable is not set"))?;
        let uris =
            crate::uri_utils::parse_uri_list(&raw).context("Failed to parse S3_ENDPOINT_URIS")?;
        Self::new(uris, strategy, default_thread_count)
    }

    /// Get statistics for all endpoints.
    pub fn get_all_stats(&self) -> Vec<(String, EndpointStatsSnapshot)> {
        self.endpoints
            .iter()
            .map(|e| (e.uri.clone(), e.stats.snapshot()))
            .collect()
    }

    /// Get total aggregated statistics across all endpoints.
    pub fn get_total_stats(&self) -> EndpointStatsSnapshot {
        let mut total = EndpointStatsSnapshot {
            total_requests: 0,
            bytes_read: 0,
            bytes_written: 0,
            error_count: 0,
            active_requests: 0,
        };

        for endpoint in &self.endpoints {
            let stats = endpoint.stats.snapshot();
            total.total_requests += stats.total_requests;
            total.bytes_read += stats.bytes_read;
            total.bytes_written += stats.bytes_written;
            total.error_count += stats.error_count;
            total.active_requests += stats.active_requests;
        }

        total
    }

    /// Get endpoint configuration details (URIs, thread counts, process affinity).
    pub fn get_endpoint_configs(&self) -> Vec<(String, usize, Option<usize>)> {
        self.endpoints
            .iter()
            .map(|e| (e.uri.clone(), e.thread_count, e.process_affinity))
            .collect()
    }

    /// Returns the endpoint URL of the underlying S3 store for each configured endpoint.
    ///
    /// Returns `Some(url)` for endpoints where a dedicated per-endpoint S3 client was
    /// created (i.e., URIs with explicit `host:port` like `s3://10.9.0.17:9000/bucket/`),
    /// or `None` for global-client paths and non-S3 backends.
    ///
    /// Primarily useful for verifying per-endpoint isolation in tests.
    pub fn get_store_endpoint_urls(&self) -> Vec<Option<String>> {
        self.endpoints
            .iter()
            .map(|e| e.store_endpoint_url.clone())
            .collect()
    }

    /// Get the current load balancing strategy.
    pub fn strategy(&self) -> LoadBalanceStrategy {
        self.strategy
    }

    /// Get the number of configured endpoints.
    pub fn endpoint_count(&self) -> usize {
        self.endpoints.len()
    }

    /// List objects from ALL endpoints and merge results.
    ///
    /// This is useful when objects are distributed across endpoints (e.g., round-robin writes)
    /// and you need to discover all objects for reading. The standard `list()` method only
    /// queries one endpoint (via load balancing), but this method queries all endpoints
    /// in parallel and deduplicates results.
    ///
    /// # Arguments
    /// * `prefix` - The URI prefix to list (can be relative path or full URI)
    /// * `recursive` - Whether to list recursively
    ///
    /// # Returns
    /// A merged, deduplicated list of URIs from all endpoints. URIs are returned in their
    /// original form as reported by each endpoint's store.
    pub async fn list_all_endpoints(&self, prefix: &str, recursive: bool) -> Result<Vec<String>> {
        crate::s3_logger::scope_call_logger(self.logger.clone(), async move {
            use futures::future::join_all;
            use std::collections::HashSet;

            // Query all endpoints in parallel
            let futures: Vec<_> = self
                .endpoints
                .iter()
                .map(|endpoint| {
                    let effective_prefix = self.rewrite_uri_for_endpoint(prefix, endpoint);
                    async move {
                        endpoint
                            .stats
                            .total_requests
                            .fetch_add(1, Ordering::Relaxed);
                        endpoint
                            .stats
                            .active_requests
                            .fetch_add(1, Ordering::AcqRel);

                        let result = endpoint.store.list(&effective_prefix, recursive).await;

                        endpoint
                            .stats
                            .active_requests
                            .fetch_sub(1, Ordering::AcqRel);

                        if result.is_err() {
                            endpoint.stats.error_count.fetch_add(1, Ordering::Relaxed);
                        }

                        result
                    }
                })
                .collect();

            let results = join_all(futures).await;

            // Merge and deduplicate results
            // For relative paths, each endpoint returns URIs with its own prefix.
            // We return them as-is since callers may need the full URIs.
            let mut all_uris: HashSet<String> = HashSet::new();
            for result in results {
                match result {
                    Ok(uris) => {
                        all_uris.extend(uris);
                    }
                    Err(e) => {
                        // Log but continue - some endpoints might fail while others succeed
                        tracing::warn!("Failed to list from one endpoint: {}", e);
                    }
                }
            }

            let mut uris: Vec<String> = all_uris.into_iter().collect();
            uris.sort(); // Consistent ordering
            Ok(uris)
        })
        .await
    }

    /// Get an object from a specific configured endpoint, bypassing load balancing
    /// entirely. See the "Replication assumption" section on [`MultiEndpointStore`]
    /// and issue #162 -- this is the native equivalent of the external per-rank
    /// endpoint pinning a sharding-style caller would otherwise have to build itself.
    ///
    /// # Errors
    /// Returns an error if `index >= self.endpoint_count()`.
    pub async fn get_from_endpoint(&self, index: usize, uri: &str) -> Result<Bytes> {
        crate::s3_logger::scope_call_logger(self.logger.clone(), async move {
            let endpoint = self.endpoint_at(index)?;
            let effective_uri = self.rewrite_uri_for_endpoint(uri, endpoint);
            endpoint
                .stats
                .total_requests
                .fetch_add(1, Ordering::Relaxed);
            endpoint
                .stats
                .active_requests
                .fetch_add(1, Ordering::AcqRel);

            let result = endpoint.store.get(&effective_uri).await;

            endpoint
                .stats
                .active_requests
                .fetch_sub(1, Ordering::AcqRel);

            match &result {
                Ok(data) => {
                    endpoint
                        .stats
                        .bytes_read
                        .fetch_add(data.len() as u64, Ordering::Relaxed);
                }
                Err(_) => {
                    endpoint.stats.error_count.fetch_add(1, Ordering::Relaxed);
                }
            }

            result
        })
        .await
    }

    /// Put an object to a specific configured endpoint, bypassing load balancing
    /// entirely. See [`MultiEndpointStore::get_from_endpoint`] and issue #162.
    ///
    /// # Errors
    /// Returns an error if `index >= self.endpoint_count()`.
    pub async fn put_to_endpoint(&self, index: usize, uri: &str, data: Bytes) -> Result<()> {
        crate::s3_logger::scope_call_logger(self.logger.clone(), async move {
            let endpoint = self.endpoint_at(index)?;
            let effective_uri = self.rewrite_uri_for_endpoint(uri, endpoint);
            let len = data.len() as u64;
            endpoint
                .stats
                .total_requests
                .fetch_add(1, Ordering::Relaxed);
            endpoint
                .stats
                .active_requests
                .fetch_add(1, Ordering::AcqRel);

            let result = endpoint.store.put(&effective_uri, data).await;

            endpoint
                .stats
                .active_requests
                .fetch_sub(1, Ordering::AcqRel);

            match &result {
                Ok(()) => {
                    endpoint
                        .stats
                        .bytes_written
                        .fetch_add(len, Ordering::Relaxed);
                }
                Err(_) => {
                    endpoint.stats.error_count.fetch_add(1, Ordering::Relaxed);
                }
            }

            result
        })
        .await
    }

    /// Delete an object from a specific configured endpoint, bypassing load
    /// balancing entirely. See [`MultiEndpointStore::get_from_endpoint`] and issue
    /// #162.
    ///
    /// # Errors
    /// Returns an error if `index >= self.endpoint_count()`.
    pub async fn delete_from_endpoint(&self, index: usize, uri: &str) -> Result<()> {
        crate::s3_logger::scope_call_logger(self.logger.clone(), async move {
            let endpoint = self.endpoint_at(index)?;
            let effective_uri = self.rewrite_uri_for_endpoint(uri, endpoint);
            endpoint
                .stats
                .total_requests
                .fetch_add(1, Ordering::Relaxed);
            endpoint
                .stats
                .active_requests
                .fetch_add(1, Ordering::AcqRel);

            let result = endpoint.store.delete(&effective_uri).await;

            endpoint
                .stats
                .active_requests
                .fetch_sub(1, Ordering::AcqRel);

            if result.is_err() {
                endpoint.stats.error_count.fetch_add(1, Ordering::Relaxed);
            }

            result
        })
        .await
    }

    /// Put the same object to every configured endpoint (fan-out write), for
    /// true-replication callers who want a guaranteed-consistent write instead of
    /// relying on independent round-robin calls to eventually cover every endpoint.
    /// Mirrors [`MultiEndpointStore::list_all_endpoints`] for the write side.
    ///
    /// # Errors
    /// Returns an error if the write failed on **any** endpoint (partial failure is
    /// possible -- some endpoints may have received the write before a later one
    /// failed; this is not transactional).
    pub async fn put_all_endpoints(&self, uri: &str, data: Bytes) -> Result<()> {
        crate::s3_logger::scope_call_logger(self.logger.clone(), async move {
            use futures::future::join_all;

            let futures: Vec<_> = self
                .endpoints
                .iter()
                .map(|endpoint| {
                    let effective_uri = self.rewrite_uri_for_endpoint(uri, endpoint);
                    let data = data.clone();
                    let len = data.len() as u64;
                    async move {
                        endpoint
                            .stats
                            .total_requests
                            .fetch_add(1, Ordering::Relaxed);
                        endpoint
                            .stats
                            .active_requests
                            .fetch_add(1, Ordering::AcqRel);

                        let result = endpoint.store.put(&effective_uri, data).await;

                        endpoint
                            .stats
                            .active_requests
                            .fetch_sub(1, Ordering::AcqRel);

                        match &result {
                            Ok(()) => {
                                endpoint
                                    .stats
                                    .bytes_written
                                    .fetch_add(len, Ordering::Relaxed);
                            }
                            Err(_) => {
                                endpoint.stats.error_count.fetch_add(1, Ordering::Relaxed);
                            }
                        }

                        result
                    }
                })
                .collect();

            for result in join_all(futures).await {
                result?;
            }
            Ok(())
        })
        .await
    }
}

#[async_trait]
impl ObjectStore for MultiEndpointStore {
    async fn get(&self, uri: &str) -> Result<Bytes> {
        crate::s3_logger::scope_call_logger(self.logger.clone(), async move {
            let endpoint = self.select_endpoint();
            let effective_uri = self.rewrite_uri_for_endpoint(uri, endpoint);
            endpoint
                .stats
                .total_requests
                .fetch_add(1, Ordering::Relaxed);
            endpoint
                .stats
                .active_requests
                .fetch_add(1, Ordering::AcqRel);

            let result = endpoint.store.get(&effective_uri).await;

            endpoint
                .stats
                .active_requests
                .fetch_sub(1, Ordering::AcqRel);

            match &result {
                Ok(data) => {
                    endpoint
                        .stats
                        .bytes_read
                        .fetch_add(data.len() as u64, Ordering::Relaxed);
                }
                Err(_) => {
                    endpoint.stats.error_count.fetch_add(1, Ordering::Relaxed);
                }
            }

            result
        })
        .await
    }

    async fn get_range(&self, uri: &str, offset: u64, length: Option<u64>) -> Result<Bytes> {
        crate::s3_logger::scope_call_logger(self.logger.clone(), async move {
            let endpoint = self.select_endpoint();
            let effective_uri = self.rewrite_uri_for_endpoint(uri, endpoint);
            endpoint
                .stats
                .total_requests
                .fetch_add(1, Ordering::Relaxed);
            endpoint
                .stats
                .active_requests
                .fetch_add(1, Ordering::AcqRel);

            let result = endpoint
                .store
                .get_range(&effective_uri, offset, length)
                .await;

            endpoint
                .stats
                .active_requests
                .fetch_sub(1, Ordering::AcqRel);

            match &result {
                Ok(data) => {
                    endpoint
                        .stats
                        .bytes_read
                        .fetch_add(data.len() as u64, Ordering::Relaxed);
                }
                Err(_) => {
                    endpoint.stats.error_count.fetch_add(1, Ordering::Relaxed);
                }
            }

            result
        })
        .await
    }

    async fn get_optimized(&self, uri: &str) -> Result<Bytes> {
        crate::s3_logger::scope_call_logger(self.logger.clone(), async move {
            let endpoint = self.select_endpoint();
            let effective_uri = self.rewrite_uri_for_endpoint(uri, endpoint);
            endpoint
                .stats
                .total_requests
                .fetch_add(1, Ordering::Relaxed);
            endpoint
                .stats
                .active_requests
                .fetch_add(1, Ordering::AcqRel);

            let result = endpoint.store.get_optimized(&effective_uri).await;

            endpoint
                .stats
                .active_requests
                .fetch_sub(1, Ordering::AcqRel);

            match &result {
                Ok(data) => {
                    endpoint
                        .stats
                        .bytes_read
                        .fetch_add(data.len() as u64, Ordering::Relaxed);
                }
                Err(_) => {
                    endpoint.stats.error_count.fetch_add(1, Ordering::Relaxed);
                }
            }

            result
        })
        .await
    }

    async fn get_range_optimized(
        &self,
        uri: &str,
        offset: u64,
        length: Option<u64>,
        chunk_size: Option<usize>,
        max_concurrency: Option<usize>,
    ) -> Result<Bytes> {
        crate::s3_logger::scope_call_logger(self.logger.clone(), async move {
            let endpoint = self.select_endpoint();
            let effective_uri = self.rewrite_uri_for_endpoint(uri, endpoint);
            endpoint
                .stats
                .total_requests
                .fetch_add(1, Ordering::Relaxed);
            endpoint
                .stats
                .active_requests
                .fetch_add(1, Ordering::AcqRel);

            let result = endpoint
                .store
                .get_range_optimized(&effective_uri, offset, length, chunk_size, max_concurrency)
                .await;

            endpoint
                .stats
                .active_requests
                .fetch_sub(1, Ordering::AcqRel);

            match &result {
                Ok(data) => {
                    endpoint
                        .stats
                        .bytes_read
                        .fetch_add(data.len() as u64, Ordering::Relaxed);
                }
                Err(_) => {
                    endpoint.stats.error_count.fetch_add(1, Ordering::Relaxed);
                }
            }

            result
        })
        .await
    }

    async fn put(&self, uri: &str, data: Bytes) -> Result<()> {
        self.put_with_report(uri, data).await.map(drop)
    }

    async fn put_with_report(&self, uri: &str, data: Bytes) -> Result<TransferReport> {
        crate::s3_logger::scope_call_logger(self.logger.clone(), async move {
            let endpoint = self.select_endpoint();
            let effective_uri = self.rewrite_uri_for_endpoint(uri, endpoint);
            endpoint
                .stats
                .total_requests
                .fetch_add(1, Ordering::Relaxed);
            endpoint
                .stats
                .active_requests
                .fetch_add(1, Ordering::AcqRel);

            let data_len = data.len() as u64;
            // Bytes is zero-copy (reference counted, can be cloned cheaply)
            let result = endpoint.store.put_with_report(&effective_uri, data).await;

            endpoint
                .stats
                .active_requests
                .fetch_sub(1, Ordering::AcqRel);

            match &result {
                Ok(_) => {
                    endpoint
                        .stats
                        .bytes_written
                        .fetch_add(data_len, Ordering::Relaxed);
                }
                Err(_) => {
                    endpoint.stats.error_count.fetch_add(1, Ordering::Relaxed);
                }
            }

            result
        })
        .await
    }

    async fn delete(&self, uri: &str) -> Result<()> {
        crate::s3_logger::scope_call_logger(self.logger.clone(), async move {
            let endpoint = self.select_endpoint();
            let effective_uri = self.rewrite_uri_for_endpoint(uri, endpoint);
            endpoint
                .stats
                .total_requests
                .fetch_add(1, Ordering::Relaxed);
            endpoint
                .stats
                .active_requests
                .fetch_add(1, Ordering::AcqRel);

            let result = endpoint.store.delete(&effective_uri).await;

            endpoint
                .stats
                .active_requests
                .fetch_sub(1, Ordering::AcqRel);

            if result.is_err() {
                endpoint.stats.error_count.fetch_add(1, Ordering::Relaxed);
            }

            result
        })
        .await
    }

    async fn delete_batch(&self, uris: &[String]) -> Result<()> {
        crate::s3_logger::scope_call_logger(self.logger.clone(), async move {
            let endpoint = self.select_endpoint();
            // Rewrite all URIs in the batch
            let effective_uris: Vec<String> = uris
                .iter()
                .map(|u| self.rewrite_uri_for_endpoint(u, endpoint))
                .collect();
            endpoint
                .stats
                .total_requests
                .fetch_add(uris.len() as u64, Ordering::Relaxed);
            endpoint
                .stats
                .active_requests
                .fetch_add(1, Ordering::AcqRel);

            let result = endpoint.store.delete_batch(&effective_uris).await;

            endpoint
                .stats
                .active_requests
                .fetch_sub(1, Ordering::AcqRel);

            if result.is_err() {
                endpoint.stats.error_count.fetch_add(1, Ordering::Relaxed);
            }

            result
        })
        .await
    }

    async fn list(&self, prefix: &str, recursive: bool) -> Result<Vec<String>> {
        crate::s3_logger::scope_call_logger(self.logger.clone(), async move {
            let endpoint = self.select_endpoint();
            let effective_prefix = self.rewrite_uri_for_endpoint(prefix, endpoint);
            endpoint
                .stats
                .total_requests
                .fetch_add(1, Ordering::Relaxed);
            endpoint
                .stats
                .active_requests
                .fetch_add(1, Ordering::AcqRel);

            let result = endpoint.store.list(&effective_prefix, recursive).await;

            endpoint
                .stats
                .active_requests
                .fetch_sub(1, Ordering::AcqRel);

            if result.is_err() {
                endpoint.stats.error_count.fetch_add(1, Ordering::Relaxed);
            }

            result
        })
        .await
    }

    fn list_stream<'a>(
        &'a self,
        uri_prefix: &'a str,
        recursive: bool,
    ) -> std::pin::Pin<Box<dyn futures::stream::Stream<Item = Result<String>> + Send + 'a>> {
        // Use the same pattern as FileSystemObjectStore: delegate to our list() method
        // which already handles URI rewriting correctly. This avoids lifetime issues
        // with the rewritten URI string.
        Box::pin(async_stream::stream! {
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
        crate::s3_logger::scope_call_logger(self.logger.clone(), async move {
            let endpoint = self.select_endpoint();
            let effective_uri = self.rewrite_uri_for_endpoint(uri, endpoint);
            endpoint
                .stats
                .total_requests
                .fetch_add(1, Ordering::Relaxed);
            endpoint
                .stats
                .active_requests
                .fetch_add(1, Ordering::AcqRel);

            let result = endpoint.store.stat(&effective_uri).await;

            endpoint
                .stats
                .active_requests
                .fetch_sub(1, Ordering::AcqRel);

            if result.is_err() {
                endpoint.stats.error_count.fetch_add(1, Ordering::Relaxed);
            }

            result
        })
        .await
    }

    async fn put_multipart(&self, uri: &str, data: Bytes, part_size: Option<usize>) -> Result<()> {
        crate::s3_logger::scope_call_logger(self.logger.clone(), async move {
            let endpoint = self.select_endpoint();
            let effective_uri = self.rewrite_uri_for_endpoint(uri, endpoint);
            endpoint
                .stats
                .total_requests
                .fetch_add(1, Ordering::Relaxed);
            endpoint
                .stats
                .active_requests
                .fetch_add(1, Ordering::AcqRel);

            let data_len = data.len() as u64;
            // Bytes is zero-copy (reference counted, can be cloned cheaply)
            let result = endpoint
                .store
                .put_multipart(&effective_uri, data, part_size)
                .await;

            endpoint
                .stats
                .active_requests
                .fetch_sub(1, Ordering::AcqRel);

            match &result {
                Ok(_) => {
                    endpoint
                        .stats
                        .bytes_written
                        .fetch_add(data_len, Ordering::Relaxed);
                }
                Err(_) => {
                    endpoint.stats.error_count.fetch_add(1, Ordering::Relaxed);
                }
            }

            result
        })
        .await
    }

    async fn delete_prefix(&self, uri_prefix: &str) -> Result<()> {
        crate::s3_logger::scope_call_logger(self.logger.clone(), async move {
            let endpoint = self.select_endpoint();
            let effective_prefix = self.rewrite_uri_for_endpoint(uri_prefix, endpoint);
            endpoint
                .stats
                .total_requests
                .fetch_add(1, Ordering::Relaxed);
            endpoint
                .stats
                .active_requests
                .fetch_add(1, Ordering::AcqRel);

            let result = endpoint.store.delete_prefix(&effective_prefix).await;

            endpoint
                .stats
                .active_requests
                .fetch_sub(1, Ordering::AcqRel);

            if result.is_err() {
                endpoint.stats.error_count.fetch_add(1, Ordering::Relaxed);
            }

            result
        })
        .await
    }

    async fn create_container(&self, name: &str) -> Result<()> {
        crate::s3_logger::scope_call_logger(self.logger.clone(), async move {
            // Container names are typically not full URIs, pass through unchanged
            let endpoint = self.select_endpoint();
            endpoint
                .stats
                .total_requests
                .fetch_add(1, Ordering::Relaxed);
            endpoint
                .stats
                .active_requests
                .fetch_add(1, Ordering::AcqRel);

            let result = endpoint.store.create_container(name).await;

            endpoint
                .stats
                .active_requests
                .fetch_sub(1, Ordering::AcqRel);

            if result.is_err() {
                endpoint.stats.error_count.fetch_add(1, Ordering::Relaxed);
            }

            result
        })
        .await
    }

    async fn delete_container(&self, name: &str) -> Result<()> {
        crate::s3_logger::scope_call_logger(self.logger.clone(), async move {
            // Container names are typically not full URIs, pass through unchanged
            let endpoint = self.select_endpoint();
            endpoint
                .stats
                .total_requests
                .fetch_add(1, Ordering::Relaxed);
            endpoint
                .stats
                .active_requests
                .fetch_add(1, Ordering::AcqRel);

            let result = endpoint.store.delete_container(name).await;

            endpoint
                .stats
                .active_requests
                .fetch_sub(1, Ordering::AcqRel);

            if result.is_err() {
                endpoint.stats.error_count.fetch_add(1, Ordering::Relaxed);
            }

            result
        })
        .await
    }

    async fn get_writer(&self, uri: &str) -> Result<Box<dyn crate::object_store::ObjectWriter>> {
        crate::s3_logger::scope_call_logger(self.logger.clone(), async move {
            let endpoint = self.select_endpoint();
            let effective_uri = self.rewrite_uri_for_endpoint(uri, endpoint);
            endpoint
                .stats
                .total_requests
                .fetch_add(1, Ordering::Relaxed);

            let result = endpoint.store.get_writer(&effective_uri).await;

            if result.is_err() {
                endpoint.stats.error_count.fetch_add(1, Ordering::Relaxed);
            }

            result
        })
        .await
    }

    async fn mkdir(&self, uri: &str) -> Result<()> {
        crate::s3_logger::scope_call_logger(self.logger.clone(), async move {
            let endpoint = self.select_endpoint();
            let effective_uri = self.rewrite_uri_for_endpoint(uri, endpoint);
            endpoint
                .stats
                .total_requests
                .fetch_add(1, Ordering::Relaxed);
            endpoint
                .stats
                .active_requests
                .fetch_add(1, Ordering::AcqRel);

            let result = endpoint.store.mkdir(&effective_uri).await;

            endpoint
                .stats
                .active_requests
                .fetch_sub(1, Ordering::AcqRel);

            if result.is_err() {
                endpoint.stats.error_count.fetch_add(1, Ordering::Relaxed);
            }

            result
        })
        .await
    }

    async fn rmdir(&self, uri: &str, recursive: bool) -> Result<()> {
        crate::s3_logger::scope_call_logger(self.logger.clone(), async move {
            let endpoint = self.select_endpoint();
            let effective_uri = self.rewrite_uri_for_endpoint(uri, endpoint);
            endpoint
                .stats
                .total_requests
                .fetch_add(1, Ordering::Relaxed);
            endpoint
                .stats
                .active_requests
                .fetch_add(1, Ordering::AcqRel);

            let result = endpoint.store.rmdir(&effective_uri, recursive).await;

            endpoint
                .stats
                .active_requests
                .fetch_sub(1, Ordering::AcqRel);

            if result.is_err() {
                endpoint.stats.error_count.fetch_add(1, Ordering::Relaxed);
            }

            result
        })
        .await
    }
}

/// Join an endpoint URI and a path with exactly one '/' between them,
/// whether or not the endpoint was configured with a trailing '/'
/// (`EndpointInfo::uri` keeps the endpoint exactly as configured). `path` is
/// appended verbatim: callers decide whether a leading '/' is part of it.
fn join_endpoint_path(endpoint_uri: &str, path: &str) -> String {
    if endpoint_uri.ends_with('/') {
        format!("{endpoint_uri}{path}")
    } else {
        format!("{endpoint_uri}/{path}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn test_endpoint_config_builders() {
        let cfg1 = EndpointConfig::new("s3://host/bucket/");
        assert_eq!(cfg1.uri, "s3://host/bucket/");
        assert_eq!(cfg1.thread_count, None);
        assert_eq!(cfg1.process_affinity, None);

        let cfg2 = EndpointConfig::with_threads("s3://host/bucket/", 32);
        assert_eq!(cfg2.thread_count, Some(32));

        let cfg3 = EndpointConfig::with_process_affinity("s3://host/bucket/", 2);
        assert_eq!(cfg3.process_affinity, Some(2));
    }

    #[test]
    fn test_multi_endpoint_config_builders() {
        let uris = vec![
            "file:///tmp/test1/".to_string(),
            "file:///tmp/test2/".to_string(),
        ];

        let cfg1 = MultiEndpointStoreConfig::from_uris(uris.clone());
        assert_eq!(cfg1.endpoints.len(), 2);
        assert_eq!(cfg1.strategy, LoadBalanceStrategy::RoundRobin);

        let cfg2 =
            MultiEndpointStoreConfig::with_strategy(uris, LoadBalanceStrategy::LeastConnections);
        assert_eq!(cfg2.strategy, LoadBalanceStrategy::LeastConnections);
    }

    #[test]
    fn test_endpoint_stats() {
        let stats = EndpointStats::new();

        stats.total_requests.fetch_add(100, Ordering::Relaxed);
        stats.bytes_read.fetch_add(1024, Ordering::Relaxed);
        stats.active_requests.fetch_add(5, Ordering::Relaxed);

        let snapshot = stats.snapshot();
        assert_eq!(snapshot.total_requests, 100);
        assert_eq!(snapshot.bytes_read, 1024);
        assert_eq!(snapshot.active_requests, 5);
    }

    #[test]
    fn test_multi_endpoint_store_creation() {
        // Create temporary directories for file:// endpoints
        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();
        let tmp3 = TempDir::new().unwrap();

        let uris = vec![
            format!("file://{}/", tmp1.path().display()),
            format!("file://{}/", tmp2.path().display()),
            format!("file://{}/", tmp3.path().display()),
        ];

        let store =
            MultiEndpointStore::new(uris.clone(), LoadBalanceStrategy::RoundRobin, None).unwrap();

        assert_eq!(store.endpoint_count(), 3);
        assert_eq!(store.strategy(), LoadBalanceStrategy::RoundRobin);
    }

    #[test]
    fn test_multi_endpoint_store_with_config() {
        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();

        let config = MultiEndpointStoreConfig {
            endpoints: vec![
                EndpointConfig {
                    uri: format!("file://{}/", tmp1.path().display()),
                    thread_count: Some(16),
                    process_affinity: Some(0),
                },
                EndpointConfig {
                    uri: format!("file://{}/", tmp2.path().display()),
                    thread_count: Some(8),
                    process_affinity: Some(1),
                },
            ],
            strategy: LoadBalanceStrategy::LeastConnections,
            default_thread_count: Some(12),
        };

        let store = MultiEndpointStore::from_config(config).unwrap();

        assert_eq!(store.endpoint_count(), 2);
        assert_eq!(store.strategy(), LoadBalanceStrategy::LeastConnections);

        let configs = store.get_endpoint_configs();
        assert_eq!(configs.len(), 2);
        assert_eq!(configs[0].1, 16); // First endpoint: 16 threads
        assert_eq!(configs[1].1, 8); // Second endpoint: 8 threads
        assert_eq!(configs[0].2, Some(0)); // Process affinity
        assert_eq!(configs[1].2, Some(1));
    }

    #[test]
    fn test_mixed_schemes_error() {
        let tmp1 = TempDir::new().unwrap();

        let uris = vec![
            format!("file://{}/", tmp1.path().display()),
            "s3://bucket/prefix/".to_string(), // Different scheme!
        ];

        let result = MultiEndpointStore::new(uris, LoadBalanceStrategy::RoundRobin, None);
        assert!(result.is_err());
        let err_msg = format!("{}", result.err().unwrap());
        assert!(err_msg.contains("same URI scheme"));
    }

    #[test]
    fn test_empty_endpoints_error() {
        let result = MultiEndpointStore::new(vec![], LoadBalanceStrategy::RoundRobin, None);
        assert!(result.is_err());
        let err_msg = format!("{}", result.err().unwrap());
        assert!(err_msg.contains("at least one endpoint"));
    }

    #[tokio::test]
    async fn test_round_robin_load_balancing() {
        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();
        let tmp3 = TempDir::new().unwrap();

        // Create test files in each directory
        let test_data = b"test content";
        fs::write(tmp1.path().join("test.txt"), test_data).unwrap();
        fs::write(tmp2.path().join("test.txt"), test_data).unwrap();
        fs::write(tmp3.path().join("test.txt"), test_data).unwrap();

        let uris = vec![
            format!("file://{}/", tmp1.path().display()),
            format!("file://{}/", tmp2.path().display()),
            format!("file://{}/", tmp3.path().display()),
        ];

        let store =
            MultiEndpointStore::new(uris.clone(), LoadBalanceStrategy::RoundRobin, None).unwrap();

        // Perform multiple operations and verify they're distributed
        for _ in 0..9 {
            let uri = format!("file://{}/test.txt", tmp1.path().display());
            let _ = store.get(&uri).await;
        }

        let stats = store.get_all_stats();
        assert_eq!(stats.len(), 3);

        // With round-robin, each endpoint should get 3 requests
        for (_, stat) in &stats {
            assert_eq!(stat.total_requests, 3);
        }
    }

    #[tokio::test]
    async fn test_least_connections_load_balancing() {
        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();

        let test_data = b"test content";
        fs::write(tmp1.path().join("test.txt"), test_data).unwrap();
        fs::write(tmp2.path().join("test.txt"), test_data).unwrap();

        let uris = vec![
            format!("file://{}/", tmp1.path().display()),
            format!("file://{}/", tmp2.path().display()),
        ];

        let store =
            MultiEndpointStore::new(uris.clone(), LoadBalanceStrategy::LeastConnections, None)
                .unwrap();

        // Perform operations
        for _ in 0..10 {
            let uri = format!("file://{}/test.txt", tmp1.path().display());
            let _ = store.get(&uri).await;
        }

        let stats = store.get_all_stats();
        assert_eq!(stats.len(), 2);

        // Verify requests were distributed (not necessarily evenly due to timing)
        let total: u64 = stats.iter().map(|(_, s)| s.total_requests).sum();
        assert_eq!(total, 10);
    }

    #[tokio::test]
    async fn test_put_get_operations() {
        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();

        let uris = vec![
            format!("file://{}/", tmp1.path().display()),
            format!("file://{}/", tmp2.path().display()),
        ];

        let store =
            MultiEndpointStore::new(uris.clone(), LoadBalanceStrategy::RoundRobin, None).unwrap();

        // Put data using a relative path (not matching any endpoint prefix)
        // This simulates the real use case where the underlying store resolves paths
        // For this test, we write directly to tmp1 and read back
        let test_data = bytes::Bytes::from_static(b"Hello, multi-endpoint world!");

        // Write file directly to ensure it exists for the read test
        fs::write(tmp1.path().join("output.txt"), &test_data[..]).unwrap();
        fs::write(tmp2.path().join("output.txt"), &test_data[..]).unwrap();

        // Now read using full URI - with round-robin, it will pick one endpoint
        // and rewrite the URI appropriately. Since both endpoints have the file,
        // the read should succeed regardless of which endpoint is selected.
        let uri = format!("file://{}/output.txt", tmp1.path().display());
        let retrieved = store.get(&uri).await.unwrap();
        assert_eq!(&retrieved[..], test_data);

        // Check stats
        let stats = store.get_total_stats();
        assert!(stats.total_requests >= 1); // At least the get
        assert!(stats.bytes_read >= test_data.len() as u64);
    }

    #[tokio::test]
    async fn test_list_operations() {
        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();

        // Create the same files in both endpoints to simulate shared storage
        // In real multi-endpoint scenarios, all endpoints see the same data
        for tmp in [&tmp1, &tmp2] {
            fs::write(tmp.path().join("file1.txt"), b"content1").unwrap();
            fs::write(tmp.path().join("file2.txt"), b"content2").unwrap();
            fs::create_dir(tmp.path().join("subdir")).unwrap();
            fs::write(tmp.path().join("subdir/file3.txt"), b"content3").unwrap();
        }

        let uris = vec![
            format!("file://{}/", tmp1.path().display()),
            format!("file://{}/", tmp2.path().display()),
        ];

        let store =
            MultiEndpointStore::new(uris.clone(), LoadBalanceStrategy::RoundRobin, None).unwrap();

        // List non-recursive - URI will be rewritten to selected endpoint
        let prefix = format!("file://{}/", tmp1.path().display());
        let files = store.list(&prefix, false).await.unwrap();
        assert!(
            files.len() >= 2,
            "Expected at least 2 files, got {}",
            files.len()
        );

        // List recursive
        let files_recursive = store.list(&prefix, true).await.unwrap();
        assert!(
            files_recursive.len() >= 3,
            "Expected at least 3 files recursive, got {}",
            files_recursive.len()
        );
    }

    #[tokio::test]
    async fn test_stat_operations() {
        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();

        let test_data = b"test content for stat";
        fs::write(tmp1.path().join("stat_test.txt"), test_data).unwrap();

        let uris = vec![
            format!("file://{}/", tmp1.path().display()),
            format!("file://{}/", tmp2.path().display()),
        ];

        let store =
            MultiEndpointStore::new(uris.clone(), LoadBalanceStrategy::RoundRobin, None).unwrap();

        let uri = format!("file://{}/stat_test.txt", tmp1.path().display());
        let metadata = store.stat(&uri).await.unwrap();

        assert_eq!(metadata.size, test_data.len() as u64);
    }

    #[tokio::test]
    async fn test_delete_operations() {
        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();

        fs::write(tmp1.path().join("delete_me.txt"), b"will be deleted").unwrap();

        let uris = vec![
            format!("file://{}/", tmp1.path().display()),
            format!("file://{}/", tmp2.path().display()),
        ];

        let store =
            MultiEndpointStore::new(uris.clone(), LoadBalanceStrategy::RoundRobin, None).unwrap();

        let uri = format!("file://{}/delete_me.txt", tmp1.path().display());

        // Verify file exists
        assert!(tmp1.path().join("delete_me.txt").exists());

        // Delete it
        store.delete(&uri).await.unwrap();

        // Verify it's gone
        assert!(!tmp1.path().join("delete_me.txt").exists());
    }

    #[tokio::test]
    async fn test_error_counting() {
        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();

        let uris = vec![
            format!("file://{}/", tmp1.path().display()),
            format!("file://{}/", tmp2.path().display()),
        ];

        let store =
            MultiEndpointStore::new(uris.clone(), LoadBalanceStrategy::RoundRobin, None).unwrap();

        // Try to get a non-existent file
        let uri = format!("file://{}/nonexistent.txt", tmp1.path().display());
        let result = store.get(&uri).await;
        assert!(result.is_err());

        // Check that error was counted
        let stats = store.get_all_stats();
        let total_errors: u64 = stats.iter().map(|(_, s)| s.error_count).sum();
        assert!(total_errors > 0);
    }

    #[tokio::test]
    async fn test_get_range_operations() {
        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();

        let test_data = b"0123456789ABCDEFGHIJ";
        fs::write(tmp1.path().join("range_test.txt"), test_data).unwrap();

        let uris = vec![
            format!("file://{}/", tmp1.path().display()),
            format!("file://{}/", tmp2.path().display()),
        ];

        let store =
            MultiEndpointStore::new(uris.clone(), LoadBalanceStrategy::RoundRobin, None).unwrap();

        let uri = format!("file://{}/range_test.txt", tmp1.path().display());

        // Get range [5:10)
        let range_data = store.get_range(&uri, 5, Some(5)).await.unwrap();
        assert_eq!(&range_data[..], b"56789");

        // Check stats tracked the read
        let stats = store.get_total_stats();
        assert!(stats.bytes_read >= 5);
    }

    #[test]
    fn test_default_thread_count() {
        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();

        let config = MultiEndpointStoreConfig {
            endpoints: vec![
                EndpointConfig::new(format!("file://{}/", tmp1.path().display())),
                EndpointConfig::new(format!("file://{}/", tmp2.path().display())),
            ],
            strategy: LoadBalanceStrategy::RoundRobin,
            default_thread_count: Some(24),
        };

        let store = MultiEndpointStore::from_config(config).unwrap();

        let configs = store.get_endpoint_configs();
        // Both should use default thread count
        assert_eq!(configs[0].1, 24);
        assert_eq!(configs[1].1, 24);
    }

    #[test]
    fn test_thread_count_override() {
        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();

        let config = MultiEndpointStoreConfig {
            endpoints: vec![
                EndpointConfig::with_threads(format!("file://{}/", tmp1.path().display()), 64),
                EndpointConfig::new(format!("file://{}/", tmp2.path().display())),
            ],
            strategy: LoadBalanceStrategy::RoundRobin,
            default_thread_count: Some(16),
        };

        let store = MultiEndpointStore::from_config(config).unwrap();

        let configs = store.get_endpoint_configs();
        // First endpoint uses override (64), second uses default (16)
        assert_eq!(configs[0].1, 64);
        assert_eq!(configs[1].1, 16);
    }

    // =========================================================================
    // URI Rewriting Tests (v0.9.31+)
    // =========================================================================

    #[test]
    fn test_uri_rewrite_matching_prefix() {
        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();
        let tmp3 = TempDir::new().unwrap();

        let uris = vec![
            format!("file://{}/", tmp1.path().display()),
            format!("file://{}/", tmp2.path().display()),
            format!("file://{}/", tmp3.path().display()),
        ];

        let store =
            MultiEndpointStore::new(uris.clone(), LoadBalanceStrategy::RoundRobin, None).unwrap();

        // Get endpoint info for testing rewrite
        let endpoint_configs = store.get_endpoint_configs();
        let ep1_uri = &endpoint_configs[0].0;
        let _ep2_uri = &endpoint_configs[1].0; // Kept for documentation

        // URI matching ep1 would be rewritten to target endpoint
        let _input_uri = format!("{}data/test.txt", ep1_uri); // Example for documentation

        // Access endpoint directly for testing (we'll use select_endpoint indirectly)
        // The key test is that rewrite_uri_for_endpoint works correctly

        // Verify prefixes were normalized
        assert_eq!(store.endpoint_prefixes.len(), 3);
        for prefix in &store.endpoint_prefixes {
            assert!(
                prefix.ends_with('/'),
                "Prefix should end with '/': {}",
                prefix
            );
        }
    }

    #[tokio::test]
    async fn test_uri_rewrite_round_robin_distribution() {
        // Create 4 temp directories simulating 4 storage endpoints
        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();
        let tmp3 = TempDir::new().unwrap();
        let tmp4 = TempDir::new().unwrap();

        // Create identical test file in ALL endpoints (simulating shared namespace)
        let test_data = b"Hello from multi-endpoint test!";
        fs::write(tmp1.path().join("shared.txt"), test_data).unwrap();
        fs::write(tmp2.path().join("shared.txt"), test_data).unwrap();
        fs::write(tmp3.path().join("shared.txt"), test_data).unwrap();
        fs::write(tmp4.path().join("shared.txt"), test_data).unwrap();

        let uris = vec![
            format!("file://{}/", tmp1.path().display()),
            format!("file://{}/", tmp2.path().display()),
            format!("file://{}/", tmp3.path().display()),
            format!("file://{}/", tmp4.path().display()),
        ];

        let store =
            MultiEndpointStore::new(uris.clone(), LoadBalanceStrategy::RoundRobin, None).unwrap();

        // Use URI with ep1 prefix - should work regardless of which endpoint handles it
        let uri_with_ep1_prefix = format!("file://{}/shared.txt", tmp1.path().display());

        // Perform 4 GET operations - round-robin should hit all 4 endpoints
        for _ in 0..4 {
            let result = store.get(&uri_with_ep1_prefix).await;
            assert!(result.is_ok(), "GET should succeed: {:?}", result.err());
            assert_eq!(&result.unwrap()[..], test_data);
        }

        // Verify all 4 endpoints received exactly 1 request each
        let stats = store.get_all_stats();
        for (uri, stat) in &stats {
            assert_eq!(
                stat.total_requests, 1,
                "Endpoint {} should have exactly 1 request, got {}",
                uri, stat.total_requests
            );
        }
    }

    #[tokio::test]
    async fn test_uri_rewrite_put_then_get() {
        // Create 2 temp directories
        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();

        let uris = vec![
            format!("file://{}/", tmp1.path().display()),
            format!("file://{}/", tmp2.path().display()),
        ];

        let store =
            MultiEndpointStore::new(uris.clone(), LoadBalanceStrategy::RoundRobin, None).unwrap();

        let test_data = Bytes::from("Test data for PUT");

        // PUT using ep1 prefix - round-robin means it goes to ep1 first
        let put_uri = format!("file://{}/newfile.txt", tmp1.path().display());
        store.put(&put_uri, test_data.clone()).await.unwrap();

        // File should exist in ep1 (where PUT was routed first)
        assert!(tmp1.path().join("newfile.txt").exists());

        // Now PUT again - round-robin means it goes to ep2
        // But we're using ep1's prefix, so it should be rewritten to ep2's path
        store.put(&put_uri, test_data.clone()).await.unwrap();

        // File should now also exist in ep2 (rewritten from ep1 prefix)
        assert!(
            tmp2.path().join("newfile.txt").exists(),
            "File should exist in ep2 due to URI rewriting"
        );
    }

    #[test]
    fn test_uri_rewrite_no_match_passthrough() {
        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();

        let uris = vec![
            format!("file://{}/", tmp1.path().display()),
            format!("file://{}/", tmp2.path().display()),
        ];

        let store =
            MultiEndpointStore::new(uris.clone(), LoadBalanceStrategy::RoundRobin, None).unwrap();

        // A URI that doesn't match any endpoint prefix should pass through unchanged
        let unmatched_uri = "file:///some/other/path/file.txt";

        // We can't easily test the internal rewrite method, but we can verify
        // the behavior: if no prefix matches, the URI is passed unchanged
        // This test documents the expected backward-compatible behavior

        // Verify endpoint_prefixes were constructed correctly
        assert!(store
            .endpoint_prefixes
            .iter()
            .all(|p| p.contains(tmp1.path().to_str().unwrap())
                || p.contains(tmp2.path().to_str().unwrap())));

        // The unmatched URI should NOT match any prefix
        for prefix in &store.endpoint_prefixes {
            assert!(
                !unmatched_uri.starts_with(prefix),
                "Unmatched URI should not match prefix: {}",
                prefix
            );
        }
    }

    #[test]
    fn test_uri_rewrite_without_trailing_slash() {
        // Test that endpoints without trailing slash are handled correctly
        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();

        // URIs without trailing slash
        let uris = vec![
            format!("file://{}", tmp1.path().display()), // No trailing slash
            format!("file://{}", tmp2.path().display()), // No trailing slash
        ];

        let store =
            MultiEndpointStore::new(uris.clone(), LoadBalanceStrategy::RoundRobin, None).unwrap();

        // Prefixes should be normalized with trailing slash
        for prefix in &store.endpoint_prefixes {
            assert!(
                prefix.ends_with('/'),
                "Prefix should be normalized with '/': {}",
                prefix
            );
        }
    }

    #[tokio::test]
    async fn test_uri_rewrite_stat_operation() {
        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();

        // Create test file in both endpoints (shared namespace)
        let test_data = b"Stat test content";
        fs::write(tmp1.path().join("stat_test.txt"), test_data).unwrap();
        fs::write(tmp2.path().join("stat_test.txt"), test_data).unwrap();

        let uris = vec![
            format!("file://{}/", tmp1.path().display()),
            format!("file://{}/", tmp2.path().display()),
        ];

        let store =
            MultiEndpointStore::new(uris.clone(), LoadBalanceStrategy::RoundRobin, None).unwrap();

        // STAT using ep1 prefix
        let stat_uri = format!("file://{}/stat_test.txt", tmp1.path().display());

        // First STAT goes to ep1, second to ep2 (round-robin)
        let meta1 = store.stat(&stat_uri).await.unwrap();
        let meta2 = store.stat(&stat_uri).await.unwrap();

        // Both should return the same size
        assert_eq!(meta1.size, test_data.len() as u64);
        assert_eq!(meta2.size, test_data.len() as u64);

        // Both endpoints should have 1 request each
        let stats = store.get_all_stats();
        assert_eq!(stats[0].1.total_requests, 1);
        assert_eq!(stats[1].1.total_requests, 1);
    }

    #[tokio::test]
    async fn test_uri_rewrite_list_operation() {
        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();

        // Create test files in both endpoints
        fs::create_dir_all(tmp1.path().join("subdir")).unwrap();
        fs::create_dir_all(tmp2.path().join("subdir")).unwrap();
        fs::write(tmp1.path().join("subdir/file1.txt"), b"test1").unwrap();
        fs::write(tmp1.path().join("subdir/file2.txt"), b"test2").unwrap();
        fs::write(tmp2.path().join("subdir/file1.txt"), b"test1").unwrap();
        fs::write(tmp2.path().join("subdir/file2.txt"), b"test2").unwrap();

        let uris = vec![
            format!("file://{}/", tmp1.path().display()),
            format!("file://{}/", tmp2.path().display()),
        ];

        let store =
            MultiEndpointStore::new(uris.clone(), LoadBalanceStrategy::RoundRobin, None).unwrap();

        // LIST using ep1 prefix
        let list_uri = format!("file://{}/subdir/", tmp1.path().display());

        let result = store.list(&list_uri, true).await.unwrap();

        // Should find 2 files
        assert_eq!(result.len(), 2);
    }

    #[tokio::test]
    async fn test_uri_rewrite_delete_operation() {
        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();

        // Create test file in ep2 only
        fs::write(tmp2.path().join("delete_me.txt"), b"to be deleted").unwrap();

        let uris = vec![
            format!("file://{}/", tmp1.path().display()),
            format!("file://{}/", tmp2.path().display()),
        ];

        let store =
            MultiEndpointStore::new(uris.clone(), LoadBalanceStrategy::RoundRobin, None).unwrap();

        // DELETE using ep1 prefix, but round-robin will route to ep1 first (miss),
        // then ep2 on second call
        // First call: uses ep1 URI pattern, routed to ep1 (no file there, should error or no-op)
        // We'll do 2 calls to ensure round-robin hits ep2

        let delete_uri = format!("file://{}/delete_me.txt", tmp1.path().display());

        // First DELETE goes to ep1 (file doesn't exist there)
        let _ = store.delete(&delete_uri).await; // May error, that's OK

        // Second DELETE goes to ep2 (file exists, should succeed after rewrite)
        let result = store.delete(&delete_uri).await;
        assert!(
            result.is_ok(),
            "DELETE to ep2 should succeed after URI rewrite"
        );

        // Verify file was deleted from ep2
        assert!(
            !tmp2.path().join("delete_me.txt").exists(),
            "File should be deleted from ep2"
        );
    }

    // ── Per-endpoint S3 client isolation tests ───────────────────────────────
    //
    // These tests verify the fix for the original bug: before the fix,
    // MultiEndpointStore always used the global S3ObjectStore singleton
    // (store_for_uri → S3ObjectStore::new → client=None) regardless of the
    // endpoint URI, so all endpoints shared one connection pool.
    //
    // After the fix, URIs of the form s3://host:port/bucket/ each get their
    // own per-endpoint client with a distinct connection pool.
    //
    // crate::test_env serializes tests that set AWS credential env vars.

    fn restore_env(key: &str, saved: Option<String>) {
        match saved {
            #[allow(deprecated)]
            Some(v) => std::env::set_var(key, v),
            // Stays set: tests that set it without the lock could lose it.
            None => {}
        }
    }

    /// Plain `s3://bucket/prefix/` URIs (no explicit `host:port`) must NOT
    /// create per-endpoint stores — they fall through to `store_for_uri()` and
    /// get `store_endpoint_url = None`.  No credentials are required because
    /// `store_for_uri("s3://...")` calls `S3ObjectStore::boxed()` (no async,
    /// no credential check).
    #[test]
    fn test_s3_plain_uris_use_global_client_path() {
        let uris = vec![
            "s3://bucket1/prefix/".to_string(),
            "s3://bucket2/prefix/".to_string(),
        ];
        let store = MultiEndpointStore::new(uris, LoadBalanceStrategy::RoundRobin, None)
            .expect("MultiEndpointStore creation should succeed for plain s3:// URIs");

        let urls = store.get_store_endpoint_urls();
        assert_eq!(urls.len(), 2);
        // Plain s3:// URIs use the global client path — no per-endpoint URL
        assert!(
            urls[0].is_none(),
            "s3://bucket/prefix/ should use global client (no endpoint URL)"
        );
        assert!(
            urls[1].is_none(),
            "s3://bucket/prefix/ should use global client (no endpoint URL)"
        );
    }

    /// S3 URIs with explicit `host:port` (e.g., `s3://10.9.0.17:9000/bucket/`)
    /// must each create a dedicated per-endpoint store, not the global client.
    ///
    /// This is the primary regression test for the endpoint isolation fix.
    /// The `get_store_endpoint_urls()` method exposes the endpoint URL that was
    /// passed to `S3ObjectStore::for_endpoint()`, making this directly testable
    /// without making any network calls.
    #[tokio::test]
    async fn test_s3_endpoints_with_explicit_hosts_create_per_endpoint_stores() {
        let _guard = crate::test_env::lock_async().await;

        let saved_key = std::env::var("AWS_ACCESS_KEY_ID").ok();
        let saved_secret = std::env::var("AWS_SECRET_ACCESS_KEY").ok();
        let saved_region = std::env::var("AWS_REGION").ok();

        #[allow(deprecated)]
        std::env::set_var("AWS_ACCESS_KEY_ID", "test-key");
        #[allow(deprecated)]
        std::env::set_var("AWS_SECRET_ACCESS_KEY", "test-secret");
        #[allow(deprecated)]
        std::env::set_var("AWS_REGION", "us-east-1");

        let result = MultiEndpointStore::new(
            vec![
                "s3://10.9.0.17:9000/bucket/".to_string(),
                "s3://10.9.0.18:9000/bucket/".to_string(),
            ],
            LoadBalanceStrategy::RoundRobin,
            None,
        );

        restore_env("AWS_ACCESS_KEY_ID", saved_key);
        restore_env("AWS_SECRET_ACCESS_KEY", saved_secret);
        restore_env("AWS_REGION", saved_region);

        let store = result.expect("MultiEndpointStore should be created with fake credentials");
        assert_eq!(store.endpoint_count(), 2);

        let urls = store.get_store_endpoint_urls();
        assert_eq!(urls.len(), 2);

        // Each endpoint must have a dedicated store (Some URL, not None)
        assert!(
            urls[0].is_some(),
            "s3://10.9.0.17:9000/bucket/ must use a per-endpoint client"
        );
        assert!(
            urls[1].is_some(),
            "s3://10.9.0.18:9000/bucket/ must use a per-endpoint client"
        );

        // Each store must target its own endpoint
        assert!(
            urls[0].as_deref().unwrap().contains("10.9.0.17:9000"),
            "First store should target 10.9.0.17:9000, got {:?}",
            urls[0]
        );
        assert!(
            urls[1].as_deref().unwrap().contains("10.9.0.18:9000"),
            "Second store should target 10.9.0.18:9000, got {:?}",
            urls[1]
        );
    }

    /// Two endpoints with different IPs must get **different** per-endpoint
    /// store URLs — proving they received independent clients, not a shared
    /// singleton.
    ///
    /// This is the key regression test.  Before the fix, both would return
    /// `None` (global client).  After the fix, they return distinct URLs.
    #[tokio::test]
    async fn test_two_s3_endpoints_get_different_per_endpoint_clients() {
        let _guard = crate::test_env::lock_async().await;

        let saved_key = std::env::var("AWS_ACCESS_KEY_ID").ok();
        let saved_secret = std::env::var("AWS_SECRET_ACCESS_KEY").ok();
        let saved_region = std::env::var("AWS_REGION").ok();

        #[allow(deprecated)]
        std::env::set_var("AWS_ACCESS_KEY_ID", "test-key");
        #[allow(deprecated)]
        std::env::set_var("AWS_SECRET_ACCESS_KEY", "test-secret");
        #[allow(deprecated)]
        std::env::set_var("AWS_REGION", "us-east-1");

        let result = MultiEndpointStore::new(
            vec![
                "s3://10.9.0.17:9000/bucket/".to_string(),
                "s3://10.9.0.18:9000/bucket/".to_string(),
                "s3://10.9.0.19:9000/bucket/".to_string(),
            ],
            LoadBalanceStrategy::RoundRobin,
            None,
        );

        restore_env("AWS_ACCESS_KEY_ID", saved_key);
        restore_env("AWS_SECRET_ACCESS_KEY", saved_secret);
        restore_env("AWS_REGION", saved_region);

        let store = result.expect("3-endpoint store should be created");
        let urls = store.get_store_endpoint_urls();

        // All three must be Some (per-endpoint, not global)
        for (i, url) in urls.iter().enumerate() {
            assert!(url.is_some(), "endpoint {i} should have a per-endpoint URL");
        }

        // All three must be distinct (not a shared singleton)
        assert_ne!(urls[0], urls[1], "endpoints 0 and 1 must be different");
        assert_ne!(urls[1], urls[2], "endpoints 1 and 2 must be different");
        assert_ne!(urls[0], urls[2], "endpoints 0 and 2 must be different");
    }

    // ── Issue #180: scheme selection must match the single-endpoint path ─────
    //
    // `s3://host:443/...` and ports named in S3DLIO_S3_ENDPOINT_TLS_PORTS must
    // produce an https:// endpoint, exactly as `s3_endpoint_url_from_uri` does for
    // single-endpoint URIs. Before the fix MultiEndpointStore built http://host:port
    // for every host-form endpoint.

    /// Holds `ENDPOINT_TLS_PORTS_ENV_LOCK` and restores the original value of
    /// `S3DLIO_S3_ENDPOINT_TLS_PORTS` when dropped, including when a test panics,
    /// so a failing test cannot leak the variable into the others.
    struct TlsPortsEnvGuard {
        saved: Option<String>,
        // Declared last so the variable is restored (in `drop`) before the lock is released.
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl TlsPortsEnvGuard {
        fn set(&self, value: &str) {
            #[allow(deprecated)]
            std::env::set_var("S3DLIO_S3_ENDPOINT_TLS_PORTS", value);
        }

        fn clear(&self) {
            #[allow(deprecated)]
            std::env::remove_var("S3DLIO_S3_ENDPOINT_TLS_PORTS");
        }
    }

    impl Drop for TlsPortsEnvGuard {
        fn drop(&mut self) {
            restore_env("S3DLIO_S3_ENDPOINT_TLS_PORTS", self.saved.take());
        }
    }

    fn lock_tls_ports_env() -> TlsPortsEnvGuard {
        let lock = crate::object_store::ENDPOINT_TLS_PORTS_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        TlsPortsEnvGuard {
            saved: std::env::var("S3DLIO_S3_ENDPOINT_TLS_PORTS").ok(),
            _lock: lock,
        }
    }

    /// Run `f` with fake AWS credentials set (restored afterwards), holding the lock of `test_env`.
    fn with_fake_creds<T>(f: impl FnOnce() -> T) -> T {
        let _cred = crate::test_env::lock();
        let saved_key = std::env::var("AWS_ACCESS_KEY_ID").ok();
        let saved_secret = std::env::var("AWS_SECRET_ACCESS_KEY").ok();
        let saved_region = std::env::var("AWS_REGION").ok();
        #[allow(deprecated)]
        std::env::set_var("AWS_ACCESS_KEY_ID", "test-key");
        #[allow(deprecated)]
        std::env::set_var("AWS_SECRET_ACCESS_KEY", "test-secret");
        #[allow(deprecated)]
        std::env::set_var("AWS_REGION", "us-east-1");

        let result = f();

        restore_env("AWS_ACCESS_KEY_ID", saved_key);
        restore_env("AWS_SECRET_ACCESS_KEY", saved_secret);
        restore_env("AWS_REGION", saved_region);
        result
    }

    /// Try to build a MultiEndpointStore for `uri` with fake credentials.
    fn try_build_store_with_fake_creds(uri: &str) -> Result<MultiEndpointStore> {
        with_fake_creds(|| {
            MultiEndpointStore::new(vec![uri.to_string()], LoadBalanceStrategy::RoundRobin, None)
        })
    }

    /// Build a MultiEndpointStore for `uri` with fake credentials and return the
    /// endpoint URL its per-endpoint client was created with.
    fn store_endpoint_url_for(uri: &str) -> Option<String> {
        let store = try_build_store_with_fake_creds(uri)
            .expect("MultiEndpointStore should be created with fake credentials");
        store
            .get_store_endpoint_urls()
            .into_iter()
            .next()
            .expect("one endpoint configured")
    }

    #[test]
    fn test_multi_endpoint_port_443_uses_https() {
        let _env = lock_tls_ports_env();
        assert_eq!(
            store_endpoint_url_for("s3://storage.googleapis.com:443/bucket/"),
            Some("https://storage.googleapis.com:443".to_string()),
            "host:443 must be https, as in the single-endpoint path (issue #180)"
        );
    }

    #[test]
    fn test_multi_endpoint_unlisted_port_uses_http() {
        let env = lock_tls_ports_env();
        env.clear();
        let got = store_endpoint_url_for("s3://10.9.0.17:9000/bucket/");
        assert_eq!(got, Some("http://10.9.0.17:9000".to_string()));
    }

    #[test]
    fn test_multi_endpoint_tls_ports_env_var_uses_https() {
        let env = lock_tls_ports_env();
        env.set("9001,9443");
        let got = store_endpoint_url_for("s3://minio.example:9001/bucket/");
        assert_eq!(
            got,
            Some("https://minio.example:9001".to_string()),
            "a port in S3DLIO_S3_ENDPOINT_TLS_PORTS must be https (issue #180)"
        );
    }

    #[test]
    fn test_portless_host_form_warning() {
        // A dotted, portless first segment: the warning names the endpoint and the fix.
        let w = portless_host_form_warning("s3://minio.example.com/bucket/").expect("dotted");
        assert!(w.contains("s3://minio.example.com/bucket/"), "{w}");
        assert!(w.contains("add its port") && w.contains(":PORT"), "{w}");
        // No warning: plain buckets, servers with a port, errors, and non-S3 URIs.
        for uri in [
            "s3://bucket/prefix/",
            "s3://minio.example.com:9000/bucket/",
            "s3://10.0.0.5/bucket/",
            "s3://[::1]:9000/bucket/",
            "file:///tmp/x/",
        ] {
            assert_eq!(portless_host_form_warning(uri), None, "{uri}");
        }
    }

    #[test]
    fn test_s3_store_endpoint_url_rules() {
        let env = lock_tls_ports_env();
        env.set("9001");

        let cases = [
            ("s3://example.com:443/b/", "https://example.com:443"),
            ("s3://example.com:9001/b/", "https://example.com:9001"),
            ("s3://example.com:9000/b/", "http://example.com:9000"),
            ("s3://[::1]:443/b/", "https://[::1]:443"),
            ("s3://[::1]:9000/b/", "http://[::1]:9000"),
        ];
        let got: Vec<Option<String>> = cases
            .iter()
            .map(|(uri, _)| s3_store_endpoint_url(uri).expect("valid server URI"))
            .collect();
        // Issue #178: a portless DNS name is a bucket (no server); a portless IP errors.
        let portless_dns = s3_store_endpoint_url("s3://example.com/b/").expect("bucket form");
        let portless_ip = s3_store_endpoint_url("s3://10.0.0.5/b/");
        // Malformed ports / bare IPv6 must be errors, never a garbage URL.
        let malformed: Vec<&str> = ["s3://host:99999/b/", "s3://host:abc/b/", "s3://[::1]/b/"]
            .into_iter()
            .filter(|uri| s3_store_endpoint_url(uri).is_ok())
            .collect();

        for ((uri, want), got) in cases.iter().zip(got) {
            assert_eq!(got.as_deref(), Some(*want), "uri {uri:?}");
        }
        assert_eq!(portless_dns, None);
        assert!(portless_ip.is_err());
        assert!(
            malformed.is_empty(),
            "malformed server segments must be errors, not URLs: {malformed:?}"
        );
    }

    // ── Issues #178 / #193 / #194: one rule for "is the first segment a server?" ──
    //
    // The URI parser, the store factory and MultiEndpointStore each used to decide
    // server-vs-bucket on their own and disagreed (a portless host was a server to
    // the parser, a bucket to the factory). The decision (option C): the first
    // segment names a SERVER only with an explicit port (`host:port`,
    // `[ipv6]:port`); otherwise it is a BUCKET; a portless IPv4 literal or a
    // portless / unbracketed IPv6 is an error. This one table drives all three
    // components and asserts they agree.

    enum Want {
        /// First segment is a bucket: no per-endpoint server anywhere.
        Bucket {
            bucket: &'static str,
            key: &'static str,
        },
        /// First segment is `authority`, served at `url`.
        Server {
            authority: &'static str,
            url: &'static str,
            bucket: &'static str,
            key: &'static str,
        },
        /// A server with no bucket after it (`s3://host:9000`, `s3://host:9000/`):
        /// a valid MultiEndpointStore / factory endpoint, but the full-URI parser
        /// needs a bucket and says "missing bucket after server".
        ServerWithoutKey { url: &'static str },
        /// Rejected by every component; the message must contain `hint`.
        Error { hint: &'static str },
    }

    /// The store factory's server decision, as `store_for_uri` makes it.
    fn factory_server_decision(uri: &str) -> Result<Option<String>> {
        crate::object_store::s3_endpoint_url_from_uri(uri)
    }

    /// `store_for_uri` and `store_for_uri_with_logger(_, None)`, run with fake
    /// credentials; `Ok(())` when a store was built, else the error text.
    fn build_via_store_factories(uri: &str) -> (Result<(), String>, Result<(), String>) {
        with_fake_creds(|| {
            let plain = crate::object_store::store_for_uri(uri)
                .map(|_| ())
                .map_err(|e| format!("{e:#}"));
            let logged = crate::object_store::store_for_uri_with_logger(uri, None)
                .map(|_| ())
                .map_err(|e| format!("{e:#}"));
            (plain, logged)
        })
    }

    #[test]
    fn test_parser_factory_and_multi_endpoint_agree_on_server_vs_bucket() {
        let env = lock_tls_ports_env();
        env.clear();

        use Want::*;
        let server = |authority, url, bucket, key| Server {
            authority,
            url,
            bucket,
            key,
        };
        let corpus: Vec<(&str, Want)> = vec![
            (
                "s3://bucket/key",
                Bucket {
                    bucket: "bucket",
                    key: "key",
                },
            ),
            (
                "s3://my.bucket.name/key",
                Bucket {
                    bucket: "my.bucket.name",
                    key: "key",
                },
            ),
            (
                "s3://data.example.com/dir/file.bin",
                Bucket {
                    bucket: "data.example.com",
                    key: "dir/file.bin",
                },
            ),
            (
                "s3://minio.example.com/bkt/key",
                Bucket {
                    bucket: "minio.example.com",
                    key: "bkt/key",
                },
            ),
            (
                "s3://localhost/bkt/key",
                Bucket {
                    bucket: "localhost",
                    key: "bkt/key",
                },
            ),
            (
                "s3://BUCKET/key",
                Bucket {
                    bucket: "BUCKET",
                    key: "key",
                },
            ),
            // Not IPv4 literals (three labels, octet > 255, trailing dot): buckets.
            (
                "s3://1.2.3/key",
                Bucket {
                    bucket: "1.2.3",
                    key: "key",
                },
            ),
            (
                "s3://999.1.1.1/key",
                Bucket {
                    bucket: "999.1.1.1",
                    key: "key",
                },
            ),
            (
                "s3://10.0.0.5./key",
                Bucket {
                    bucket: "10.0.0.5.",
                    key: "key",
                },
            ),
            // Portless IPv4 literals, including leading-zero octets, are errors.
            (
                "s3://10.0.0.5/bkt/key",
                Error {
                    hint: "s3://10.0.0.5:9000/",
                },
            ),
            (
                "s3://010.001.002.003/bkt/key",
                Error {
                    hint: "IP address with no port",
                },
            ),
            (
                "s3://10.0.0.5:9000/bkt/key",
                server("10.0.0.5:9000", "http://10.0.0.5:9000", "bkt", "key"),
            ),
            (
                "s3://host.example.com:443/bkt/key",
                server(
                    "host.example.com:443",
                    "https://host.example.com:443",
                    "bkt",
                    "key",
                ),
            ),
            (
                "s3://[::1]:9000/bkt/key",
                server("[::1]:9000", "http://[::1]:9000", "bkt", "key"),
            ),
            (
                "s3://[::1]/bkt/key",
                Error {
                    hint: "without a port",
                },
            ),
            (
                "s3://::1/bkt/key",
                Error {
                    hint: "unbracketed IPv6",
                },
            ),
            // Malformed ports.
            (
                "s3://host.example.com:notaport/bkt/key",
                Error {
                    hint: "invalid port 'notaport'",
                },
            ),
            (
                "s3://host.example.com:99999/bkt/key",
                Error {
                    hint: "invalid port '99999'",
                },
            ),
            (
                "s3://host:+9000/bkt/key",
                Error {
                    hint: "invalid port '+9000'",
                },
            ),
            (
                "s3://host:0/bkt/key",
                Error {
                    hint: "invalid port '0'",
                },
            ),
            (
                "s3://host:09000/bkt/key",
                Error {
                    hint: "leading zero",
                },
            ),
            ("s3://host:/bkt/key", Error { hint: "empty port" }),
            (
                "s3://:9000/bkt/key",
                Error {
                    hint: "missing host",
                },
            ),
            (
                "s3://:9000/",
                Error {
                    hint: "missing host",
                },
            ),
            // Userinfo.
            ("s3://user@host:9000/bkt/key", Error { hint: "userinfo" }),
            // Bracketed IPv6 content.
            (
                "s3://[x]:9000/bkt/key",
                Error {
                    hint: "invalid IPv6 address 'x'",
                },
            ),
            (
                "s3://[10.0.0.5]:9000/bkt/key",
                Error {
                    hint: "IPv4 address inside brackets",
                },
            ),
            (
                "s3://[::1/bkt/key",
                Error {
                    hint: "unterminated '['",
                },
            ),
            // Empty first segment.
            (
                "s3:///bkt/key",
                Error {
                    hint: "empty first segment",
                },
            ),
            // ARN.
            (
                "s3://arn:aws:s3:us-east-1:123:accesspoint/x",
                Error {
                    hint: "looks like an ARN",
                },
            ),
            // Host case and a trailing dot are kept verbatim.
            (
                "s3://MinIO.Example.COM:9000/bkt/key",
                server(
                    "MinIO.Example.COM:9000",
                    "http://MinIO.Example.COM:9000",
                    "bkt",
                    "key",
                ),
            ),
            // Host grammar: ASCII letters, digits, '-', '.', '_'; no empty labels.
            (
                "s3://minio_1:9000/bkt/key",
                server("minio_1:9000", "http://minio_1:9000", "bkt", "key"),
            ),
            (
                "s3://host.example.com.:9000/bkt/key",
                Error {
                    hint: "empty label",
                },
            ),
            (
                "s3://.host:9000/bkt/key",
                Error {
                    hint: "empty label",
                },
            ),
            (
                "s3://ho..st:9000/bkt/key",
                Error {
                    hint: "empty label",
                },
            ),
            (
                "s3://a b:9000/bkt/key",
                Error {
                    hint: "invalid character ' '",
                },
            ),
            (
                "s3://ho%st:9000/bkt/key",
                Error {
                    hint: "invalid character '%'",
                },
            ),
            (
                "s3://ho?st:9000/bkt/key",
                Error {
                    hint: "invalid character '?'",
                },
            ),
            (
                "s3://ho#st:9000/bkt/key",
                Error {
                    hint: "invalid character '#'",
                },
            ),
            (
                "s3://ho\\st:9000/bkt/key",
                Error {
                    hint: "invalid character '\\\\'",
                },
            ),
            (
                "s3://h\u{f4}st:9000/bkt/key",
                Error {
                    hint: "invalid character '\u{f4}'",
                },
            ),
            (
                "s3://[::1]:443/bkt/key",
                server("[::1]:443", "https://[::1]:443", "bkt", "key"),
            ),
            // No '/' after the server: fine for the factories, a parser error.
            (
                "s3://host:9000",
                ServerWithoutKey {
                    url: "http://host:9000",
                },
            ),
            (
                "s3://host:9000/",
                ServerWithoutKey {
                    url: "http://host:9000",
                },
            ),
        ];

        let mut failures: Vec<String> = Vec::new();
        for (uri, want) in &corpus {
            let parsed = crate::s3_utils::parse_s3_uri_full(uri);
            let factory = factory_server_decision(uri);
            let multi = try_build_store_with_fake_creds(uri);
            let (store_plain, store_logged) = build_via_store_factories(uri);
            // Whatever the expectation, the single-endpoint factory's server URL
            // must equal MultiEndpointStore's, and an error in one is an error in
            // the other (#180, #178).
            match (&factory, &multi) {
                (Ok(f), Ok(m)) if m.get_store_endpoint_urls() == vec![f.clone()] => {}
                (Err(_), Err(_)) => {}
                (f, m) => failures.push(format!(
                    "{uri}: factory {f:?} != multi {:?}",
                    m.as_ref().map(|m| m.get_store_endpoint_urls())
                )),
            }
            // `store_for_uri` and `store_for_uri_with_logger` build a store exactly
            // when the server decision succeeded, and fail with the same error.
            for (name, built) in [
                ("store_for_uri", &store_plain),
                ("store_for_uri_with_logger", &store_logged),
            ] {
                match (&factory, built) {
                    (Ok(_), Ok(())) => {}
                    (Err(fe), Err(be)) if be == &format!("{fe:#}") => {}
                    (f, b) => failures.push(format!(
                        "{uri}: {name} gave {b:?} but the server decision was {f:?}"
                    )),
                }
            }
            let error_has = |e: &anyhow::Error, hint: &str| format!("{e:#}").contains(hint);
            match want {
                Bucket { bucket, key } => {
                    match &parsed {
                        Ok(c) if c.endpoint.is_none() && c.bucket == *bucket && c.key == *key => {}
                        other => failures.push(format!(
                            "{uri}: parser want bucket {bucket:?}/{key:?}, got {other:?}"
                        )),
                    }
                    // A bucket row: the factories build a (global-client) store and
                    // the server decision names no per-endpoint URL.
                    match &factory {
                        Ok(None) => {}
                        other => {
                            failures.push(format!("{uri}: factory want no server, got {other:?}"))
                        }
                    }
                    if store_plain.is_err() || store_logged.is_err() {
                        failures.push(format!(
                            "{uri}: store_for_uri want a store, got {store_plain:?} / {store_logged:?}"
                        ));
                    }
                    match &multi {
                        Ok(m) if m.get_store_endpoint_urls() == vec![None] => {}
                        Ok(m) => failures.push(format!(
                            "{uri}: multi want no server, got {:?}",
                            m.get_store_endpoint_urls()
                        )),
                        Err(e) => failures
                            .push(format!("{uri}: multi want a bucket store, got error {e:#}")),
                    }
                }
                Server {
                    authority,
                    url,
                    bucket,
                    key,
                } => {
                    match &parsed {
                        Ok(c) if c.endpoint.as_deref() == Some(*authority) && c.bucket == *bucket && c.key == *key => {}
                        other => failures.push(format!("{uri}: parser want server {authority:?} bucket {bucket:?}/{key:?}, got {other:?}")),
                    }
                    match &factory {
                        Ok(Some(u)) if u == url => {}
                        other => {
                            failures.push(format!("{uri}: factory want {url:?}, got {other:?}"))
                        }
                    }
                    if store_plain.is_err() || store_logged.is_err() {
                        failures.push(format!(
                            "{uri}: store_for_uri want a store for {url}, got {store_plain:?} / {store_logged:?}"
                        ));
                    }
                    match &multi {
                        Ok(m) if m.get_store_endpoint_urls() == vec![Some((*url).to_string())] => {}
                        Ok(m) => failures.push(format!(
                            "{uri}: multi want {url:?}, got {:?}",
                            m.get_store_endpoint_urls()
                        )),
                        Err(e) => {
                            failures.push(format!("{uri}: multi want {url:?}, got error {e:#}"))
                        }
                    }
                }
                ServerWithoutKey { url } => {
                    match &parsed {
                        Err(e) if error_has(e, "missing bucket after server 'host:9000'") => {}
                        other => failures.push(format!(
                            "{uri}: parser want a missing-bucket error, got {other:?}"
                        )),
                    }
                    match &factory {
                        Ok(Some(u)) if u == url => {}
                        other => {
                            failures.push(format!("{uri}: factory want {url:?}, got {other:?}"))
                        }
                    }
                    if store_plain.is_err() || store_logged.is_err() {
                        failures.push(format!(
                            "{uri}: store_for_uri want a store, got {store_plain:?} / {store_logged:?}"
                        ));
                    }
                    match &multi {
                        Ok(m) if m.get_store_endpoint_urls() == vec![Some((*url).to_string())] => {}
                        other => failures.push(format!(
                            "{uri}: multi want {url:?}, got {:?}",
                            other.as_ref().map(|m| m.get_store_endpoint_urls())
                        )),
                    }
                }
                Error { hint } => {
                    match &parsed {
                        Err(e) if error_has(e, hint) => {}
                        other => failures.push(format!(
                            "{uri}: parser want error containing {hint:?}, got {other:?}"
                        )),
                    }
                    match &factory {
                        Err(e) if error_has(e, hint) => {}
                        other => failures.push(format!(
                            "{uri}: factory want error containing {hint:?}, got {other:?}"
                        )),
                    }
                    for (name, built) in [
                        ("store_for_uri", &store_plain),
                        ("store_for_uri_with_logger", &store_logged),
                    ] {
                        match built {
                            Err(msg) if msg.contains(hint) => {}
                            other => failures.push(format!(
                                "{uri}: {name} want error containing {hint:?}, got {other:?}"
                            )),
                        }
                    }
                    match &multi {
                        Err(e) if error_has(e, hint) => {}
                        Ok(m) => failures.push(format!(
                            "{uri}: multi want error containing {hint:?}, got store {:?}",
                            m.get_store_endpoint_urls()
                        )),
                        Err(e) => {
                            failures.push(format!("{uri}: multi error lacks {hint:?}: {e:#}"))
                        }
                    }
                }
            }
        }
        assert!(
            failures.is_empty(),
            "parser / factory / MultiEndpointStore disagree (#178):\n{}",
            failures.join("\n")
        );
    }

    // =========================================================================
    // Endpoint count boundary tests
    // These verify that 1..=MAX_ENDPOINTS are accepted, 0 and >MAX are rejected.
    // =========================================================================

    /// A store with exactly ONE endpoint must succeed and expose `endpoint_count() == 1`.
    #[test]
    fn test_single_endpoint_boundary_works() {
        let tmp = TempDir::new().unwrap();
        let uris = vec![format!("file://{}/", tmp.path().display())];
        let store = MultiEndpointStore::new(uris, LoadBalanceStrategy::RoundRobin, None)
            .expect("single-endpoint store must be created");
        assert_eq!(store.endpoint_count(), 1);
    }

    /// A store with exactly `MAX_ENDPOINTS` (32) endpoints must succeed.
    #[test]
    fn test_max_endpoints_boundary_works() {
        // Build MAX_ENDPOINTS temporary directories.
        let tmps: Vec<TempDir> = (0..crate::constants::MAX_ENDPOINTS)
            .map(|_| TempDir::new().unwrap())
            .collect();
        let uris: Vec<String> = tmps
            .iter()
            .map(|t| format!("file://{}/", t.path().display()))
            .collect();
        assert_eq!(uris.len(), crate::constants::MAX_ENDPOINTS);

        let store = MultiEndpointStore::new(uris, LoadBalanceStrategy::RoundRobin, None)
            .expect("32-endpoint (MAX_ENDPOINTS) store must be created");
        assert_eq!(store.endpoint_count(), crate::constants::MAX_ENDPOINTS);
    }

    /// A store with `MAX_ENDPOINTS + 1` (33) endpoints must be rejected.
    #[test]
    fn test_too_many_endpoints_fails() {
        let tmps: Vec<TempDir> = (0..crate::constants::MAX_ENDPOINTS + 1)
            .map(|_| TempDir::new().unwrap())
            .collect();
        let uris: Vec<String> = tmps
            .iter()
            .map(|t| format!("file://{}/", t.path().display()))
            .collect();
        assert_eq!(uris.len(), crate::constants::MAX_ENDPOINTS + 1);

        let result = MultiEndpointStore::new(uris, LoadBalanceStrategy::RoundRobin, None);
        assert!(result.is_err(), "33 endpoints must be rejected");
        let msg = format!("{}", result.err().unwrap());
        assert!(
            msg.contains("Too many endpoints") || msg.contains("exceeds"),
            "error must mention the limit, got: {msg}"
        );
    }

    /// `from_config` must also reject more than MAX_ENDPOINTS endpoints.
    #[test]
    fn test_from_config_too_many_endpoints_fails() {
        let tmps: Vec<TempDir> = (0..crate::constants::MAX_ENDPOINTS + 1)
            .map(|_| TempDir::new().unwrap())
            .collect();
        let endpoints: Vec<EndpointConfig> = tmps
            .iter()
            .map(|t| EndpointConfig::new(format!("file://{}/", t.path().display())))
            .collect();
        let config = MultiEndpointStoreConfig {
            endpoints,
            strategy: LoadBalanceStrategy::RoundRobin,
            default_thread_count: None,
        };
        let result = MultiEndpointStore::from_config(config);
        assert!(
            result.is_err(),
            "from_config with 33 endpoints must be rejected"
        );
        let msg = format!("{}", result.err().unwrap());
        assert!(
            msg.contains("Too many endpoints") || msg.contains("exceeds"),
            "error must mention the limit, got: {msg}"
        );
    }

    // =========================================================================
    // Round-robin distribution tests
    // For N endpoints with N sequential requests, every endpoint must be used
    // exactly once.  For 2N requests, every endpoint must be used exactly twice.
    // =========================================================================

    /// With 4 endpoints and 4 sequential GET requests, each endpoint is hit exactly once.
    #[tokio::test]
    async fn test_round_robin_all_4_endpoints_utilized_with_n_requests() {
        const N: usize = 4;
        let tmps: Vec<TempDir> = (0..N).map(|_| TempDir::new().unwrap()).collect();
        let test_data = b"rr test data";
        for t in &tmps {
            fs::write(t.path().join("obj.bin"), test_data).unwrap();
        }
        let uris: Vec<String> = tmps
            .iter()
            .map(|t| format!("file://{}/", t.path().display()))
            .collect();
        let store =
            MultiEndpointStore::new(uris.clone(), LoadBalanceStrategy::RoundRobin, None).unwrap();

        // N GET requests using the first endpoint's URI prefix (round-robin rewrites it).
        let base_uri = format!("file://{}/obj.bin", tmps[0].path().display());
        for _ in 0..N {
            let _ = store.get(&base_uri).await;
        }

        let stats = store.get_all_stats();
        assert_eq!(stats.len(), N, "must have N stats entries");
        for (ep_uri, stat) in &stats {
            assert_eq!(
                stat.total_requests, 1,
                "round-robin: endpoint {ep_uri} must receive exactly 1 of {N} requests"
            );
        }
    }

    /// With 3 endpoints and 6 (= 2N) sequential GET requests, each endpoint is hit exactly twice.
    #[tokio::test]
    async fn test_round_robin_all_3_endpoints_utilized_with_2n_requests() {
        const N: usize = 3;
        let tmps: Vec<TempDir> = (0..N).map(|_| TempDir::new().unwrap()).collect();
        let test_data = b"rr 2n test";
        for t in &tmps {
            fs::write(t.path().join("data.bin"), test_data).unwrap();
        }
        let uris: Vec<String> = tmps
            .iter()
            .map(|t| format!("file://{}/", t.path().display()))
            .collect();
        let store =
            MultiEndpointStore::new(uris.clone(), LoadBalanceStrategy::RoundRobin, None).unwrap();

        let base_uri = format!("file://{}/data.bin", tmps[0].path().display());
        for _ in 0..(2 * N) {
            let _ = store.get(&base_uri).await;
        }

        let stats = store.get_all_stats();
        for (ep_uri, stat) in &stats {
            assert_eq!(
                stat.total_requests,
                2,
                "round-robin: endpoint {ep_uri} must receive exactly 2 of {} requests",
                2 * N
            );
        }
    }

    /// Round-robin distributes PUT operations evenly across all N endpoints.
    #[tokio::test]
    async fn test_round_robin_put_all_endpoints_utilized() {
        const N: usize = 4;
        let tmps: Vec<TempDir> = (0..N).map(|_| TempDir::new().unwrap()).collect();
        let uris: Vec<String> = tmps
            .iter()
            .map(|t| format!("file://{}/", t.path().display()))
            .collect();
        let store =
            MultiEndpointStore::new(uris.clone(), LoadBalanceStrategy::RoundRobin, None).unwrap();

        // N PUT requests using a relative path (round-robin rewrites to each endpoint in turn).
        for i in 0..N {
            let data = bytes::Bytes::from(format!("put_data_{i}"));
            // Use first-endpoint URI prefix; round-robin will distribute across all N.
            let dest = format!("file://{}/obj_{i}.bin", tmps[0].path().display());
            let _ = store.put(&dest, data).await;
        }

        let stats = store.get_all_stats();
        assert_eq!(stats.len(), N);
        for (ep_uri, stat) in &stats {
            assert_eq!(
                stat.total_requests, 1,
                "round-robin PUT: endpoint {ep_uri} must receive exactly 1 of {N} requests"
            );
        }
    }

    /// Round-robin distributes LIST operations so all N endpoints are utilised for N requests.
    #[tokio::test]
    async fn test_round_robin_list_all_endpoints_utilized() {
        const N: usize = 3;
        let tmps: Vec<TempDir> = (0..N).map(|_| TempDir::new().unwrap()).collect();
        for t in &tmps {
            fs::write(t.path().join("item.bin"), b"x").unwrap();
        }
        let uris: Vec<String> = tmps
            .iter()
            .map(|t| format!("file://{}/", t.path().display()))
            .collect();
        let store =
            MultiEndpointStore::new(uris.clone(), LoadBalanceStrategy::RoundRobin, None).unwrap();

        // N LIST requests against the first endpoint's prefix (round-robin rewrites).
        let list_prefix = format!("file://{}/", tmps[0].path().display());
        for _ in 0..N {
            let _ = store.list(&list_prefix, false).await;
        }

        let stats = store.get_all_stats();
        for (ep_uri, stat) in &stats {
            assert_eq!(
                stat.total_requests, 1,
                "round-robin LIST: endpoint {ep_uri} must receive exactly 1 of {N} requests"
            );
        }
    }

    /// Round-robin distributes STAT operations so all N endpoints are utilised.
    #[tokio::test]
    async fn test_round_robin_stat_all_endpoints_utilized() {
        const N: usize = 3;
        let tmps: Vec<TempDir> = (0..N).map(|_| TempDir::new().unwrap()).collect();
        for t in &tmps {
            fs::write(t.path().join("meta.bin"), b"stat-test").unwrap();
        }
        let uris: Vec<String> = tmps
            .iter()
            .map(|t| format!("file://{}/", t.path().display()))
            .collect();
        let store =
            MultiEndpointStore::new(uris.clone(), LoadBalanceStrategy::RoundRobin, None).unwrap();

        let stat_uri = format!("file://{}/meta.bin", tmps[0].path().display());
        for _ in 0..N {
            let _ = store.stat(&stat_uri).await;
        }

        let stats = store.get_all_stats();
        for (ep_uri, stat) in &stats {
            assert_eq!(
                stat.total_requests, 1,
                "round-robin STAT: endpoint {ep_uri} must receive exactly 1 of {N} requests"
            );
        }
    }

    /// Round-robin distributes DELETE operations so all N endpoints are utilised.
    #[tokio::test]
    async fn test_round_robin_delete_all_endpoints_utilized() {
        const N: usize = 3;
        let tmps: Vec<TempDir> = (0..N).map(|_| TempDir::new().unwrap()).collect();
        for t in &tmps {
            fs::write(t.path().join("del.bin"), b"to-delete").unwrap();
        }
        let uris: Vec<String> = tmps
            .iter()
            .map(|t| format!("file://{}/", t.path().display()))
            .collect();
        let store =
            MultiEndpointStore::new(uris.clone(), LoadBalanceStrategy::RoundRobin, None).unwrap();

        let del_uri = format!("file://{}/del.bin", tmps[0].path().display());
        for _ in 0..N {
            // DELETE errors are expected for non-existent rewrites, but requests must be counted.
            let _ = store.delete(&del_uri).await;
        }

        let stats = store.get_all_stats();
        let total: u64 = stats.iter().map(|(_, s)| s.total_requests).sum();
        assert_eq!(total, N as u64, "all {N} DELETE requests must be counted");
        for (ep_uri, stat) in &stats {
            assert_eq!(
                stat.total_requests, 1,
                "round-robin DELETE: endpoint {ep_uri} must receive exactly 1 of {N} requests"
            );
        }
    }

    // =========================================================================
    // Least-connections distribution tests
    // =========================================================================

    /// With N endpoints and N *concurrent* GET requests, least-connections routes
    /// all to different endpoints (each in-flight request holds active_requests=1,
    /// so the next pick sees different load counts).
    #[tokio::test]
    async fn test_least_connections_all_4_endpoints_utilized() {
        const N: usize = 4;
        let tmps: Vec<TempDir> = (0..N).map(|_| TempDir::new().unwrap()).collect();
        let test_data = b"lc test data";
        for t in &tmps {
            fs::write(t.path().join("obj.bin"), test_data).unwrap();
        }
        let uris: Vec<String> = tmps
            .iter()
            .map(|t| format!("file://{}/", t.path().display()))
            .collect();
        let store = std::sync::Arc::new(
            MultiEndpointStore::new(uris.clone(), LoadBalanceStrategy::LeastConnections, None)
                .unwrap(),
        );

        // Fire N requests *concurrently*: each request holds active_requests=1 while
        // in-flight, so subsequent picks see increasing load and choose different endpoints.
        let base_uri = format!("file://{}/obj.bin", tmps[0].path().display());
        let mut handles = Vec::with_capacity(N);
        for _ in 0..N {
            let store_clone = store.clone();
            let uri = base_uri.clone();
            handles.push(tokio::spawn(async move {
                let _ = store_clone.get(&uri).await;
            }));
        }
        for h in handles {
            h.await.unwrap();
        }

        let stats = store.get_all_stats();
        let total: u64 = stats.iter().map(|(_, s)| s.total_requests).sum();
        assert_eq!(total, N as u64, "total requests must equal N");

        // Each endpoint must have received at least one request (concurrent dispatch
        // ensures each successive pick sees different active-connection counts).
        for (ep_uri, stat) in &stats {
            assert!(
                stat.total_requests >= 1,
                "least-connections: endpoint {ep_uri} must have received at least 1 request"
            );
        }
    }

    // =========================================================================
    // Both strategies work with 2+ endpoints
    // =========================================================================

    /// Both round_robin and least_connections can create stores and serve requests
    /// with exactly 2 endpoints.
    #[tokio::test]
    async fn test_both_strategies_work_with_2_endpoints() {
        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();
        fs::write(tmp1.path().join("f.bin"), b"hello").unwrap();
        fs::write(tmp2.path().join("f.bin"), b"hello").unwrap();

        let uris = vec![
            format!("file://{}/", tmp1.path().display()),
            format!("file://{}/", tmp2.path().display()),
        ];

        for strategy in [
            LoadBalanceStrategy::RoundRobin,
            LoadBalanceStrategy::LeastConnections,
        ] {
            let store = MultiEndpointStore::new(uris.clone(), strategy, None)
                .unwrap_or_else(|e| panic!("store creation failed for {strategy:?}: {e}"));
            assert_eq!(store.endpoint_count(), 2);

            let base_uri = format!("file://{}/f.bin", tmp1.path().display());
            // 2 requests → both endpoints should be hit.
            for _ in 0..2 {
                let _ = store.get(&base_uri).await;
            }

            let total: u64 = store
                .get_all_stats()
                .iter()
                .map(|(_, s)| s.total_requests)
                .sum();
            assert_eq!(total, 2, "strategy {strategy:?}: expected 2 total requests");
        }
    }

    /// All valid endpoint counts from 1 to MAX_ENDPOINTS must succeed for both strategies.
    #[test]
    fn test_valid_endpoint_counts_1_to_max_work_for_both_strategies() {
        let tmps: Vec<TempDir> = (0..crate::constants::MAX_ENDPOINTS)
            .map(|_| TempDir::new().unwrap())
            .collect();

        for count in [1usize, 2, 4, 8, 16, crate::constants::MAX_ENDPOINTS] {
            let uris: Vec<String> = tmps[..count]
                .iter()
                .map(|t| format!("file://{}/", t.path().display()))
                .collect();

            for strategy in [
                LoadBalanceStrategy::RoundRobin,
                LoadBalanceStrategy::LeastConnections,
            ] {
                let result = MultiEndpointStore::new(uris.clone(), strategy, None);
                assert!(
                    result.is_ok(),
                    "{count} endpoints with {strategy:?} must succeed, got: {:?}",
                    result.err()
                );
                assert_eq!(result.unwrap().endpoint_count(), count);
            }
        }
    }

    // =========================================================================
    // S3_ENDPOINT_URIS environment variable tests
    // These tests use crate::test_env to serialize env-var manipulation.
    // =========================================================================

    /// `from_env` reads `S3_ENDPOINT_URIS` and creates a working store.
    #[tokio::test]
    async fn test_from_env_reads_s3_endpoint_uris() {
        let _guard = crate::test_env::lock_async().await;

        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();
        fs::write(tmp1.path().join("e.bin"), b"env-test").unwrap();
        fs::write(tmp2.path().join("e.bin"), b"env-test").unwrap();

        let uri1 = format!("file://{}/", tmp1.path().display());
        let uri2 = format!("file://{}/", tmp2.path().display());
        let saved = std::env::var("S3_ENDPOINT_URIS").ok();
        #[allow(deprecated)]
        std::env::set_var("S3_ENDPOINT_URIS", format!("{},{}", uri1, uri2));

        let result = MultiEndpointStore::from_env(LoadBalanceStrategy::RoundRobin, None);

        restore_env("S3_ENDPOINT_URIS", saved);

        let store = result.expect("from_env must succeed when S3_ENDPOINT_URIS is set");
        assert_eq!(
            store.endpoint_count(),
            2,
            "must have 2 endpoints from env var"
        );
    }

    /// `from_env` with only one URI in `S3_ENDPOINT_URIS` must succeed.
    #[tokio::test]
    async fn test_from_env_single_uri_works() {
        let _guard = crate::test_env::lock_async().await;

        let tmp = TempDir::new().unwrap();
        let uri = format!("file://{}/", tmp.path().display());
        let saved = std::env::var("S3_ENDPOINT_URIS").ok();
        #[allow(deprecated)]
        std::env::set_var("S3_ENDPOINT_URIS", &uri);

        let result = MultiEndpointStore::from_env(LoadBalanceStrategy::RoundRobin, None);

        restore_env("S3_ENDPOINT_URIS", saved);

        let store = result.expect("from_env must accept a single-URI S3_ENDPOINT_URIS");
        assert_eq!(store.endpoint_count(), 1);
    }

    /// `from_env` when `S3_ENDPOINT_URIS` is not set must return an error mentioning the variable.
    #[tokio::test]
    async fn test_from_env_unset_fails() {
        let _guard = crate::test_env::lock_async().await;

        let saved = std::env::var("S3_ENDPOINT_URIS").ok();
        #[allow(deprecated)]
        std::env::remove_var("S3_ENDPOINT_URIS");

        let result = MultiEndpointStore::from_env(LoadBalanceStrategy::RoundRobin, None);

        restore_env("S3_ENDPOINT_URIS", saved);

        assert!(
            result.is_err(),
            "from_env must fail when S3_ENDPOINT_URIS is unset"
        );
        let msg = format!("{}", result.err().unwrap());
        assert!(
            msg.contains("S3_ENDPOINT_URIS"),
            "error must mention S3_ENDPOINT_URIS, got: {msg}"
        );
    }

    /// `from_env` when `S3_ENDPOINT_URIS` is an empty string must return an error.
    #[tokio::test]
    async fn test_from_env_empty_string_fails() {
        let _guard = crate::test_env::lock_async().await;

        let saved = std::env::var("S3_ENDPOINT_URIS").ok();
        #[allow(deprecated)]
        std::env::set_var("S3_ENDPOINT_URIS", "");

        let result = MultiEndpointStore::from_env(LoadBalanceStrategy::RoundRobin, None);

        restore_env("S3_ENDPOINT_URIS", saved);

        assert!(
            result.is_err(),
            "from_env with empty S3_ENDPOINT_URIS must fail"
        );
    }

    /// `from_env` when `S3_ENDPOINT_URIS` contains MAX_ENDPOINTS+1 entries must return an error.
    #[tokio::test]
    async fn test_from_env_too_many_endpoints_fails() {
        let _guard = crate::test_env::lock_async().await;

        // Build MAX+1 file:// URIs (directories needn't actually exist for creation to fail on count).
        let too_many = crate::constants::MAX_ENDPOINTS + 1;
        let tmps: Vec<TempDir> = (0..too_many).map(|_| TempDir::new().unwrap()).collect();
        let uris_csv: String = tmps
            .iter()
            .map(|t| format!("file://{}/", t.path().display()))
            .collect::<Vec<_>>()
            .join(",");

        let saved = std::env::var("S3_ENDPOINT_URIS").ok();
        #[allow(deprecated)]
        std::env::set_var("S3_ENDPOINT_URIS", &uris_csv);

        let result = MultiEndpointStore::from_env(LoadBalanceStrategy::RoundRobin, None);

        restore_env("S3_ENDPOINT_URIS", saved);

        assert!(
            result.is_err(),
            "from_env with {} endpoints (> MAX_ENDPOINTS) must fail",
            too_many
        );
        let msg = format!("{}", result.err().unwrap());
        assert!(
            msg.contains("Too many endpoints") || msg.contains("exceeds"),
            "error must mention the limit, got: {msg}"
        );
    }

    /// `from_env` works with both round_robin and least_connections strategies.
    #[tokio::test]
    async fn test_from_env_both_strategies_work() {
        let _guard = crate::test_env::lock_async().await;

        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();
        let uri1 = format!("file://{}/", tmp1.path().display());
        let uri2 = format!("file://{}/", tmp2.path().display());
        let csv = format!("{},{}", uri1, uri2);

        let saved = std::env::var("S3_ENDPOINT_URIS").ok();

        for strategy in [
            LoadBalanceStrategy::RoundRobin,
            LoadBalanceStrategy::LeastConnections,
        ] {
            #[allow(deprecated)]
            std::env::set_var("S3_ENDPOINT_URIS", &csv);

            let result = MultiEndpointStore::from_env(strategy, None);

            let store = result.unwrap_or_else(|e| {
                restore_env("S3_ENDPOINT_URIS", saved.clone());
                panic!("from_env with {strategy:?} must succeed: {e}");
            });

            assert_eq!(
                store.endpoint_count(),
                2,
                "strategy {strategy:?}: must have 2 endpoints"
            );
        }

        restore_env("S3_ENDPOINT_URIS", saved);
    }

    /// `from_env` with 4 URIs in `S3_ENDPOINT_URIS` must produce exactly 4 endpoints,
    /// confirming that ALL listed values are consumed, not just the first.
    #[tokio::test]
    async fn test_from_env_4_endpoints_all_present() {
        let _guard = crate::test_env::lock_async().await;

        let dirs: Vec<TempDir> = (0..4).map(|_| TempDir::new().unwrap()).collect();
        let uris: Vec<String> = dirs
            .iter()
            .map(|d| format!("file://{}/", d.path().display()))
            .collect();
        let csv = uris.join(",");

        let saved = std::env::var("S3_ENDPOINT_URIS").ok();
        #[allow(deprecated)]
        std::env::set_var("S3_ENDPOINT_URIS", &csv);

        let result = MultiEndpointStore::from_env(LoadBalanceStrategy::RoundRobin, None);
        restore_env("S3_ENDPOINT_URIS", saved);

        let store = result.expect("from_env must succeed with 4 URIs in S3_ENDPOINT_URIS");
        assert_eq!(
            store.endpoint_count(),
            4,
            "all 4 URIs in S3_ENDPOINT_URIS must be used; found {}",
            store.endpoint_count()
        );
    }

    /// `from_env` must correctly handle URIs with surrounding whitespace (spaces/tabs).
    /// Each entry is trimmed before use, so "  uri1  , uri2  " → 2 endpoints.
    #[tokio::test]
    async fn test_from_env_whitespace_is_trimmed() {
        let _guard = crate::test_env::lock_async().await;

        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();
        let uri1 = format!("file://{}/", tmp1.path().display());
        let uri2 = format!("file://{}/", tmp2.path().display());
        // Deliberately add surrounding whitespace and a tab
        let csv = format!("  {}  ,\t{} ", uri1, uri2);

        let saved = std::env::var("S3_ENDPOINT_URIS").ok();
        #[allow(deprecated)]
        std::env::set_var("S3_ENDPOINT_URIS", &csv);

        let result = MultiEndpointStore::from_env(LoadBalanceStrategy::RoundRobin, None);
        restore_env("S3_ENDPOINT_URIS", saved);

        let store = result.expect("from_env must trim whitespace around each URI");
        assert_eq!(
            store.endpoint_count(),
            2,
            "whitespace-padded CSV must yield exactly 2 endpoints"
        );
    }

    /// `from_env` correctly populates a store for every valid count:
    /// 1, 2, 4, 8, 16, and MAX_ENDPOINTS (32).
    /// This mirrors the YAML-config count test, but through the env-var path.
    #[tokio::test]
    async fn test_from_env_valid_counts_1_to_max() {
        let _guard = crate::test_env::lock_async().await;

        let max = crate::constants::MAX_ENDPOINTS;
        // Pre-create MAX_ENDPOINTS temp dirs so we can slice them per iteration.
        let dirs: Vec<TempDir> = (0..max).map(|_| TempDir::new().unwrap()).collect();
        let all_uris: Vec<String> = dirs
            .iter()
            .map(|d| format!("file://{}/", d.path().display()))
            .collect();

        let saved = std::env::var("S3_ENDPOINT_URIS").ok();

        for count in [1usize, 2, 4, 8, 16, max] {
            let csv = all_uris[..count].join(",");
            #[allow(deprecated)]
            std::env::set_var("S3_ENDPOINT_URIS", &csv);

            let result = MultiEndpointStore::from_env(LoadBalanceStrategy::RoundRobin, None);
            if result.is_err() {
                restore_env("S3_ENDPOINT_URIS", saved.clone());
                panic!(
                    "from_env with count={count} must succeed: {:?}",
                    result.err()
                );
            }
            let store = result.unwrap();
            assert_eq!(
                store.endpoint_count(),
                count,
                "S3_ENDPOINT_URIS with {count} entries must yield {count} endpoints"
            );
        }

        restore_env("S3_ENDPOINT_URIS", saved);
    }

    // -----------------------------------------------------------------
    // Issue #162: explicit per-endpoint pinning + fan-out replication
    // -----------------------------------------------------------------

    /// The core property `get_from_endpoint`/`put_to_endpoint` must have: with 3
    /// genuinely independent (non-replicated) endpoints, writing distinct data to
    /// each via an explicit index and reading it back via the same index must
    /// always return the right shard's data -- regardless of how many ordinary
    /// round-robin `get()`/`put()` calls have run in between (which would otherwise
    /// perturb `select_endpoint()`'s internal counter).
    #[tokio::test]
    async fn test_pinned_endpoint_access_bypasses_round_robin_state() {
        let tmp0 = TempDir::new().unwrap();
        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();
        let dirs = [&tmp0, &tmp1, &tmp2];

        let uris: Vec<String> = dirs
            .iter()
            .map(|d| format!("file://{}/", d.path().display()))
            .collect();
        let store =
            MultiEndpointStore::new(uris.clone(), LoadBalanceStrategy::RoundRobin, None).unwrap();

        // Write DISTINCT data to each endpoint via explicit index -- a sharding
        // scenario, not replication.
        let shard_data: Vec<Bytes> = (0..3)
            .map(|i| Bytes::from(format!("shard-{i}-payload")))
            .collect();
        for (i, data) in shard_data.iter().enumerate() {
            store
                .put_to_endpoint(i, "shard.bin", data.clone())
                .await
                .unwrap();
        }

        // Perturb the round-robin counter with unrelated ordinary calls, the way a
        // concurrent caller using the same store for replicated traffic would.
        for _ in 0..5 {
            let _ = store
                .get(&format!("file://{}/shard.bin", tmp0.path().display()))
                .await;
        }

        // Pinned reads must still return the correct shard's data for every index,
        // regardless of the round-robin counter's current state.
        for (i, expected) in shard_data.iter().enumerate() {
            let got = store.get_from_endpoint(i, "shard.bin").await.unwrap();
            assert_eq!(
                &got[..],
                &expected[..],
                "get_from_endpoint({i}, ..) must return endpoint {i}'s own data, not \
                 whichever endpoint round-robin would have picked"
            );
        }
    }

    #[tokio::test]
    async fn test_pinned_endpoint_index_out_of_bounds_errors_not_panics() {
        let tmp0 = TempDir::new().unwrap();
        let uris = vec![format!("file://{}/", tmp0.path().display())];
        let store = MultiEndpointStore::new(uris, LoadBalanceStrategy::RoundRobin, None).unwrap();

        assert!(store.get_from_endpoint(1, "x.bin").await.is_err());
        assert!(store
            .put_to_endpoint(1, "x.bin", Bytes::from_static(b"x"))
            .await
            .is_err());
        assert!(store.delete_from_endpoint(1, "x.bin").await.is_err());
    }

    #[tokio::test]
    async fn test_put_all_endpoints_replicates_to_every_endpoint() {
        let tmp0 = TempDir::new().unwrap();
        let tmp1 = TempDir::new().unwrap();
        let tmp2 = TempDir::new().unwrap();
        let dirs = [&tmp0, &tmp1, &tmp2];

        let uris: Vec<String> = dirs
            .iter()
            .map(|d| format!("file://{}/", d.path().display()))
            .collect();
        let store = MultiEndpointStore::new(uris, LoadBalanceStrategy::RoundRobin, None).unwrap();

        let data = Bytes::from_static(b"replicate me everywhere");
        store
            .put_all_endpoints("replicated.bin", data.clone())
            .await
            .unwrap();

        for d in dirs {
            let on_disk = fs::read(d.path().join("replicated.bin")).unwrap();
            assert_eq!(on_disk, data.to_vec());
        }
    }

    // =========================================================================
    // Issue #172 join-site audit: relative paths must never produce an
    // accidental '//' when joined onto an endpoint URI. `EndpointInfo::uri` is
    // the endpoint exactly as configured (only `endpoint_prefixes` is
    // normalised), so an endpoint WITHOUT a trailing '/' is a real, common
    // configuration. Before the fix, its relative-path branch skipped the
    // leading-'/' handling that the trailing-'/' branch had, producing
    // "<endpoint>//data/x" -- an accidental '//' that only worked because
    // stat/range-GET silently stripped it again (the #172 bug).
    // =========================================================================

    fn rewrite(endpoint_suffix: &str, input: &str) -> (String, String) {
        let tmp = TempDir::new().unwrap();
        let ep = format!("file://{}{}", tmp.path().display(), endpoint_suffix);
        let store =
            MultiEndpointStore::new(vec![ep.clone()], LoadBalanceStrategy::RoundRobin, None)
                .unwrap();
        let got = store.rewrite_uri_for_endpoint(input, &store.endpoints[0]);
        (ep, got)
    }

    #[test]
    fn rewrite_relative_path_never_doubles_the_slash_without_trailing_slash_endpoint() {
        for input in ["/data/x", "data/x"] {
            let (ep, got) = rewrite("", input);
            assert_eq!(
                got,
                format!("{ep}/data/x"),
                "relative {input:?} onto endpoint {ep:?} must join with exactly one '/'"
            );
        }
    }

    #[test]
    fn rewrite_relative_path_never_doubles_the_slash_with_trailing_slash_endpoint() {
        for input in ["/data/x", "data/x"] {
            let (ep, got) = rewrite("/", input);
            assert_eq!(got, format!("{ep}data/x"), "relative {input:?} onto {ep:?}");
        }
    }

    /// A full URI that matches an endpoint prefix keeps its remainder
    /// verbatim (so an S3 key that genuinely starts with '/' survives the
    /// rewrite); only the join itself must be single-slash.
    #[test]
    fn rewrite_prefixed_uri_preserves_the_remainder_exactly() {
        let tmp = TempDir::new().unwrap();
        let ep = format!("file://{}", tmp.path().display());
        let store =
            MultiEndpointStore::new(vec![ep.clone()], LoadBalanceStrategy::RoundRobin, None)
                .unwrap();
        let target = &store.endpoints[0];
        assert_eq!(
            store.rewrite_uri_for_endpoint(&format!("{ep}/data/x"), target),
            format!("{ep}/data/x")
        );
        assert_eq!(
            store.rewrite_uri_for_endpoint(&format!("{ep}//data/x"), target),
            format!("{ep}//data/x"),
            "a remainder that itself starts with '/' is part of the key and must be kept"
        );
    }

    // =========================================================================
    // Cross-fix interaction (#172 exact-key joins x #178/#180 endpoint
    // classification and TLS x #179 store-server check). None of the three
    // branches could test this alone: the join is #172, the https endpoint is
    // #180, and the rewritten URI must still be accepted by the #179 store
    // check for that https server.
    // =========================================================================

    /// A TLS endpoint configured WITHOUT a trailing '/': the per-endpoint client
    /// is https (#180), a relative path joins with one '/' and the exact key
    /// (#172), and the resulting URI names the store's own https server, so the
    /// #179 server check accepts it and yields the exact bucket and key.
    #[test]
    fn tls_endpoint_without_trailing_slash_keeps_https_and_the_exact_key() {
        let _env = lock_tls_ports_env();
        let ep = "s3://storage.googleapis.com:443/bkt";
        let store = try_build_store_with_fake_creds(ep).expect("TLS endpoint store");
        let url = store
            .get_store_endpoint_urls()
            .into_iter()
            .next()
            .expect("one endpoint")
            .expect("per-endpoint client URL");
        assert_eq!(url, "https://storage.googleapis.com:443");

        let target = &store.endpoints[0];
        let server = crate::delete_batch_plan::StoreServer::from_endpoint_url(&url)
            .expect("store server from https URL");

        for (input, want_key) in [
            ("/data/x", "data/x"),
            ("data/x", "data/x"),
            // A full URI whose remainder starts with '/' is the key "/data/x".
            ("s3://storage.googleapis.com:443/bkt//data/x", "/data/x"),
        ] {
            let got = store.rewrite_uri_for_endpoint(input, target);
            assert!(
                got.starts_with("s3://storage.googleapis.com:443/bkt/"),
                "{input:?} -> {got:?}"
            );
            let (bucket, key) =
                crate::delete_batch_plan::parse_s3_uri_for_server(&got, Some(&server))
                    .unwrap_or_else(|e| panic!("{input:?} -> {got:?} rejected: {e:#}"));
            assert_eq!(bucket, "bkt", "{input:?} -> {got:?}");
            assert_eq!(key, want_key, "{input:?} -> {got:?}");
        }
    }
}
