// src/s3_client.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>

//! Thread‑safe, blocking wrapper around the async AWS Rust SDK.
//! Owns a single global multi-thread Tokio runtime and the global S3 client.
//!

use anyhow::Result;
use aws_config::meta::region::RegionProviderChain;
use aws_config::retry::RetryConfig;
use aws_config::timeout::TimeoutConfig;
use aws_sdk_s3::{config::Region, Client};

use aws_smithy_runtime_api::client::http::SharedHttpClient;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::{env, thread, time::Duration};
#[cfg(feature = "extension-module")]
use tokio::runtime::Builder as TokioBuilder;
use tokio::runtime::Handle;
use tokio::sync::OnceCell;
use tracing::{debug, info}; // For logging

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------
pub const DEFAULT_REGION: &str = "us-east-1";

// -----------------------------------------------------------------------------
// Endpoint override resolution (issue #183)
// -----------------------------------------------------------------------------

/// Name of the AWS SDK's service-specific endpoint override for S3.
pub const ENV_ENDPOINT_URL_S3: &str = "AWS_ENDPOINT_URL_S3";
/// Name of the AWS SDK's global endpoint override (all services).
pub const ENV_ENDPOINT_URL: &str = "AWS_ENDPOINT_URL";

/// Pick the S3 endpoint override from the two environment values, with the
/// AWS SDK's documented precedence: the service-specific `AWS_ENDPOINT_URL_S3`
/// wins over the global `AWS_ENDPOINT_URL`. An empty value counts as unset.
///
/// Pure (no environment access) so the rule can be unit-tested.
pub(crate) fn resolve_s3_endpoint_override(
    service_specific: Option<&str>,
    global: Option<&str>,
) -> Option<String> {
    [service_specific, global]
        .into_iter()
        .flatten()
        .find(|v| !v.is_empty())
        .map(str::to_string)
}

/// The S3 endpoint override from the process environment, or `None` when
/// neither variable is set (non-empty): `AWS_ENDPOINT_URL_S3` first, then
/// `AWS_ENDPOINT_URL` (issue #183).
///
/// Every place in s3dlio that reads "the endpoint the environment names" uses
/// this, so the global client, the store cache key and the diagnostics cannot
/// disagree about which server a request goes to.
pub fn s3_endpoint_url_from_env() -> Option<String> {
    crate::dotenv::apply();
    resolve_s3_endpoint_override(
        env::var(ENV_ENDPOINT_URL_S3).ok().as_deref(),
        env::var(ENV_ENDPOINT_URL).ok().as_deref(),
    )
}

/// Make `url` the S3 endpoint for the rest of the process, for an explicit
/// caller request (`s3-cli --endpoint-url`, Python `configure_s3`).
///
/// Sets `AWS_ENDPOINT_URL`, and also `AWS_ENDPOINT_URL_S3` if it is set:
/// otherwise the service-specific variable, which has precedence (issue #183),
/// would silently override what the caller just asked for.
///
/// # Limitations (not a redesign -- known and accepted)
///
/// * **Process-environment mutation is not thread-safe against non-Rust
///   readers.** `std::env::set_var` is `unsafe` because POSIX `setenv` can free
///   or move the `environ` block while another thread is inside C `getenv`.
///   Rust's own `std::env` readers (all of s3dlio, Tokio, Rayon) are serialised
///   with `set_var` by an internal lock, so they are safe; code that calls C
///   `getenv` directly (libc, native libraries, other Python extension modules
///   and their threads) is *not* covered by that lock.
/// * **Other threads may exist.** Neither caller is single-threaded: the CLI
///   has already built its Tokio runtime (worker threads started), and Python
///   `configure_s3` can run after s3dlio's Tokio/Rayon runtimes and arbitrary
///   Python or native threads have started -- the GIL does not stop non-Python
///   threads. The call must therefore be made at start-up, before S3 work or
///   native threads that read the environment are running; nothing enforces it.
/// * **Before the first S3 operation.** The process-wide client is built once
///   from the environment; an override made afterwards does not move that
///   client (while the routing checks, which read the environment, would follow
///   the new value).
pub fn set_s3_endpoint_override(url: &str) {
    // The `.env` policy first (#243): the check below must see `AWS_ENDPOINT_URL_S3` as the
    // file defines it, otherwise a file-only service endpoint is loaded AFTER this call and,
    // having precedence, silently defeats the override. Idempotent; applying never calls back
    // into this function.
    crate::dotenv::apply();
    // SAFETY: `set_var` is unsafe only because of concurrent C `getenv` readers
    // (see "Limitations" above). All Rust-side readers are synchronised by std's
    // environment lock. This function cannot guarantee that no native thread
    // reads the environment at the same moment; callers must invoke it at
    // start-up, before such threads run.
    unsafe {
        env::set_var(ENV_ENDPOINT_URL, url);
        if env::var_os(ENV_ENDPOINT_URL_S3).is_some() {
            env::set_var(ENV_ENDPOINT_URL_S3, url);
        }
    }
}

// -----------------------------------------------------------------------------
// Global runtime + S3 client (lazy, thread-safe)
// -----------------------------------------------------------------------------
static RT_HANDLE: crate::fork_guard::ForkCell<Handle> = crate::fork_guard::ForkCell::new();
static CLIENT: crate::fork_guard::ForkCell<OnceCell<Client>> = crate::fork_guard::ForkCell::new();
/// Worker threads of the pyo3 (decode / async-API) runtime, set by configure_thread_pools.
#[cfg(feature = "extension-module")]
pub(crate) static DECODE_THREADS: AtomicUsize = AtomicUsize::new(0);
static RAYON_THREADS: AtomicUsize = AtomicUsize::new(0);

/// s3dlio's own rayon pool. It is NOT rayon's global pool and it is not built at import: it is
/// built on first use (a process that never generates data never pays for its threads) and
/// rebuilt in a fork child, because the worker threads of an inherited pool do not exist there
/// and any parallel iterator would wait for them for ever (#297).
///
/// Every parallel iterator in s3dlio runs as `with_rayon_pool(|| ...)`, i.e. inside
/// `rayon_pool().install(..)`, so the work never touches rayon's global pool (which would be
/// built by rayon itself, on first use, with no knowledge of forks).
pub(crate) fn rayon_pool() -> &'static rayon::ThreadPool {
    RAYON_POOL.get_or_init(|| {
        let n = RAYON_THREADS.load(Ordering::Relaxed);
        let mut b = rayon::ThreadPoolBuilder::new().thread_name(|i| format!("s3dlio-rayon-{i}"));
        if n > 0 {
            b = b.num_threads(n);
        }
        b.build().expect("failed to build the s3dlio rayon pool")
    })
}

static RAYON_POOL: crate::fork_guard::ForkCell<rayon::ThreadPool> =
    crate::fork_guard::ForkCell::new();

/// Worker threads of s3dlio's rayon pool (builds the pool if it does not exist yet).
#[doc(hidden)]
pub fn rayon_pool_threads() -> usize {
    rayon_pool().current_num_threads()
}

/// Run `f` inside s3dlio's rayon pool: any `par_iter`/`par_chunks_mut` it uses runs on the
/// pool's threads. The one way s3dlio uses rayon (and the way to run your own parallel work on
/// a pool that survives a `fork()`: see `fork_guard`).
#[doc(hidden)]
pub fn with_rayon_pool<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    rayon_pool().install(f)
}

/// Concurrency hint set by [`configure_for_concurrency`].
/// Zero means "not set" — `get_runtime_threads` uses the CPU-based default.
static CONCURRENCY_HINT: AtomicUsize = AtomicUsize::new(0);

/// Hard upper-bound on global-rt worker threads set by [`set_rt_threads_limit`].
/// Zero means "not set" — no cap beyond the CPU-based default.
pub(crate) static RT_THREADS_LIMIT: AtomicUsize = AtomicUsize::new(0);

/// Inform s3dlio of your expected peak concurrency level **before** the first
/// S3 operation.
///
/// This hint is consulted exactly once when the global Tokio runtime is
/// first initialized, so it **must** be called before any S3 I/O.
///
/// Effect: ensures the internal Tokio runtime has at least `n` worker threads
/// so that sync/Python callers (which dispatch through the s3dlio runtime)
/// can overlap `n` concurrent requests without thread starvation.
///
/// For async callers (e.g. sai3-bench or any `tokio::main` program) that bring
/// their own runtime, this hint does not affect their thread pool — it only
/// influences the s3dlio-internal runtime used by blocking/Python callers.
///
/// The connection pool is already unlimited by default
/// (see [`crate::constants::DEFAULT_POOL_MAX_IDLE_PER_HOST`]), so no pool
/// configuration is needed for throughput tuning.
///
/// # Example
/// ```no_run
/// s3dlio::configure_for_concurrency(128);
/// // … now call blocking S3 helpers from 128 threads …
/// ```
pub fn configure_for_concurrency(n: usize) {
    CONCURRENCY_HINT.store(n, Ordering::Relaxed);
}

/// Record the size of every process-wide thread pool s3dlio owns: the global
/// s3dlio Tokio runtime, the decode/async-API Tokio runtime (Python
/// extension builds only), and s3dlio's own rayon pool. NO pool is built here: each is built
/// lazily on first use (and rebuilt in a fork child, #297), with the size recorded last.
///
/// `threads = 0` means "auto-detect from MPI/distributed-training env vars"
/// (see [`crate::constants::mpi_aware_thread_budget`]); a positive value is
/// an explicit per-process worker-thread count.
///
/// This is the single choke point for the whole class of CPU-oversubscription
/// bugs found while chasing the DLIO unet3d npz-datagen slowdown: previously
/// only 2 of 16 s3dlio-touching call sites in DLIO_local_changes called
/// `configure_tokio_threads()`, and Rayon (used by NPZ/data-gen's
/// `par_chunks_mut` hot paths) had no MPI-awareness or explicit sizing
/// anywhere in s3dlio at all. Calling this unconditionally once at
/// `s3dlio` import time (see `_pymod` in `lib.rs`) means every current and
/// future call site — any data format, reading or writing, Python or
/// pure-Rust — gets a correctly-sized pool without needing to opt in.
///
/// Idempotent / safe to call more than once: only sizes are stored, and a pool takes the
/// size that is stored when it is first built, so a later explicit
/// `configure_tokio_threads(n)` call from Python still fully overrides an
/// earlier automatic call, as long as it happens before the first actual S3
/// operation / `create_async_loader` / data-generation call, exactly as already documented.
pub fn configure_thread_pools(threads: usize) {
    // The MPI world-size variables sized below, and the pools built, come after the policy.
    crate::dotenv::apply();
    let threads = if threads > 0 {
        threads
    } else {
        crate::constants::mpi_aware_thread_budget()
    };

    // Global s3dlio Tokio runtime (blocking/sync + Python callers).
    RT_THREADS_LIMIT.store(threads, Ordering::Relaxed);
    RAYON_THREADS.store(threads, Ordering::Relaxed);

    // pyo3-async-runtimes Tokio runtime (create_async_loader / Arrow decode
    // streaming pipeline) -- only present in Python extension builds.
    #[cfg(feature = "extension-module")]
    {
        // Only the size is recorded here: the runtime itself is built lazily by
        // `pyo3_runtime()` (and rebuilt in a fork child).
        DECODE_THREADS.store(threads, Ordering::Relaxed);
    }

    // s3dlio's rayon pool (NPZ/data-gen par_chunks_mut hot paths) is built lazily, on the first
    // parallel call, with the size stored above (#297: no thread pool is built at import).
}

/// The builder of the pyo3-async-runtimes Tokio runtime (Arrow decode streaming, the async Python
/// entry points). A function so a test can build it and look at its threads.
#[cfg(feature = "extension-module")]
pub(crate) fn decode_runtime_builder(threads: usize) -> TokioBuilder {
    let mut builder = crate::runtime_support::marked_multi_thread_builder();
    builder.worker_threads(threads);
    builder.enable_all();
    builder.thread_name("s3dlio-decode");
    builder
}

/// The Tokio runtime behind the Python async entry points and the data loaders (what
/// `pyo3_async_runtimes::tokio::get_runtime()` was). Owned here so that a fork child builds
/// its own instead of using the parent's threadless copy (#297).
#[cfg(feature = "extension-module")]
pub(crate) fn pyo3_runtime() -> &'static tokio::runtime::Runtime {
    static RT: crate::fork_guard::ForkCell<tokio::runtime::Runtime> =
        crate::fork_guard::ForkCell::new();
    RT.get_or_init(|| {
        let threads = DECODE_THREADS.load(Ordering::Relaxed);
        let mut b = if threads > 0 {
            decode_runtime_builder(threads)
        } else {
            let mut b = crate::runtime_support::marked_multi_thread_builder();
            b.enable_all();
            b.thread_name("s3dlio-decode");
            b
        };
        b.build()
            .expect("failed to build the s3dlio decode runtime")
    })
}

/// Returns `true` when `S3DLIO_UNSIGNED_PAYLOAD=1` (or `true`/`yes`/`on`/`enable`).
///
/// When enabled, S3 PUT requests send `x-amz-content-sha256: UNSIGNED-PAYLOAD`
/// instead of computing a SHA-256 digest of the request body, eliminating
/// per-request CPU cost proportional to object size.
///
/// The result is cached in a `OnceLock` — the env var is read exactly once on
/// first call, so there is zero env-var lookup overhead on the hot path.
///
/// Only use on trusted, internal endpoints (MinIO, s3-ultra, Ceph RGW).
/// See [`crate::constants::ENV_UNSIGNED_PAYLOAD`] for full documentation.
pub fn unsigned_payload_enabled() -> bool {
    static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHE.get_or_init(|| {
        // The value is latched for the process: the policy must come first (#243).
        crate::dotenv::apply();
        std::env::var(crate::constants::ENV_UNSIGNED_PAYLOAD)
            .map(|v| {
                matches!(
                    v.to_lowercase().as_str(),
                    "1" | "true" | "yes" | "on" | "enable"
                )
            })
            .unwrap_or(crate::constants::DEFAULT_UNSIGNED_PAYLOAD)
    })
}

/// The error for missing S3 credentials. When a `.env` file exists that s3dlio did not
/// load (the library default, #243), the message says how to enable it: a Python user
/// otherwise sees only "Missing ..." and never learns that the file is being ignored.
fn missing_credentials_error() -> anyhow::Error {
    match crate::dotenv::not_loaded_hint() {
        Some(hint) => {
            anyhow::anyhow!("Missing AWS_ACCESS_KEY_ID or AWS_SECRET_ACCESS_KEY ({hint})")
        }
        None => anyhow::anyhow!("Missing AWS_ACCESS_KEY_ID or AWS_SECRET_ACCESS_KEY"),
    }
}

// Create (once) a background multi-thread Tokio runtime and return its Handle.
// pub(crate) so that other modules (e.g. memory.rs) can spawn onto the same
// runtime, ensuring consistent async behaviour across all URI schemes.
pub(crate) fn global_rt_handle() -> &'static Handle {
    RT_HANDLE.get_or_init(|| {
        // The `.env` policy applies before the runtime reads S3DLIO_RT_THREADS and before
        // this runtime's own worker threads exist (#243). Host threads may already exist.
        crate::dotenv::apply();
        let (tx, rx) = mpsc::sync_channel(1);
        thread::Builder::new()
            .name("s3dlio-rt".to_string())
            .spawn(move || {
                // Intelligent thread count with environment override
                let threads = get_runtime_threads();
                debug!("Creating Tokio runtime with {} worker threads", threads);

                let rt = crate::runtime_support::marked_multi_thread_builder()
                    .enable_io()
                    .enable_time()
                    .worker_threads(threads)
                    .thread_name("s3dlio-rt-worker")
                    .build()
                    .expect("failed to build global tokio runtime");

                // Send a Handle clone back to the creator, then park the runtime forever.
                let handle = rt.handle().clone();
                tx.send(handle).expect("send runtime handle");
                rt.block_on(async { std::future::pending::<()>().await });
            })
            .expect("failed to spawn s3dlio runtime thread");

        rx.recv().expect("receive runtime handle")
    })
}

/// Read `S3DLIO_RT_THREADS` from the environment and apply the sanity
/// clamp against [`RT_THREADS_LIMIT`] shared by every s3dlio-owned thread
/// pool.  Returns `None` if the env var is unset or unparseable.
///
/// See [`get_runtime_threads`] for the full rationale of the clamp and
/// the `S3DLIO_RT_THREADS_UNSAFE=1` escape hatch.
///
/// Callers apply the `.env` policy first (`get_runtime_threads` via the global runtime,
/// `constants::effective_thread_budget` itself); this reader does not, so that the public
/// entry point's own apply is the one a test can show to be necessary.
pub(crate) fn clamped_env_rt_threads() -> Option<usize> {
    let n = std::env::var("S3DLIO_RT_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())?;
    let limit = RT_THREADS_LIMIT.load(Ordering::Relaxed);
    let unsafe_bypass = std::env::var("S3DLIO_RT_THREADS_UNSAFE")
        .ok()
        .map(|v| matches!(v.to_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false);
    if limit > 0 && !unsafe_bypass && n.saturating_mul(4) < limit {
        eprintln!(
            "s3dlio: S3DLIO_RT_THREADS={} is < RT_THREADS_LIMIT/4 (limit={}); \
             using {} instead to avoid Tokio-runtime starvation. Set \
             S3DLIO_RT_THREADS_UNSAFE=1 to bypass this safeguard.",
            n, limit, limit,
        );
        return Some(limit.max(1));
    }
    Some(n.max(1))
}

/// Get optimal number of runtime threads with environment override.
///
/// Resolution order (first match wins):
/// 1. `S3DLIO_RT_THREADS` env var (user override), subject to a sanity
///    clamp against `RT_THREADS_LIMIT` — values below `LIMIT/4` are
///    treated as downstream miscomputation and replaced with `LIMIT`.
///    Set `S3DLIO_RT_THREADS_UNSAFE=1` to bypass the clamp.
/// 2. Concurrency hint from [`configure_for_concurrency`], if > CPU baseline
/// 3. MPI-aware default: when `mpi_world_size() > 1` (i.e. running under
///    `mpirun -n N` / `torchrun --nproc-per-node=N`), `num_cpus / world_size`
///    — otherwise `max(4, num_cpus)`, unchanged from before.
///
/// Folding MPI-awareness into the *default* (rather than requiring every
/// caller to explicitly call `configure_tokio_threads()` first) closes an
/// entire class of CPU-oversubscription bugs: N ranks on the same host each
/// independently claiming the full core count. See
/// [`crate::constants::mpi_aware_thread_budget`] for the shared formula.
///
/// The env-var sanity clamp closes a symmetric class of runtime-starvation
/// bugs: a downstream library (e.g. DLIO's `ObjStoreLibStorage`) that
/// derives `S3DLIO_RT_THREADS` from its own not-yet-finalized state can
/// end up setting it to `1`, which — without the clamp — would build the
/// s3dlio global Tokio runtime with a single worker and force every
/// concurrent MPU part upload to serialize on it (~10x throughput loss
/// on real workloads).  See
/// `docs/investigation/DLIO_UNET3D_DATAGEN_BOTTLENECK_INVESTIGATION_2026-07-10.md`.
///
/// The old `min(cores×2, 32)` hard cap has been removed.  On a 96-core host
/// it capped at 32, wasting 64 cores for Python/sync callers.  Tokio I/O
/// threads sit in epoll/io_uring when idle — no CPU cost.
fn get_runtime_threads() -> usize {
    // Env var wins, subject to a sanity clamp against the configured
    // per-process target (RT_THREADS_LIMIT, set by configure_thread_pools;
    // at s3dlio import time _pymod calls configure_thread_pools(0) which
    // sets it to the MPI-aware auto-budget).
    if let Some(n) = clamped_env_rt_threads() {
        return n;
    }

    let cores = num_cpus::get();
    let base = if crate::constants::mpi_world_size() > 1 {
        crate::constants::mpi_aware_thread_budget()
    } else {
        // Floor at 4 for single/dual-core VMs.
        std::cmp::max(4, cores)
    };

    // Respect a concurrency hint (e.g. configure_for_concurrency(128) on a
    // 4-core machine should give the runtime enough threads to interleave I/O
    // for 128 tasks).  Cap at cores*4 to avoid unbounded thread creation on
    // hosts with a tiny core count and a very large hint.
    let hint = CONCURRENCY_HINT.load(Ordering::Relaxed);
    let threads = if hint > base {
        std::cmp::min(hint, cores * 4)
    } else {
        // Floor 2: this runtime runs user and s3dlio work futures, and with ONE worker a single
        // blocking task starves everything else (MPI-aware sizing can compute 1).
        base.max(2)
    };

    // Hard upper bound set by configure_tokio_threads() — enforces MPI-aware
    // per-process thread budget so NP processes don't all claim all cores.
    let limit = RT_THREADS_LIMIT.load(Ordering::Relaxed);
    if limit > 0 {
        std::cmp::min(threads, limit).max(2)
    } else {
        threads
    }
}

/// Run an async `fut` on the global runtime and block the **current** thread
/// until it completes. Handles both runtime and non-runtime contexts.
///
/// # Never blocks a runtime worker on its own runtime (issue #173)
///
/// When the caller is already inside a Tokio runtime -- including, crucially,
/// a worker of the global runtime itself (e.g. a sync Python entry point that
/// builds a host-form S3 store inside the future it handed to `submit_io`) --
/// this function used to spawn `fut` and then park the worker on a
/// `std::sync::mpsc::Receiver::recv()`.  Tokio puts a task spawned from a
/// worker into that worker's LIFO slot, and other workers never steal from
/// the LIFO slot; the only thing that moves it is the worker itself (which
/// is parked in `recv()`) or `block_in_place`.  The spawned task therefore
/// never ran, regardless of the worker count.
///
/// The rule, by calling context (#173, #300). The wait is [`crate::runtime_support`]'s
/// `blocking_wait`; in order:
/// 1. inside an [`crate::runtime_support::inline_blocking_io`] scope: a plain blocking wait;
/// 2. the thread carries the worker marker (the global runtime's workers, s3dlio's other
///    runtimes, any runtime built with [`crate::runtime_support::mark_tokio_worker_thread`]) and
///    the current runtime is multi-thread: the wait is inside [`tokio::task::block_in_place`].
///    That hands the worker's core, including its LIFO slot, to another worker *before* we
///    block, and the spawn performed inside the closure goes through the injection queue, so
///    `fut` is always runnable by some other worker (#173);
/// 3. not marked, multi-thread runtime, inside a task, and the thread bears tokio's default worker
///    thread name: `block_in_place` as in 2. This keeps the hand-off for an embedder's own
///    `#[tokio::main]` or `#[tokio::test(flavor = "multi_thread")]` runtime, where `fut` (or what
///    it needs, such as an in-process server) may depend on that same runtime making progress;
/// 4. everything else: a plain blocking wait. That is no runtime, a current-thread runtime, the
///    main thread of `Runtime::block_on`, a `LocalSet` driven by a non-worker thread
///    (`run_until`, `block_on`, `spawn_local`), `Handle::block_on`, a `spawn_blocking` thread, and
///    an unmarked runtime whose threads have custom names. `block_in_place` is never called
///    there: it panics inside a `LocalSet` that a non-worker thread drives (#300). `fut` runs on
///    the global runtime, which is never the caller's runtime here, and every pooled connection
///    belongs to the I/O runtime (#303, `in_io_ctx`), so the wait cannot stall on a connection
///    the blocked caller's runtime opened.
///
/// Recorded limits (see `runtime_support` for the details and the remedies):
/// (a) a worker of an unmarked runtime with CUSTOM thread names takes rule 4: no panic, but it gets
/// no hand-off (every call parks a worker for its whole duration, and it HANGS if the awaited work
/// needs that same runtime, such as an in-process server: the error after the operation timeout
/// names that cause, #303); call
/// `Builder::on_thread_start(mark_tokio_worker_thread)`, or use the async API;
/// (b) PANIC on any thread that carries the default tokio worker name or the s3dlio marker and
/// drives a `LocalSet` with the call inside a task: a `spawn_blocking` thread (even without
/// `spawn_local`: the blocking task's id persists inside `Handle::block_on`) or a thread
/// hand-named like tokio's default. Wrap the closure in
/// [`crate::runtime_support::inline_blocking_io`].
pub fn run_on_global_rt<F, T>(fut: F) -> Result<T>
where
    F: std::future::Future<Output = Result<T>> + Send + 'static,
    T: Send + 'static,
{
    let spawn_and_wait = move || {
        let handle = global_rt_handle().clone();
        let (tx, rx) = std::sync::mpsc::channel();

        handle.spawn(async move {
            let result = fut.await;
            let _ = tx.send(result);
        });

        rx.recv()
            .map_err(|_| anyhow::anyhow!("global runtime task crashed: RecvError(())"))?
    };

    // Hand the worker's core off ONLY where `runtime_support` knows that is valid (a marked
    // worker of a multi-thread runtime, outside an `inline_blocking_io` scope); a plain
    // blocking wait everywhere else. No runtime state is probed by provoking a panic.
    //
    // A wait that ends in the SDK's operation-timeout error, after (about) the whole operation
    // timeout, on a thread that belongs to a tokio runtime, is named for what it can be (#303):
    // the one way left for this wait to stall is awaited work that needs THIS runtime, such as
    // an in-process server task, which cannot run while the thread is blocked here. (A pooled
    // connection of the caller's runtime no longer can: all network I/O runs on the I/O runtime.)
    // Nothing else gets the text: not a long call that fails for another reason, not a disabled
    // (0) timeout, not an error long before or long after the timeout.
    let on_runtime_thread = tokio::runtime::Handle::try_current().is_ok();
    let started = std::time::Instant::now();
    let result = crate::runtime_support::blocking_wait(spawn_and_wait);
    match result {
        Err(e) if on_runtime_thread && is_blocked_runtime_timeout(&e, started.elapsed()) => {
            Err(e.context(BLOCKED_RUNTIME_HINT))
        }
        other => other,
    }
}

/// The operation-timeout error text of `s3_utils` (kept in one place so the hint can test it).
pub(crate) const OPERATION_TIMEOUT_TEXT: &str = "request timed out after";

/// True when `e` IS the SDK operation timeout and `elapsed` is within a window around the
/// configured timeout (never when the timeout is 0 / disabled).
pub(crate) fn is_blocked_runtime_timeout(e: &anyhow::Error, elapsed: Duration) -> bool {
    let timeout = get_operation_timeout();
    if timeout.is_zero() {
        return false;
    }
    let in_window =
        elapsed + Duration::from_secs(1) >= timeout && elapsed <= timeout + Duration::from_secs(5);
    in_window && format!("{e:#}").contains(OPERATION_TIMEOUT_TEXT)
}

/// Context added to a synchronous wrapper's error that took the whole operation timeout on a
/// thread of a tokio runtime (see [`run_on_global_rt`]).
const BLOCKED_RUNTIME_HINT: &str =
    "this synchronous s3dlio call blocked a thread that belongs to a tokio runtime for the whole \
operation timeout; if the endpoint is served by a task on that same runtime (an in-process \
server), that task cannot run while this thread is blocked: use the async API, or call the \
synchronous API from spawn_blocking or a plain thread (if the endpoint is not served by this \
process, this is an ordinary network timeout)";

/// Spawn a task on the global runtime without blocking (non-blocking spawn).
/// Returns a JoinHandle immediately that can be awaited later.
///
/// This is more efficient than `run_on_global_rt` when you just want to
/// kick off async work and poll it later, avoiding the channel overhead.
///
/// The future must NOT block a thread (no `std::thread::sleep`, no blocking I/O or locks held
/// for long, no CPU-bound loop): it runs on a global-runtime worker, and the synchronous
/// wrappers and every task they run share those workers. (Network I/O does not depend on them:
/// connections belong to the separate I/O runtime, #303.)
pub fn spawn_on_global_rt<F, T>(fut: F) -> tokio::task::JoinHandle<T>
where
    F: std::future::Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    global_rt_handle().spawn(fut)
}

/// The handle of s3dlio's dedicated I/O-owner runtime (#303 round 1).
///
/// A small multi-thread runtime (2 threads, see [`io_threads`]) that exists ONLY to own the sockets, timers
/// and connection tasks of every pooled HTTP/gRPC connection. It never runs s3dlio's work
/// futures or a caller's: `spawn_on_global_rt`, the sync-wrapper waits, `block_in_place`
/// hand-offs and every user task live on the global runtime or the caller's own, so blocking
/// all of those cannot stall an in-flight or idle connection. (Round 0 bound connections to the
/// global runtime itself; with every global worker blocked by user code, even an async-only
/// caller's requests then timed out.) Like the global runtime it lives on a parked thread for
/// the life of the process; created lazily; keep it behind the same fork-awareness as
/// `RT_HANDLE`: a `ForkCell`, rebuilt per fork epoch (#297), so a fork child never enters the
/// parent's dead runtime.
static IO_RT_HANDLE: crate::fork_guard::ForkCell<Handle> = crate::fork_guard::ForkCell::new();

/// Worker threads of the I/O-owner runtime: `S3DLIO_IO_THREADS` (>= 1), else 2. Measured on
/// Loki-4 (7 paired rounds, 256 MiB `get_into` best GB/s, median): 2 threads 5.2, 4 threads
/// 4.1, 8 threads 4.6, 16 threads 3.9; parallel-stream throughput (range-engine GET, 64-way
/// HEAD) is the same for all four. More threads let a connection task migrate away from the
/// thread that consumes its data. Raise it only if very large aggregates (many parallel TLS
/// streams, more than a few GB/s) saturate the two threads.
fn io_threads() -> usize {
    std::env::var("S3DLIO_IO_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|n| *n >= 1)
        .unwrap_or(2)
}

pub(crate) fn io_rt_handle() -> &'static Handle {
    IO_RT_HANDLE.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel(1);
        thread::Builder::new()
            .name("s3dlio-io".to_string())
            .spawn(move || {
                let rt = crate::runtime_support::marked_multi_thread_builder()
                    .enable_all()
                    .worker_threads(io_threads())
                    .thread_name("s3dlio-io-worker")
                    .build()
                    .expect("failed to build the s3dlio I/O runtime");
                tx.send(rt.handle().clone())
                    .expect("send I/O runtime handle");
                rt.block_on(async { std::future::pending::<()>().await });
            })
            .expect("failed to spawn the s3dlio I/O runtime thread");
        rx.recv().expect("receive I/O runtime handle")
    })
}

/// Poll `fut` with the I/O-owner runtime entered as the tokio context, from any runtime (#303).
///
/// A pooled HTTP connection belongs to the runtime that creates it: its socket is registered
/// with that runtime's I/O driver, its timers with that runtime's time driver, and the task that
/// drives it is spawned onto that runtime (`tokio::spawn` and every `Handle::current()` use the
/// runtime context of the thread that polls the creating future). Created while a caller's
/// current-thread runtime was polling, a connection stalled every later request that reused it
/// for the whole operation timeout whenever that runtime was alive but blocked (a sync s3dlio
/// call waiting on its only thread).
///
/// Entering the I/O runtime's context around every poll of the HTTP futures
/// ([`tokio::runtime::Handle::enter`], documented for exactly this) makes every socket, timer and
/// connection task they create belong to the I/O runtime, which no caller and no s3dlio work
/// future can block. The future itself keeps being polled by the caller's task: there is no
/// spawn, no `'static` bound, no extra thread hop, and dropping the returned future drops `fut`,
/// exactly as before. Buffers the future borrows (the caller-buffer `get_into` paths) are
/// untouched, so Rule #1 (zero copy) holds with no change to those paths.
///
/// Anything `fut` spawns or registers while it is polled lands on the I/O runtime, so `fut`
/// must be network I/O only. Work done when a connection or body is DROPPED outside a poll is
/// not covered (a drop only releases resources; it creates no connection and no connection
/// task). The caller's own runtime still needs its time driver (the SDK's timeouts) .
pub(crate) async fn in_io_ctx<F: std::future::Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let handle = io_rt_handle();
    std::future::poll_fn(move |cx| {
        let _entered = handle.enter();
        fut.as_mut().poll(cx)
    })
    .await
}

/// [`in_io_ctx`] for a stream: every poll runs with the I/O runtime entered.
#[cfg(feature = "backend-gcs")]
pub(crate) fn in_io_ctx_stream<S>(stream: S) -> impl futures::Stream<Item = S::Item> + Unpin
where
    S: futures::Stream + Unpin,
{
    let handle = io_rt_handle();
    let mut stream = stream;
    futures::stream::poll_fn(move |cx| {
        let _entered = handle.enter();
        std::pin::Pin::new(&mut stream).poll_next(cx)
    })
}

// -----------------------------------------------------------------------------
// HTTP Client Configuration
// -----------------------------------------------------------------------------

/// Get operation timeout for large file transfers
fn get_operation_timeout() -> Duration {
    std::env::var("S3DLIO_OPERATION_TIMEOUT_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .map(Duration::from_secs)
        .unwrap_or_else(|| Duration::from_secs(crate::constants::DEFAULT_OPERATION_TIMEOUT_SECS))
}

// -----------------------------------------------------------------------------
// Addressing style (issue #315)
// -----------------------------------------------------------------------------

/// Name of the variable that selects how the bucket is put in a request.
pub const ENV_ADDRESSING_STYLE: &str = "AWS_S3_ADDRESSING_STYLE";

/// How the bucket name is put in an S3 request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddressingStyle {
    /// `http://endpoint/bucket/key` (the default).
    Path,
    /// `http://bucket.endpoint/key`. The SDK falls back to path style for IP
    /// address endpoints and for bucket names that cannot be a host name.
    Virtual,
    /// Same request shape as `Virtual`: virtual-hosted where the SDK can.
    Auto,
}

impl AddressingStyle {
    /// Whether the SDK must be told to force path style.
    pub fn force_path_style(self) -> bool {
        self == AddressingStyle::Path
    }
    pub fn as_str(self) -> &'static str {
        match self {
            AddressingStyle::Path => "path",
            AddressingStyle::Virtual => "virtual",
            AddressingStyle::Auto => "auto",
        }
    }
}

/// Parse a value of `AWS_S3_ADDRESSING_STYLE`: `path`, `virtual` or `auto`,
/// case-insensitive and trimmed. `None` or empty means `path`.
pub fn parse_addressing_style(value: Option<&str>) -> Result<AddressingStyle> {
    let v = value.map(str::trim).unwrap_or("");
    match v.to_ascii_lowercase().as_str() {
        "" | "path" => Ok(AddressingStyle::Path),
        "virtual" => Ok(AddressingStyle::Virtual),
        "auto" => Ok(AddressingStyle::Auto),
        _ => Err(anyhow::anyhow!(
            "invalid {ENV_ADDRESSING_STYLE} value {v:?}: accepted values are \"path\", \"virtual\" and \"auto\""
        )),
    }
}

/// The addressing style the process environment selects.
pub fn addressing_style_from_env() -> Result<AddressingStyle> {
    crate::dotenv::apply();
    parse_addressing_style(env::var(ENV_ADDRESSING_STYLE).ok().as_deref())
}

/// True when the host part of `endpoint` is an IP address literal.
fn endpoint_host_is_ip(endpoint: &str) -> bool {
    let rest = endpoint.split("://").nth(1).unwrap_or(endpoint);
    let auth = rest.split('/').next().unwrap_or("");
    let auth = auth.rsplit('@').next().unwrap_or("");
    let host = if let Some(b) = auth.strip_prefix('[') {
        b.split(']').next().unwrap_or("")
    } else {
        auth.split(':').next().unwrap_or("")
    };
    host.parse::<std::net::IpAddr>().is_ok()
}

/// Warn once per process: `virtual` with an IP-address endpoint cannot put the
/// bucket in the host name, so the SDK sends path-style requests.
fn warn_if_virtual_on_ip_endpoint(style: AddressingStyle, endpoint: Option<&str>) {
    static WARNED: std::sync::Once = std::sync::Once::new();
    if style == AddressingStyle::Virtual && endpoint.is_some_and(endpoint_host_is_ip) {
        WARNED.call_once(|| {
            tracing::warn!(
                "{ENV_ADDRESSING_STYLE}=virtual with an IP-address endpoint ({}): the bucket cannot be a host name, so path-style requests are used",
                endpoint.unwrap_or("")
            );
        });
    }
}

#[cfg(test)]
mod addressing_style_tests {
    use super::*;

    #[test]
    fn parses_accepted_values() {
        assert_eq!(parse_addressing_style(None).unwrap(), AddressingStyle::Path);
        assert_eq!(
            parse_addressing_style(Some("")).unwrap(),
            AddressingStyle::Path
        );
        assert_eq!(
            parse_addressing_style(Some("  ")).unwrap(),
            AddressingStyle::Path
        );
        assert_eq!(
            parse_addressing_style(Some("path")).unwrap(),
            AddressingStyle::Path
        );
        assert_eq!(
            parse_addressing_style(Some(" PATH ")).unwrap(),
            AddressingStyle::Path
        );
        assert_eq!(
            parse_addressing_style(Some("Virtual")).unwrap(),
            AddressingStyle::Virtual
        );
        assert_eq!(
            parse_addressing_style(Some("AUTO")).unwrap(),
            AddressingStyle::Auto
        );
    }

    #[test]
    fn force_path_style_only_for_path() {
        assert!(AddressingStyle::Path.force_path_style());
        assert!(!AddressingStyle::Virtual.force_path_style());
        assert!(!AddressingStyle::Auto.force_path_style());
    }

    #[test]
    fn rejects_other_values_with_a_clear_message() {
        let e = parse_addressing_style(Some("bogus"))
            .unwrap_err()
            .to_string();
        for n in [
            "AWS_S3_ADDRESSING_STYLE",
            "bogus",
            "path",
            "virtual",
            "auto",
        ] {
            assert!(e.contains(n), "{e}");
        }
    }

    #[test]
    fn detects_ip_endpoints() {
        assert!(endpoint_host_is_ip("http://127.0.0.1:9000"));
        assert!(endpoint_host_is_ip("https://[::1]:9000/x"));
        assert!(!endpoint_host_is_ip("http://localhost:9000"));
        assert!(!endpoint_host_is_ip("https://s3.example.com"));
    }
}

// -----------------------------------------------------------------------------
// Client factory (built on the global runtime)
// -----------------------------------------------------------------------------

/// Synchronous wrapper for places that are not async (e.g., Python entrypoints).
/// Internally hops onto the global runtime via `run_on_global_rt`.
pub fn aws_s3_client() -> Result<Client> {
    run_on_global_rt(async { aws_s3_client_async().await })
}

// -----------------------------------------------------------------------------
// Async S3 client (safe to call from any async context)
// -----------------------------------------------------------------------------
/// Async getter for the global S3 client.
/// Safe to call from any async context; initializes once without blocking.
pub async fn aws_s3_client_async() -> Result<Client> {
    let client_ref = CLIENT
        .get_or_init(OnceCell::new)
        .get_or_try_init(|| async {
            crate::dotenv::apply();

            if env::var("AWS_ACCESS_KEY_ID").is_err() || env::var("AWS_SECRET_ACCESS_KEY").is_err()
            {
                return Err(missing_credentials_error());
            }
            info!("Initializing S3 client");

            // Build HTTP client — always use the reqwest-based transport so that
            // HTTP version detection, h2c support, and connection pool tuning are
            // available regardless of whether a custom CA bundle is configured.
            let ca_val  = env::var("AWS_CA_BUNDLE").ok();
            let ca_path = ca_val.as_deref().filter(|s| !s.is_empty());
            if let Some(path) = ca_path {
                info!("AWS_CA_BUNDLE set — loading CA bundle from: {}", path);
            } else {
                info!("AWS_CA_BUNDLE not set — using system default TLS trust store");
            }
            let http_client = crate::reqwest_client::build_smithy_http_client(ca_path)?;

            // Optionally wrap with redirect following for AIStore compatibility.
            // AIStore proxy nodes return HTTP 307 → Location: http://target-node/...
            // which the AWS SDK's default HTTP client does not follow cross-host.
            // Enable via: S3DLIO_FOLLOW_REDIRECTS=1  (also: true/yes/on/enable)
            let follow_redirects_env = env::var("S3DLIO_FOLLOW_REDIRECTS").unwrap_or_default();
            let http_client = if matches!(
                follow_redirects_env.to_lowercase().as_str(),
                "1" | "true" | "yes" | "on" | "enable"
            ) {
                info!("S3DLIO_FOLLOW_REDIRECTS enabled — following 307/302/308 redirects (AIStore support)");
                crate::redirect_client::make_redirecting_client(http_client)
            } else {
                http_client
            };

            // Region & optional endpoint
            let effective_region = env::var("AWS_REGION")
                .ok()
                .or_else(|| env::var("AWS_DEFAULT_REGION").ok());
            debug!("Region env: {}",
                effective_region.as_deref().unwrap_or("<not set — defaulting to us-east-1>"));
            let region =
                RegionProviderChain::first_try(env::var("AWS_REGION").ok().map(Region::new))
                    .or_default_provider()
                    .or_else(Region::new(DEFAULT_REGION));

            let mut loader =
                aws_config::defaults(aws_config::BehaviorVersion::v2026_01_12()).region(region);
            // AWS_ENDPOINT_URL_S3 (service-specific) wins over AWS_ENDPOINT_URL,
            // as in the AWS SDK (issue #183). Applied explicitly so the choice
            // is made here, once, rather than by SDK-internal ordering.
            if let Some(endpoint) = s3_endpoint_url_from_env() {
                info!("Custom S3 endpoint: {}", endpoint);
                loader = loader.endpoint_url(endpoint);
            }

            // Load config fully async with optimized timeout configuration.
            // connect_timeout honors S3DLIO_CONNECT_TIMEOUT_SECS (default 20s) —
            // unified with the reqwest transport so both layers agree.
            // Retry count honors S3DLIO_MAX_RETRY_ATTEMPTS (default 3, same as
            // SDK default); set to 1 for fast-fail at warmup.
            let op_timeout = get_operation_timeout();
            let connect_secs = crate::constants::connect_timeout_secs();
            let max_attempts = crate::constants::max_retry_attempts();
            debug!(
                "Timeouts — connect: {}s, operation: {:?}, max_attempts: {}",
                connect_secs, op_timeout, max_attempts
            );
            let timeout_config = TimeoutConfig::builder()
                .connect_timeout(Duration::from_secs(connect_secs))
                .operation_timeout(op_timeout)
                .build();
            let retry_config = RetryConfig::standard().with_max_attempts(max_attempts);

            let mut config_builder = loader
                .timeout_config(timeout_config)
                .retry_config(retry_config);

            // Conditionally set HTTP client only if we have one
            config_builder = config_builder.http_client(http_client);

            let cfg = config_builder.load().await;

            // Addressing style (issue #315). Path style is the default, as the
            // S3-compatible services s3dlio is mostly used with expect it. Set
            // AWS_S3_ADDRESSING_STYLE=virtual (or auto) for services that accept
            // only virtual-hosted requests; an invalid value is an error here.
            let style = addressing_style_from_env()?;
            warn_if_virtual_on_ip_endpoint(style, s3_endpoint_url_from_env().as_deref());
            let s3_config = aws_sdk_s3::config::Builder::from(&cfg)
                .force_path_style(style.force_path_style())
                // Disable automatic CRC checksum on PUT and validation on GET.
                // AWS SDK v2026+ defaults to CRC64-NVME on all requests, which
                // breaks S3-compatible servers (s3-ultra, MinIO older builds, etc.)
                // that don't store or return AWS-style checksum headers.
                .request_checksum_calculation(aws_sdk_s3::config::RequestChecksumCalculation::WhenRequired)
                .response_checksum_validation(aws_sdk_s3::config::ResponseChecksumValidation::WhenRequired)
                .build();
            info!("S3 client ready (addressing style: {}, endpoint: {})",
                style.as_str(),
                s3_endpoint_url_from_env().as_deref().unwrap_or("AWS default"));
            Ok::<_, anyhow::Error>(Client::from_conf(s3_config))
        })
        .await?;

    Ok(client_ref.clone())
}

// -----------------------------------------------------------------------------
// Per-endpoint S3 client factory
// -----------------------------------------------------------------------------

/// Create a new S3 client configured for a specific endpoint URL.
///
/// Unlike `aws_s3_client_async()` which returns the global singleton, this
/// always creates a **new** client with its own connection pool targeting the
/// given endpoint. Used by `S3ObjectStore::for_endpoint()` to achieve per-endpoint
/// client isolation (critical for multi-endpoint high-throughput workloads).
///
/// The optional `http_client` parameter lets callers inject a custom HTTP transport
/// (e.g., reqwest-based h2c). When `None`, a new reqwest client is created.
///
/// # Environment
/// - `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` — required
/// - `AWS_REGION` — optional, defaults to `us-east-1`
/// - `S3DLIO_H2C=1` — enables HTTP/2 cleartext transport
/// - `S3DLIO_FOLLOW_REDIRECTS=1` — wraps transport with redirect follower
/// - `AWS_CA_BUNDLE` — custom TLS CA certificate file
pub async fn create_s3_client_for_endpoint(
    endpoint_url: &str,
    http_client: Option<SharedHttpClient>,
) -> Result<Client> {
    crate::dotenv::apply();

    if env::var("AWS_ACCESS_KEY_ID").is_err() || env::var("AWS_SECRET_ACCESS_KEY").is_err() {
        return Err(missing_credentials_error());
    }

    let region = RegionProviderChain::first_try(env::var("AWS_REGION").ok().map(Region::new))
        .or_default_provider()
        .or_else(Region::new(DEFAULT_REGION));

    // Build HTTP client: use provided one, or create a new reqwest client.
    // Always use the reqwest-based transport so HTTP version detection and
    // h2c support are available. Load the CA bundle into reqwest when set.
    let http_client = match http_client {
        Some(c) => c,
        None => {
            let ca = env::var("AWS_CA_BUNDLE").ok();
            let ca_path = ca.as_deref().filter(|s| !s.is_empty());
            crate::reqwest_client::build_smithy_http_client(ca_path)?
        }
    };

    // Optionally wrap with redirect follower (AIStore compatibility)
    let follow_redirects_env = env::var("S3DLIO_FOLLOW_REDIRECTS").unwrap_or_default();
    let http_client = if matches!(
        follow_redirects_env.to_lowercase().as_str(),
        "1" | "true" | "yes" | "on" | "enable"
    ) {
        crate::redirect_client::make_redirecting_client(http_client)
    } else {
        http_client
    };

    let op_timeout = get_operation_timeout();
    // Per-endpoint client: same connect-timeout / retry policy as the global
    // client.  S3DLIO_CONNECT_TIMEOUT_SECS (default 20s) for both transport
    // and SDK layers; S3DLIO_MAX_RETRY_ATTEMPTS (default 3) for SDK retries.
    let timeout_config = TimeoutConfig::builder()
        .connect_timeout(Duration::from_secs(crate::constants::connect_timeout_secs()))
        .operation_timeout(op_timeout)
        .build();
    let retry_config =
        RetryConfig::standard().with_max_attempts(crate::constants::max_retry_attempts());

    let cfg = aws_config::defaults(aws_config::BehaviorVersion::v2026_01_12())
        .region(region)
        .endpoint_url(endpoint_url)
        .timeout_config(timeout_config)
        .retry_config(retry_config)
        .http_client(http_client)
        .load()
        .await;

    let style = addressing_style_from_env()?;
    warn_if_virtual_on_ip_endpoint(style, Some(endpoint_url));
    let s3_config = aws_sdk_s3::config::Builder::from(&cfg)
        .force_path_style(style.force_path_style())
        .request_checksum_calculation(aws_sdk_s3::config::RequestChecksumCalculation::WhenRequired)
        .response_checksum_validation(aws_sdk_s3::config::ResponseChecksumValidation::WhenRequired)
        .build();

    info!(
        "Per-endpoint S3 client ready (addressing style: {}, endpoint: {})",
        style.as_str(),
        endpoint_url
    );
    Ok(Client::from_conf(s3_config))
}

#[cfg(test)]
mod mpi_aware_runtime_sizing_tests {
    use super::*;

    // get_runtime_threads() reads process-global env vars and atomics
    // (CONCURRENCY_HINT, RT_THREADS_LIMIT); serialize these tests against every
    // other test touching them via the crate-wide guard `crate::test_env`
    // (issue #216) and reset the atomics we touch so we don't leak state into
    // other tests in this binary.
    const VARS: [&str; 5] = [
        "S3DLIO_RT_THREADS",
        "S3DLIO_RT_THREADS_UNSAFE",
        "OMPI_COMM_WORLD_SIZE",
        "PMI_SIZE",
        "WORLD_SIZE",
    ];

    fn with_clean_state<F: FnOnce()>(body: F) {
        let _guard = crate::test_env::lock();
        // Restore guards drop (and so restore) on unwind too, before `_guard`
        // releases the lock (#216).
        let _env = crate::test_env::EnvRestore::capture(&VARS);
        let _hint = crate::test_env::AtomicRestore::capture(&CONCURRENCY_HINT);
        let _limit = crate::test_env::AtomicRestore::capture(&RT_THREADS_LIMIT);
        for v in VARS {
            std::env::remove_var(v);
        }
        CONCURRENCY_HINT.store(0, Ordering::Relaxed);
        RT_THREADS_LIMIT.store(0, Ordering::Relaxed);

        body();
    }

    /// #216: a failed assertion inside the body must not leak the variables or
    /// the two atomics into later tests (the tokio guard never poisons).
    #[test]
    fn with_clean_state_restores_when_the_body_panics() {
        let snapshot = || {
            let _guard = crate::test_env::lock();
            let vars: Vec<Option<String>> = VARS.iter().map(|v| std::env::var(v).ok()).collect();
            (
                vars,
                CONCURRENCY_HINT.load(Ordering::Relaxed),
                RT_THREADS_LIMIT.load(Ordering::Relaxed),
            )
        };
        let before = snapshot();

        let outcome = std::panic::catch_unwind(|| {
            with_clean_state(|| {
                std::env::set_var("WORLD_SIZE", "5");
                std::env::set_var("S3DLIO_RT_THREADS", "9");
                CONCURRENCY_HINT.store(9, Ordering::Relaxed);
                RT_THREADS_LIMIT.store(9, Ordering::Relaxed);
                panic!("simulated failed assertion");
            });
        });
        assert!(outcome.is_err(), "the body was expected to panic");

        assert_eq!(snapshot(), before, "state leaked out of a panicking body");
    }

    /// Reproduces the CPU-oversubscription bug found while chasing the DLIO
    /// unet3d npz-datagen slowdown: under `mpirun -n N`, every rank's
    /// `s3dlio` process independently defaults `get_runtime_threads()` to
    /// `max(4, num_cpus)` -- N ranks all claim the FULL core count instead
    /// of splitting it, unless something explicitly calls
    /// `configure_tokio_threads()` first (which, in DLIO_local_changes, only
    /// 2 of 16 s3dlio-touching call sites do). The global Tokio runtime
    /// (`get_runtime_threads()`'s caller) must instead default to an
    /// MPI-aware per-process budget whenever MPI env vars are present, with
    /// zero opt-in required.
    #[test]
    fn get_runtime_threads_is_mpi_aware_by_default_without_configure_call() {
        with_clean_state(|| {
            std::env::set_var("OMPI_COMM_WORLD_SIZE", "4");
            let cpus = num_cpus::get();
            // The global runtime keeps at least 2 workers (#303 round 1): on a 4-CPU host
            // (GitHub runners) the per-rank share 4 / 4 = 1 is raised to 2.
            let expected = (cpus / 4).max(2);
            assert_eq!(
                get_runtime_threads(),
                expected,
                "get_runtime_threads() must divide available CPUs across the \
                 MPI world size by default -- it ignored OMPI_COMM_WORLD_SIZE=4 \
                 and returned an unconstrained per-process thread count"
            );
        });
    }

    #[test]
    fn get_runtime_threads_single_process_unchanged_behavior() {
        // world_size=1 (no MPI env vars) must reduce to the pre-existing
        // max(4, num_cpus) default -- zero behavior change for the common
        // single-process case.
        with_clean_state(|| {
            let cpus = num_cpus::get();
            assert_eq!(get_runtime_threads(), std::cmp::max(4, cpus));
        });
    }

    #[test]
    fn get_runtime_threads_explicit_env_var_still_wins_over_mpi_default() {
        with_clean_state(|| {
            std::env::set_var("S3DLIO_RT_THREADS", "7");
            std::env::set_var("OMPI_COMM_WORLD_SIZE", "4");
            assert_eq!(get_runtime_threads(), 7);
        });
    }

    #[test]
    fn get_runtime_threads_explicit_limit_still_caps_mpi_default() {
        // The configure_tokio_threads() escape hatch (RT_THREADS_LIMIT) must
        // still be able to further constrain the MPI-aware default.
        with_clean_state(|| {
            std::env::set_var("OMPI_COMM_WORLD_SIZE", "4");
            RT_THREADS_LIMIT.store(1, Ordering::Relaxed);
            // The limit still caps the MPI default, down to the floor of 2 workers that the
            // runtime running work futures keeps (#303 round 1).
            assert_eq!(get_runtime_threads(), 2);
        });
    }

    #[test]
    fn configure_thread_pools_auto_sets_rt_threads_limit_from_mpi_env() {
        with_clean_state(|| {
            std::env::set_var("OMPI_COMM_WORLD_SIZE", "4");
            let cpus = num_cpus::get();
            let expected = (cpus / 4).max(1);
            configure_thread_pools(0);
            assert_eq!(RT_THREADS_LIMIT.load(Ordering::Relaxed), expected);
        });
    }

    #[test]
    fn configure_thread_pools_explicit_count_overrides_mpi_default() {
        with_clean_state(|| {
            std::env::set_var("OMPI_COMM_WORLD_SIZE", "4");
            configure_thread_pools(3);
            assert_eq!(RT_THREADS_LIMIT.load(Ordering::Relaxed), 3);
        });
    }

    #[test]
    fn configure_thread_pools_is_idempotent_does_not_panic_on_repeat_calls() {
        // s3dlio's rayon pool is built lazily, on first use; calling
        // this twice (e.g. an automatic call at import followed by an
        // explicit user override) must not panic, and the last call wins as long as
        // the pool does not exist yet.
        with_clean_state(|| {
            configure_thread_pools(2);
            configure_thread_pools(4);
            assert_eq!(RT_THREADS_LIMIT.load(Ordering::Relaxed), 4);
        });
    }

    /// RED-then-GREEN regression for the DLIO unet3d datagen bug (found
    /// 2026-07-10, docs/investigation/DLIO_UNET3D_DATAGEN_BOTTLENECK_
    /// INVESTIGATION_2026-07-10.md): DLIO's `ObjStoreLibStorage.__init__`
    /// computes `S3DLIO_RT_THREADS = write_threads * 3 // 2`, and with
    /// Hydra's default `write_threads = 1` that resolves to
    /// `S3DLIO_RT_THREADS=1`, which s3dlio then faithfully obeys by
    /// building a Tokio runtime with ONE worker.  All concurrent MPU part
    /// uploads then serialize on that single worker (~10x throughput
    /// loss).  Fix: env-var values that are far below the configured
    /// per-process target (`RT_THREADS_LIMIT`, set by
    /// `configure_thread_pools(0)` at import time to the MPI-aware
    /// auto-budget) are treated as downstream miscomputation and clamped
    /// up to the target instead of starving the runtime.
    #[test]
    fn get_runtime_threads_clamps_grossly_underprovisioned_env_var_up_to_limit() {
        with_clean_state(|| {
            std::env::set_var("S3DLIO_RT_THREADS", "1");
            RT_THREADS_LIMIT.store(28, Ordering::Relaxed);
            assert_eq!(
                get_runtime_threads(),
                28,
                "S3DLIO_RT_THREADS=1 with RT_THREADS_LIMIT=28 must clamp up \
                 to the configured target (1 is < LIMIT/4 = 7).  Under-\
                 provisioned env var almost always means downstream code \
                 miscomputed the value (e.g. DLIO's write_threads*1.5 with \
                 write_threads defaulted to 1)."
            );
        });
    }

    #[test]
    fn get_runtime_threads_env_var_at_or_above_quarter_of_limit_is_honored_verbatim() {
        // Values above LIMIT/4 are honored as-is -- the sanity clamp is
        // strictly for grossly-wrong values.  User's ability to override
        // downward within a reasonable range is preserved.
        with_clean_state(|| {
            RT_THREADS_LIMIT.store(28, Ordering::Relaxed);
            // Exactly the boundary: LIMIT/4 = 7.  7 >= 7, so honored.
            std::env::set_var("S3DLIO_RT_THREADS", "7");
            assert_eq!(get_runtime_threads(), 7);
        });
        with_clean_state(|| {
            RT_THREADS_LIMIT.store(28, Ordering::Relaxed);
            std::env::set_var("S3DLIO_RT_THREADS", "12");
            assert_eq!(get_runtime_threads(), 12);
        });
    }

    #[test]
    fn get_runtime_threads_unsafe_env_bypasses_the_clamp() {
        // Escape hatch: users who genuinely want a low thread count (e.g.
        // running s3dlio's own single-threaded test suite, or testing
        // fault-injection scenarios) can set S3DLIO_RT_THREADS_UNSAFE=1
        // to bypass the sanity clamp.
        with_clean_state(|| {
            RT_THREADS_LIMIT.store(28, Ordering::Relaxed);
            std::env::set_var("S3DLIO_RT_THREADS", "1");
            std::env::set_var("S3DLIO_RT_THREADS_UNSAFE", "1");
            assert_eq!(get_runtime_threads(), 1);
        });
    }

    #[test]
    fn get_runtime_threads_env_var_low_with_no_limit_set_is_honored() {
        // When configure_thread_pools has not been called (RT_THREADS_LIMIT
        // == 0), there is no target to compare against, so the clamp is
        // inactive and the env var wins verbatim.  This keeps the pure-
        // Rust `use s3dlio::…` path (no _pymod, no auto-configure) fully
        // backward-compatible with any programmatic env-var use.
        with_clean_state(|| {
            std::env::set_var("S3DLIO_RT_THREADS", "1");
            // RT_THREADS_LIMIT stays 0 from with_clean_state.
            assert_eq!(get_runtime_threads(), 1);
        });
    }
}

#[cfg(test)]
mod tier4_reentrancy_tests {
    use super::*;

    /// Reproduces the exact hazard described in
    /// docs/DESIGN_TIER4_FFI_HARDENING.md item 3: 7 call sites in
    /// `python_core_api.rs` used to call `.block_on()` directly instead of
    /// `run_on_global_rt`, which panics with "Cannot start a runtime from
    /// within a runtime" if invoked from a call stack already executing
    /// inside a Tokio runtime. `run_on_global_rt` (the pattern those 7
    /// sites were migrated to) must survive the identical nested condition.
    #[test]
    fn run_on_global_rt_survives_nested_runtime_context() {
        let outer_rt = tokio::runtime::Runtime::new().unwrap();
        let result: Result<i32> = outer_rt.block_on(async {
            // We're now executing on an OS thread that already has a Tokio
            // runtime context entered -- the exact "reentrant" condition.
            run_on_global_rt(async { Ok(42) })
        });
        assert_eq!(result.unwrap(), 42);
    }
}

/// Regression tests for s3dlio issue #173: `run_on_global_rt` called from a
/// worker of the global runtime itself used to park that worker on a std
/// `recv()` while the spawned task sat in the worker's never-stolen LIFO
/// slot, so the call never returned.
#[cfg(test)]
pub(crate) mod issue173_worker_reentrancy_tests {
    use super::*;
    use std::time::Duration;

    /// Upper bound for any scenario below; an unfixed tree hangs forever, a
    /// fixed one finishes in milliseconds.
    pub(crate) const WATCHDOG: Duration = Duration::from_secs(20);

    /// Run `scenario` on a detached std thread and wait at most [`WATCHDOG`]
    /// for its result; `None` means it hung (RED).
    ///
    /// The scenario thread is deliberately never joined.  When the code
    /// under test deadlocks, that thread (and the global-runtime worker it is
    /// waiting on) stays blocked forever, but a detached thread cannot hold
    /// up the test binary: the libtest harness ends the process with
    /// `std::process::exit` after the last test, which does not wait for
    /// other threads.  The global runtime's own driver thread is already
    /// parked forever by design, so nothing new is introduced.
    pub(crate) fn run_with_watchdog<R, S>(name: &str, scenario: S) -> Option<R>
    where
        R: Send + 'static,
        S: FnOnce() -> R + Send + 'static,
    {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name(format!("watchdog-{name}"))
            .spawn(move || {
                let _ = tx.send(scenario());
            })
            .expect("spawn watchdog scenario thread");
        rx.recv_timeout(WATCHDOG).ok()
    }

    /// Spawn `body` as a task on the global runtime and block this (plain)
    /// thread for its result.
    fn on_global_worker<R, F>(body: F) -> R
    where
        R: Send + 'static,
        F: std::future::Future<Output = R> + Send + 'static,
    {
        let (tx, rx) = std::sync::mpsc::channel();
        global_rt_handle().spawn(async move {
            let _ = tx.send(body.await);
        });
        rx.recv().expect("global runtime task dropped its result")
    }

    /// The exact deadlock shape: from inside a task running on a global
    /// runtime worker, call `run_on_global_rt` with a trivial future.
    #[test]
    fn run_on_global_rt_from_global_worker_does_not_deadlock() {
        let got = run_with_watchdog("nested", || {
            on_global_worker(async { run_on_global_rt(async { Ok(42_u32) }) })
        });
        match got {
            Some(r) => assert_eq!(r.expect("nested run_on_global_rt failed"), 42),
            None => panic!(
                "RED: run_on_global_rt called from a global-runtime worker did not \
                 return within {WATCHDOG:?} (issue #173 deadlock)"
            ),
        }
    }

    /// Many more concurrent re-entrant callers than there are workers: every
    /// worker ends up inside the nested wait at once.
    #[test]
    fn run_on_global_rt_from_many_global_workers_does_not_deadlock() {
        const CALLERS: u32 = 128;
        let got = run_with_watchdog("many", || {
            on_global_worker(async {
                let mut set = tokio::task::JoinSet::new();
                for i in 0..CALLERS {
                    set.spawn(async move { run_on_global_rt(async move { Ok(i) }) });
                }
                let mut sum = 0_u64;
                while let Some(joined) = set.join_next().await {
                    sum += u64::from(joined.expect("join")?);
                }
                Ok::<u64, anyhow::Error>(sum)
            })
        });
        let expected: u64 = (0..CALLERS).map(u64::from).sum();
        match got {
            Some(r) => assert_eq!(r.expect("many nested calls failed"), expected),
            None => panic!(
                "RED: {CALLERS} concurrent nested run_on_global_rt calls did not \
                 finish within {WATCHDOG:?} (issue #173 deadlock)"
            ),
        }
    }

    /// The nested future itself calls `run_on_global_rt` again (two levels).
    #[test]
    fn run_on_global_rt_two_levels_deep_from_global_worker_does_not_deadlock() {
        let got = run_with_watchdog("depth2", || {
            on_global_worker(async {
                run_on_global_rt(async { run_on_global_rt(async { Ok(7_u32) }) })
            })
        });
        match got {
            Some(r) => assert_eq!(r.expect("two-level nested call failed"), 7),
            None => panic!(
                "RED: two-level nested run_on_global_rt did not return within \
                 {WATCHDOG:?} (issue #173 deadlock)"
            ),
        }
    }

    /// Host-form S3 store creation (`store_for_uri_with_logger` ->
    /// `run_on_global_rt(S3ObjectStore::for_endpoint)`) from a global worker.
    /// Store creation does not connect, so the endpoint is never contacted.
    #[test]
    fn host_form_store_creation_from_global_worker_does_not_deadlock() {
        // for_endpoint insists on credentials being present; they are never
        // used because no request is made. Other tests change them too.
        let _guard = crate::test_env::lock();
        let _env =
            crate::test_env::EnvRestore::capture(&["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"]);
        std::env::set_var("AWS_ACCESS_KEY_ID", "test-key");
        std::env::set_var("AWS_SECRET_ACCESS_KEY", "test-secret");
        let got = run_with_watchdog("hostform", || {
            on_global_worker(async {
                crate::object_store::store_for_uri_with_logger("s3://127.0.0.1:9/bucket/key", None)
                    .map(|_| ())
            })
        });
        match got {
            Some(r) => r.expect("host-form store creation failed"),
            None => panic!(
                "RED: host-form store creation from a global-runtime worker did \
                 not return within {WATCHDOG:?} (issue #173 deadlock)"
            ),
        }
    }

    /// A caller on a *current-thread* runtime (`#[tokio::test]` default)
    /// must keep working: `block_in_place` would panic there, so the plain
    /// blocking wait is retained for that flavor.
    #[test]
    fn run_on_global_rt_from_current_thread_runtime_still_completes() {
        let got = run_with_watchdog("current-thread", || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("build current-thread runtime");
            rt.block_on(async { run_on_global_rt(async { Ok(5_u32) }) })
        });
        match got {
            Some(r) => assert_eq!(r.expect("current-thread caller failed"), 5),
            None => panic!("run_on_global_rt from a current-thread runtime hung"),
        }
    }

    /// Guard (not a discriminating RED): a caller on a foreign multi-thread
    /// runtime with a *single* worker still completes.  It passes on the
    /// unfixed tree when run alone (the nested task runs on the global
    /// runtime, not the foreign one); it only fails there as collateral when
    /// earlier RED tests in the same process have already wedged the global
    /// runtime's workers.
    #[test]
    fn run_on_global_rt_from_single_worker_foreign_runtime_completes() {
        let got = run_with_watchdog("foreign-1", || {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(1)
                .enable_all()
                .build()
                .expect("build foreign runtime");
            rt.block_on(async {
                tokio::spawn(async { run_on_global_rt(async { Ok(9_u32) }) })
                    .await
                    .expect("join")
            })
        });
        match got {
            Some(r) => assert_eq!(r.expect("foreign worker caller failed"), 9),
            None => panic!("run_on_global_rt from a foreign 1-worker runtime hung"),
        }
    }
}

/// Every production runtime must carry the worker marker (#295): the global runtime (the one the
/// Python entry points and `run_on_global_rt` use) and, under `extension-module`, the decode runtime.
#[cfg(test)]
mod runtime_marker_tests {
    use super::*;
    use std::time::Duration;

    /// A real `file://` `get_into` on the global runtime hands the worker off.
    #[test]
    fn global_runtime_hands_off_file_get_into() {
        use crate::object_store::store_for_uri;
        let dir = std::env::temp_dir().join(format!("s3dlio-marker-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("obj.bin");
        std::fs::write(&path, vec![7u8; 1 << 20]).unwrap();
        let uri = format!("file://{}", path.display());
        let (tx, rx) = std::sync::mpsc::channel();
        let before = crate::runtime_support::handoff_count();
        global_rt_handle().spawn(async move {
            let on_marked = crate::runtime_support::would_hand_off();
            let store = store_for_uri(&uri).expect("store");
            let mut buf = vec![0u8; 1 << 20];
            let progress = crate::object_store::ReceiveProgress::new();
            let n = store.get_into(&uri, &mut buf[..], &progress).await;
            let _ = tx.send((on_marked, n.is_ok(), buf[0]));
        });
        let (on_marked, ok, b0) = rx
            .recv_timeout(Duration::from_secs(60))
            .expect("read finished");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(on_marked, "a global-runtime worker is not marked");
        assert!(ok && b0 == 7);
        assert!(
            crate::runtime_support::handoff_count() > before,
            "get_into on the global runtime did not hand the worker off"
        );
    }

    #[cfg(feature = "extension-module")]
    #[test]
    fn decode_runtime_workers_are_marked() {
        let rt = decode_runtime_builder(2).build().unwrap();
        assert!(rt.block_on(async {
            tokio::spawn(async { crate::runtime_support::would_hand_off() })
                .await
                .unwrap()
        }));
    }
}

// -----------------------------------------------------------------------------
// Tests -- issue #183: AWS_ENDPOINT_URL_S3 takes precedence over AWS_ENDPOINT_URL
// -----------------------------------------------------------------------------
#[cfg(test)]
mod endpoint_override_precedence_tests {
    use super::resolve_s3_endpoint_override as resolve;

    #[test]
    fn service_specific_wins_over_global() {
        assert_eq!(
            resolve(Some("http://s3-only:9000"), Some("http://global:9000")).as_deref(),
            Some("http://s3-only:9000")
        );
    }

    #[test]
    fn global_is_used_when_service_specific_is_absent_or_empty() {
        assert_eq!(
            resolve(None, Some("http://global:9000")).as_deref(),
            Some("http://global:9000")
        );
        assert_eq!(
            resolve(Some(""), Some("http://global:9000")).as_deref(),
            Some("http://global:9000")
        );
    }

    #[test]
    fn service_specific_alone_is_used() {
        assert_eq!(
            resolve(Some("http://s3-only:9000"), None).as_deref(),
            Some("http://s3-only:9000")
        );
    }

    #[test]
    fn nothing_set_or_only_empty_values_is_no_override() {
        assert_eq!(resolve(None, None), None);
        assert_eq!(resolve(Some(""), Some("")), None);
    }
}

#[cfg(test)]
mod blocked_runtime_hint_tests {
    use super::*;

    const VARS: [&str; 1] = ["S3DLIO_OPERATION_TIMEOUT_SECS"];

    fn timeout_error(secs: u64) -> anyhow::Error {
        anyhow::anyhow!(
            "HEAD for s3://b/k failed: {OPERATION_TIMEOUT_TEXT} {secs}s — check network connectivity"
        )
    }

    /// #303 round 1: the self-deadlock text is attached only to the operation-timeout error,
    /// in a window around the timeout, and never when the timeout is 0 (disabled).
    #[test]
    fn the_hint_needs_the_timeout_error_inside_the_window() {
        let _guard = crate::test_env::lock();
        let _env = crate::test_env::EnvRestore::capture(&VARS);
        std::env::set_var("S3DLIO_OPERATION_TIMEOUT_SECS", "60");
        let secs = Duration::from_secs;
        // the timeout error at about the timeout: yes
        assert!(is_blocked_runtime_timeout(&timeout_error(60), secs(60)));
        assert!(is_blocked_runtime_timeout(&timeout_error(60), secs(59)));
        assert!(is_blocked_runtime_timeout(&timeout_error(60), secs(64)));
        // a long call that fails for another reason: no
        let other = anyhow::anyhow!("PUT failed: AccessDenied");
        assert!(!is_blocked_runtime_timeout(&other, secs(60)));
        assert!(!is_blocked_runtime_timeout(&other, secs(600)));
        // the timeout error far from the timeout (a retry loop, a different cause): no
        assert!(!is_blocked_runtime_timeout(&timeout_error(60), secs(5)));
        assert!(!is_blocked_runtime_timeout(&timeout_error(60), secs(600)));
        // a disabled timeout never gets the text
        std::env::set_var("S3DLIO_OPERATION_TIMEOUT_SECS", "0");
        assert!(!is_blocked_runtime_timeout(&timeout_error(0), secs(0)));
        assert!(!is_blocked_runtime_timeout(&timeout_error(0), secs(3)));
    }

    /// Round 1: MPI-aware sizing can compute 1 worker; the runtime that runs work futures
    /// keeps a floor of 2 (one blocking task must not starve everything else).
    #[test]
    fn the_work_runtime_never_gets_fewer_than_two_workers_from_sizing() {
        let _guard = crate::test_env::lock();
        let _env = crate::test_env::EnvRestore::capture(&[
            "S3DLIO_RT_THREADS",
            "S3DLIO_RT_THREADS_UNSAFE",
            "OMPI_COMM_WORLD_SIZE",
            "PMI_SIZE",
            "WORLD_SIZE",
        ]);
        let _hint = crate::test_env::AtomicRestore::capture(&CONCURRENCY_HINT);
        let _limit = crate::test_env::AtomicRestore::capture(&RT_THREADS_LIMIT);
        std::env::remove_var("S3DLIO_RT_THREADS");
        std::env::remove_var("S3DLIO_RT_THREADS_UNSAFE");
        CONCURRENCY_HINT.store(0, Ordering::Relaxed);
        RT_THREADS_LIMIT.store(1, Ordering::Relaxed);
        assert!(get_runtime_threads() >= 2);
        RT_THREADS_LIMIT.store(0, Ordering::Relaxed);
        std::env::set_var("OMPI_COMM_WORLD_SIZE", "4096");
        assert!(get_runtime_threads() >= 2);
    }

    /// The I/O-owner runtime exists, is separate from the global runtime, and has its own threads.
    #[test]
    fn the_io_runtime_is_a_separate_runtime() {
        let io = io_rt_handle();
        assert_ne!(io.id(), global_rt_handle().id());
        let worker = std::sync::mpsc::channel();
        let tx = worker.0;
        io.spawn(async move {
            tx.send(std::thread::current().name().map(str::to_string))
                .ok();
        });
        let n = worker.1.recv_timeout(Duration::from_secs(5)).expect("ran");
        assert_eq!(n.as_deref(), Some("s3dlio-io-worker"));
    }
}
