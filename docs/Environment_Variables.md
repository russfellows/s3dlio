# s3dlio Environment Variables Reference

This document provides a comprehensive reference for all environment variables supported by s3dlio v0.7.5+.

## `.env` files (`S3DLIO_LOAD_DOTENV`)

s3dlio can read a `.env` file (`NAME=value` lines) into the process environment. Whether it does is
decided by ONE switch, read from the **real process environment** (never from a `.env` file) once per
process:

| `S3DLIO_LOAD_DOTENV` | Effect |
|----------------------|--------|
| `1`, `true`, `yes` or `on` (any case) | Load `.env` from the working directory. As `dotenvy` has always done here, the nearest parent directory that contains a `.env` is used if the working directory has none. |
| `0`, `false`, `no` or `off` (any case) | Never load a `.env` file. No log line, no hint. |
| any other non-empty value | A file path: load exactly that file. A path that cannot be read is logged as a warning (`s3-cli` prints it on stderr, because no log subscriber exists yet when it loads the file) and nothing is loaded; the working directory's `.env` is not a fallback. |
| unset or empty | The default of the running program, below. |

Only the spellings above are booleans; any other value is a file path.

### Defaults

| Program | Default | |
|---------|---------|--|
| `s3-cli` | `1` (on) | CLI users keep the convenience; the file is loaded at start-up, before the command line is parsed and before any client exists. |
| Library: Rust crate, Python package (`import s3dlio`) | `0` (off) | A `.env` in whatever directory the host process was started from would silently change credentials, endpoints and every other `S3DLIO_*` / `AWS_*` setting of the whole process. When a `.env` exists (in the working directory or a parent) but is not loaded because of this default, one INFO line is logged, naming `S3DLIO_LOAD_DOTENV` and `s3dlio::dotenv::load_env_file`, and the error for missing S3 credentials ("Missing AWS_ACCESS_KEY_ID ...") carries the same hint, which is how a Python user sees it. An explicit `0` logs nothing and adds nothing to the error. |

Changed in 0.9.128 (#243): library use used to load `.env` implicitly at the first S3 client build.
Set `S3DLIO_LOAD_DOTENV=1` (or a path) to keep that behaviour.

### Which variables, and precedence

- **Any** environment variable can come from the file: `AWS_*`, `S3DLIO_*`, `AZURE_*`,
  `GOOGLE_*`, `RUST_LOG` and so on. (`S3DLIO_LOAD_DOTENV` itself cannot: it decides whether the file
  is read at all.)
- **The real environment wins.** A variable that is already set (exported in the shell, set by the
  parent process, or set by the application before s3dlio ran) is **never overridden** by the file.
  The file only provides the variables that are missing.
- *When* the file is read: once per process, at the first of these, which is before s3dlio reads any
  setting (so `S3DLIO_RT_THREADS`, the writer-side `S3DLIO_OPLOG_*` settings (the op-log reader's
  `S3DLIO_OPLOG_READ_*` are not covered, see the recorded limits below), `S3DLIO_ENABLE_RANGE_OPTIMIZATION`,
  `S3DLIO_RANGE_THRESHOLD_MB`, `AWS_ENDPOINT_URL`, `AWS_REGION` ... all see the file's values):

  | Program | The file is read at |
  |---------|---------------------|
  | `s3-cli` | start-up, before the command line is parsed and before the Tokio runtime is built |
  | Python | `import s3dlio`: the native module's initialisation, the first thing it does. `s3dlio/torch.py` imports the native module before `torch`, so the file is loaded before s3dlio's own torch import. A `torch` (or anything else) that the application imported **before** `import s3dlio` has already run: torch-side settings are not covered. |
  | Rust | the first use of any entry point that reads or changes a setting: the global runtime, `configure_thread_pools`, `store_for_uri*`, an S3 / Azure / GCS client, the S3 dataset constructors, `Logger::new`, the process-wide endpoint and `set_s3_endpoint_override`, a bucket or container listing, the Arrow backend set-up, the public HTTP-client builders (`reqwest_client::build_smithy_http_client`, `build_reqwest_http_client*`), the public setting readers in `constants` (`H2WindowConfig::from_env`, `connect_timeout_secs`, `max_retry_attempts`, `mpi_world_size`, `mpi_aware_thread_budget`, `effective_thread_budget`), `MultiEndpointStore::new` / `from_config`, `AzureConfig::default`, and the latched knobs (`S3DLIO_UNSIGNED_PAYLOAD`, `S3DLIO_SKIP_HEAD`, `S3DLIO_ENABLE_RANGE_OPTIMIZATION`, `S3DLIO_RANGE_THRESHOLD_MB`, `S3DLIO_SIZE_CACHE_TTL_SECS`, `S3DLIO_GCS_RAPID`) |

  **What this does not promise.** s3dlio cannot know whether its host is multi-threaded. A Python
  application, an inference server or a Rust program may already have threads when it first calls
  s3dlio, and setting an environment variable is not safe against another thread that is inside C
  `getenv` at that moment. Only `s3-cli` loads the file as its first act on its main thread, with no
  other thread running. A host that needs the file's values, or a race-free environment, before its own
  threads start should load the file (or set the real environment) at the very start of the process.
  Forked children inherit the parent's resolved policy and the file it already loaded: set the switch
  before importing s3dlio and forking, or use a freshly spawned process when the policy must differ.

  **Recorded limits (not covered by the file).**
  - The one-time warning about the retired `S3DLIO_S3_ENDPOINT_HINT_TLDS` variable is read on the first
    URI classification, before the file is applied: a value that only the file carries never produces
    that warning if classification is the first s3dlio call. Warning only; no setting is affected.
  - The separate `s3dlio-oplog` crate (`OpLogStreamReader::from_file`: `S3DLIO_OPLOG_READ_BUF`,
    `S3DLIO_OPLOG_READ_CHUNK_SIZE`) has no access to s3dlio's file policy and reads the real environment
    only.
  - Python helpers that read `os.environ` directly (`s3dlio.integrations.dlio` multipart configuration,
    `s3dlio.compat.s3torchconnector`) see the interpreter's start-up copy, not variables the file
    supplied (see the `os.environ` note below).
  - `reqwest_client::build_reqwest_http_client_with_ca` (and `build_reqwest_http_client`,
    `warmup_connection_pool`, which call it) apply the policy first like the other public builders, but
    that protocol choice (HTTP/2 over TLS) has no automated first-call test.

  (Python's `os.environ` is a copy taken when the interpreter starts, so it does not show variables
  that s3dlio loads from the file; s3dlio and other native code read the real process environment.)
  Python users can also load the file themselves **before** `import s3dlio` (see below). An application
  that needs the file's values before its own first call into s3dlio should load it first thing:

```rust
// Rust: load a specific file explicitly; variables that are already set are kept.
s3dlio::dotenv::load_env_file("/etc/myapp/s3dlio.env")?;
```

```python
# Python: use python-dotenv (or set os.environ yourself) BEFORE importing s3dlio,
# or run the process with S3DLIO_LOAD_DOTENV=/etc/myapp/s3dlio.env
from dotenv import load_dotenv
load_dotenv("/etc/myapp/s3dlio.env")
import s3dlio
```

```bash
S3DLIO_LOAD_DOTENV=1 python train.py                        # the working directory's .env
S3DLIO_LOAD_DOTENV=/etc/myapp/s3dlio.env python train.py    # exactly that file
S3DLIO_LOAD_DOTENV=0 s3-cli ls s3://bucket/                 # s3-cli without reading .env
```

## HTTP Client & Performance Optimization

### Redirect Following (for AIStore and other S3-compatible services that use 3xx redirects)
| Variable | Default | Description |
|----------|---------|-------------|
| `S3DLIO_FOLLOW_REDIRECTS` | `0` | Enable 3xx redirect following (`1`, `true`, `yes`, `on`, or `enable`). Required for NVIDIA AIStore (HTTP 307 routing). Disabled by default because the AWS SDK intentionally does not follow cross-host redirects. |
| `S3DLIO_REDIRECT_MAX` | `5` | Maximum redirect hops to follow per request. Set to a lower value to detect redirect loops sooner. |

### HTTP Client Control
| Variable | Default | Description |
|----------|---------|-------------|
| `S3DLIO_H2C` | `0` (HTTP/1.1) | HTTP/2 cleartext (h2c) mode for `http://` endpoints. **Default (unset or `0`)** = HTTP/1.1. **`1`** (or `true`, `yes`, `on`, `enable`) = force h2c prior-knowledge, no fallback — use for storage systems that require HTTP/2 on their `http://` API endpoint. **`auto`** = probe h2c on the first plain-HTTP connection and fall back to HTTP/1.1 if rejected (pre-v0.9.92 behaviour). Has no effect on `https://`; use `S3DLIO_HTTPS_H2` for that. |
| `S3DLIO_HTTPS_H2` | `0` (HTTP/1.1) | **New in v0.9.108.** HTTP/2 mode for `https://` endpoints (opt-in). **Default (unset or `0`)** = HTTP/1.1 (reqwest builder calls `.http1_only()`, ALPN advertises only `http/1.1`). **`1`** (or `true`, `yes`, `on`, `enable`) = allow HTTP/2 over TLS ALPN — reqwest advertises `["h2", "http/1.1"]` and the server picks. **BREAKING CHANGE from v0.9.106**: previously `https://` unconditionally negotiated HTTP/2 via ALPN. That is now off by default; opt in via this variable or `S3DLIO_ENABLE_HTTP2`. |
| `S3DLIO_ENABLE_HTTP2` | `0` | **New in v0.9.108.** Master switch: when set to `1` (or `true`, `yes`, `on`, `enable`), opts in to HTTP/2 on **both** `http://` (equivalent to `S3DLIO_H2C=1`) and `https://` (equivalent to `S3DLIO_HTTPS_H2=1`). Convenience for callers who want HTTP/2 wherever it's available without setting two variables. Precedence is `OR`: this switch cannot *disable* H2 on a scheme where the per-scheme var already enabled it, but both defaults are already "off" so that's harmless. |
| `S3DLIO_IO_THREADS` | `2` | Worker threads of s3dlio's I/O-owner runtime (#303), the small runtime that owns every pooled connection's sockets, timers and connection tasks for S3, Azure and GCS. 2 measured best for a single large stream (5.2 vs 3.9 GB/s at 16 threads) and equal for parallel streams; raise it only if very large aggregates (many parallel TLS streams, more than a few GB/s) saturate it. |
| `S3DLIO_POOL_MAX_IDLE_PER_HOST` | unlimited | Maximum idle connections kept in the reqwest connection pool per host. Default changed to unlimited in v0.9.92: previously 32, which caused TCP connection churn at concurrency levels above 32 (each worker paid a full handshake penalty when the pool was full). Idle connections are still evicted after `S3DLIO_POOL_IDLE_TIMEOUT_SECS` seconds. Set to a positive integer to impose a hard ceiling. |
| `S3DLIO_POOL_IDLE_TIMEOUT_SECS` | `90` | Seconds before an idle pooled connection is closed. |
| `S3DLIO_H2_ADAPTIVE_WINDOW` | `1` (enabled) | HTTP/2 flow-control window mode. **`1`** (or `true`, `yes`, `on`) = adaptive (BDP estimator): hyper measures bandwidth-delay product via H2 PINGs and auto-tunes the window from 64 KB up to hundreds of MiB. Best for most workloads. **`0`** = static windows controlled by `S3DLIO_H2_STREAM_WINDOW_MB` / `S3DLIO_H2_CONN_WINDOW_MB`. Applied whenever HTTP/2 is enabled (either scheme). |
| `S3DLIO_H2_STREAM_WINDOW_MB` | `4` | HTTP/2 per-stream flow-control window in MiB (static mode only, i.e. `S3DLIO_H2_ADAPTIVE_WINDOW=0`). Clamped to 256 MiB maximum. |
| `S3DLIO_H2_CONN_WINDOW_MB` | `4×stream` | HTTP/2 connection-level flow-control window in MiB (static mode only). Defaults to 4× `S3DLIO_H2_STREAM_WINDOW_MB`, capped at 256 MiB. |

### HTTP protocol selection (both schemes)

Since v0.9.108 (issue #148), HTTP/2 is **opt-in on every scheme**. HTTP/1.1 is the default.
The reversal reflects benchmarking evidence that HTTP/2 is often slower than HTTP/1.1 for
S3-style object-storage workloads, due to single-connection flow-control constraints even
with adaptive windows.

Precedence: H2 is enabled for scheme *S* iff `(per-scheme var for S is truthy) OR (master
switch is truthy)`.

```bash
# Default (nothing set) — HTTP/1.1 everywhere
AWS_ENDPOINT_URL=https://storage-host:9443 s3-cli stat s3://bucket/key

# Opt in to h2c on http:// only
S3DLIO_H2C=1  AWS_ENDPOINT_URL=http://storage-host:9000 s3-cli put s3://bucket/prefix -n 100

# Opt in to HTTP/2 on https:// only (restores pre-v0.9.108 default)
S3DLIO_HTTPS_H2=1  AWS_ENDPOINT_URL=https://storage-host:9443 s3-cli download -r s3://bucket/dataset/ /data/
# Note: a recursive download keeps each object's key path relative to the listing base
# (a/x.bin and b/x.bin land in <dest>/a/ and <dest>/b/); unsafe keys are refused (#284).

# Master switch — HTTP/2 on both schemes with one variable
S3DLIO_ENABLE_HTTP2=1  AWS_ENDPOINT_URL=https://storage-host:9443 s3-cli put s3://bucket/prefix -n 100
```

The negotiated protocol is reported in startup INFO logs and in the PUT summary line
(`protocol=HTTP/2` or `protocol=HTTP/1.1`).

### HTTP/2 flow-control window tuning

Applies whenever HTTP/2 is enabled — via `S3DLIO_H2C=1` (h2c), `S3DLIO_HTTPS_H2=1`
(ALPN-negotiated H2 over TLS), or the master switch `S3DLIO_ENABLE_HTTP2=1`.

#### What the three knobs actually do

Every HTTP/2 connection carries two flow-control windows at all times:

**Per-stream window** (`S3DLIO_H2_STREAM_WINDOW_MB`)
Controls how much DATA the remote peer may send on a single stream before it must stop and wait for the client to issue a `WINDOW_UPDATE` frame.  The H2 spec default is **65,535 bytes (~64 KB)** — far too small for high-throughput storage I/O.  For GET operations this window directly caps download throughput: if the server exhausts the window mid-object it stalls until we acknowledge receipt.

**Connection-level window** (`S3DLIO_H2_CONN_WINDOW_MB`)
The aggregate receive budget across *all* concurrent streams on one TCP connection.  Must be ≥ the per-stream window to be useful.  Setting a large stream window but a small connection window makes the connection window the bottleneck instead (e.g. stream = 16 MiB but conn = 4 MiB → the connection stalls after 4 MiB regardless of how many streams are open).  H2 spec default is also 65,535 bytes.

**Adaptive BDP estimator** (`S3DLIO_H2_ADAPTIVE_WINDOW`)
When enabled (the default), hyper sends periodic H2 `PING` frames, measures the round-trip time, and computes the Bandwidth-Delay Product:

```
BDP = throughput × RTT
```

It then proactively issues `WINDOW_UPDATE` frames to keep the window ≥ BDP at all times.  This eliminates stalls on any network without manual tuning.  **When adaptive mode is ON, both static size variables (`S3DLIO_H2_STREAM_WINDOW_MB` and `S3DLIO_H2_CONN_WINDOW_MB`) are completely ignored — reqwest/hyper overrides them.**

#### GET vs PUT behaviour

- **GETs**: the window governs how much response data the server may send before the client acknowledges.  A 64 KB default window on a 100 Gb/s LAN limits a single stream to ~64 KB per RTT (~64 KB ÷ 0.1 ms = ~640 MB/s maximum per stream before stalling).  Adaptive mode eliminates this cap automatically.
- **PUTs**: the server's *own* advertised window (not these settings) controls how much of the request body we can send.  These client-side variables affect only how quickly we receive the `200 OK` response body (~200 bytes), so they have negligible impact on upload throughput.  Nevertheless, a large window still avoids any framing stalls in bidirectional scenarios.

#### When to use static mode

Use `S3DLIO_H2_ADAPTIVE_WINDOW=0` when you need:
- **Reproducible benchmarks** — adaptive mode changes window sizes mid-run; static windows keep the protocol behaviour constant across runs.
- **Known network characteristics** — if BDP is measured and fixed (e.g. 10 GbE at 0.1 ms RTT ≈ 125 KB), you can set windows exactly.
- **Adaptive-mode overhead avoidance** — each PING adds a small round-trip; on very-low-latency (<< 0.1 ms) local connections the overhead is sometimes visible.

For all other workloads, leave adaptive ON (the default).

```bash
# Default: adaptive BDP estimator (recommended for most workloads)
S3DLIO_H2C=1 s3-cli download -r s3://bucket/large-dataset/ /data/

# Static windows — useful for reproducible benchmarks
S3DLIO_H2C=1 S3DLIO_H2_ADAPTIVE_WINDOW=0 \
  S3DLIO_H2_STREAM_WINDOW_MB=16 \
  S3DLIO_H2_CONN_WINDOW_MB=64 \
  s3-cli download -r s3://bucket/large-dataset/ /data/

# High-throughput static config (many large objects, low-latency network)
S3DLIO_H2C=1 S3DLIO_H2_ADAPTIVE_WINDOW=0 \
  S3DLIO_H2_STREAM_WINDOW_MB=64 \
  s3-cli put s3://bucket/prefix/ -n 500
```

### Tokio Runtime Configuration
| Variable | Default | Description |
|----------|---------|-------------|
| `S3DLIO_RT_THREADS` | `max(4, cores)`, scaled by concurrency hint up to `cores * 4` | Number of Tokio runtime worker threads.  May be further bounded by `configure_tokio_threads()` for MPI-aware per-process budgets.  Note: the historical "capped at 32" docstring referred to the pre-v0.9.92 ceiling that was removed when the auto-scaling formula was rewritten.  **Sanity clamp (new in v0.9.112):** values below `RT_THREADS_LIMIT/4` (where `RT_THREADS_LIMIT` is set by `configure_thread_pools`, auto-called at import time to the MPI-aware per-process budget) are treated as downstream miscomputation and clamped up to `RT_THREADS_LIMIT` — building a 1-worker Tokio runtime silently serializes all concurrent multipart uploads (~10× throughput loss), and the DLIO unet3d datagen bottleneck was traced to exactly this pattern (DLIO's `ObjStoreLibStorage.__init__` computes `S3DLIO_RT_THREADS = write_threads * 1.5`, and with Hydra's default `write_threads=1` that resolves to `1`).  Set `S3DLIO_RT_THREADS_UNSAFE=1` to bypass the clamp.  A stderr warning is printed the first time the clamp fires so operators can spot the miscomputation. |
| `S3DLIO_RT_THREADS_UNSAFE` | `0` | **New in v0.9.112.** Bypass the `S3DLIO_RT_THREADS` sanity clamp.  Set to `1` (or `true`, `yes`, `on`, `enable`) when you genuinely want a small worker count — e.g. running s3dlio's own single-threaded test suite, or a fault-injection scenario.  Under normal use leave unset. |

### Fork safety (#297)
| Variable | Default | Description |
|----------|---------|-------------|
| `S3DLIO_FORK_WARN` | on | A process that was forked after s3dlio had been used prints ONE line on stderr the first time it abandons inherited state (runtime, thread pools, connections) and builds fresh ones. Set to `0` (or `false`, `no`, `off`) to silence it. Read when the line would be printed, so a worker can set it in `os.environ` before its first s3dlio call. It has no other effect: the child behaves the same either way. |

### Connection Timeouts and Retries
| Variable | Default | Description |
|----------|---------|-------------|
| `S3DLIO_CONNECT_TIMEOUT_SECS` | `20` | TCP connect timeout in seconds.  Covers only the SYN → SYN-ACK handshake.  Honored by both the reqwest transport and the AWS SDK `TimeoutConfig` layer (unified in v0.9.102).  Default bumped from 10 s to 20 s in v0.9.102 after mlcommons/storage#506 showed the previous 5 s SDK-layer ceiling was the trigger for cold-start dispatch failures.  Raise further (e.g. `30` or `60`) for extreme fan-out scenarios where the endpoint's TCP accept queue is briefly saturated by thousands of concurrent connects. |
| `S3DLIO_OPERATION_TIMEOUT_SECS` | `60` | Full request/response cycle timeout in seconds (excluding the connect handshake).  60 s is sufficient for ~6 GB at 100 MB/s and ~60 GB at 1 GB/s.  Raise for very large single objects or slow networks. |
| `S3DLIO_MAX_RETRY_ATTEMPTS` | `3` | Maximum number of attempts (1 initial + N−1 retries) per operation before propagating the error.  Governs **two** retry layers: (a) the AWS SDK's own retry (matches the SDK's default) which covers `send()`-phase failures such as connect / dispatch errors, and (b) since v0.9.108 (issue #148 Phase 4) the shared `retry_get_body` helper which covers **body-transfer** failures — once the reqwest connector streams response bodies to the SDK (`SdkBody::from_body_1_x`), smithy's retry no longer covers errors that surface while the caller consumes the streaming body, so a bounded-linear-backoff retry loop with the same attempt budget is applied at four caller sites (`S3Ops::get_object`/`get_object_range`, `S3ObjectStore::get`/`get_range` direct-client paths, and the range-chunk task inside `concurrent_range_get_impl`).  Set to `1` for **fast-fail at warmup** (no retries; surface a dispatch failure in one connect budget instead of three) — useful for debugging mlcommons/storage#506-style cold-start issues.  Set to `5` or higher to ride out flaky-network bursts.  Clamped to a minimum of 1; the SDK rejects 0.  Which loops honour the transient-only rule (issue #240): the shared `retry_get_body` helper -- used by `S3Ops::get_object` / `get_object_range`, the direct-client paths of `S3ObjectStore::get` / `get_range` (every per-endpoint store), and the global-client ranged GET helper in `s3_utils` -- and the inline per-chunk loop of the concurrent range GET (`get_object_concurrent_range_async`).  Both retry only connection/dispatch errors, timeouts, 5xx, 408, 429, S3 throttling and transient codes (`SlowDown`, `RequestTimeout`, `InternalError`, `ServiceUnavailable`, `ExpiredToken`, `RequestExpired`, `OperationAborted`, ...), and body-transfer (streaming) errors; a definite client error such as 404 `NoSuchKey`, 403 `AccessDenied` or 412 is returned after one request with no backoff.  Errors that cannot be classified are retried.  The AWS SDK's own retry layer (a) is unchanged and not covered by this rule. |

### Borrowed Python buffers: completion barrier

| Variable | Default | Description |
|---|---|---|
| `S3DLIO_EXPORT_QUIESCE_TIMEOUT_SECS` | `30` | How long `put_bytes` waits, after the store finished, for every native reader of the caller's buffer to let go before it gives up and raises `s3dlio.ExportStillReferencedError` (the buffer then stays pinned: do not reuse it). The awaitable of `put_bytes_async(borrow=True)` never completes while a reader remains: at every missed deadline it emits a `RuntimeWarning`, counts it (`_put_export_stats()["quiesce_timeouts"]`) and keeps waiting. Since v0.10.0 the same period applies to `get_into_async` (the caller's destination buffer) and `head_async`: their awaitables never complete while a native writer or request of the call remains, and warn and count at every missed deadline in the same way. Also, since v0.10.0 (stage G): the blocking `put_many`, the checkpoint save calls (`save_checkpoint`, `save_distributed_shard`, `PyCheckpointStore.save`, `PyCheckpointWriter.save_distributed_shard`, `PyCheckpointStream.write_chunk`) and `MultipartUploadWriter.close()` / `abort()` / `__exit__` wait this long for every native reader of your buffers to let go and then raise `s3dlio.ExportStillReferencedError` (the buffers stay pinned); the awaitables of `put_many_async` and the `MultiEndpointStore` writes never complete while a reader remains, as for `put_bytes_async`. Fractions allowed (minimum 0.001); unusable values select the default. The blocking wait is not interruptible by signals. |
| `S3DLIO_UNSIGNED_PAYLOAD` | `false` | `1`/`true`/`yes`/`on`/`enable` = send `x-amz-content-sha256: UNSIGNED-PAYLOAD` instead of hashing every S3 PUT body with SHA-256. Removes a data-integrity check: use only against trusted, internal endpoints. It also changes `MultipartUploadWriter.write()`: the size from which a write is borrowed (not copied) is 2 KiB for an unsigned upload and the part size for a signed one, and an unsigned part that spans two writes is sent without a gather copy (v0.10.0). |

### Recycled buffers (the buffer reserve)

A new large buffer costs a page fault for every page of it, more than reading into it. Up to 32 MiB (less three pages)
glibc's allocator reuses freed memory by itself, and s3dlio leaves it to that. A larger buffer it maps anew every time,
so those, up to 64 MiB, are kept when dropped and given to the next buffer of a near size (classes of 32, 40, 48, 56 and
64 MiB): whole-object and range reads that go into one buffer, and generated data. Reads assembled from ranges (the range
engine, the concurrent ranged S3 download, ranged Azure reads), the `direct://` bounce pool and `BufferPool` do not use
it, and a buffer over 64 MiB is mapped anew each time, as a `Vec` of its size is. With another allocator than glibc
everything is as correct; speed depends on that allocator. It never blocks: an empty or busy reserve means an ordinary
allocation, so results you keep are yours for as long as you like. A small slice kept of a large result still keeps all
of that buffer alive. A recycled buffer's old content is never readable.

**What it can hold.** Memory in use is what you hold. Memory kept idle is at most the bound below **in each process**:
64 worker processes can keep 64 times it. What has been idle for 5 s is freed and handed back to the system, also when
the process makes no further call (a thread named `s3dlio-reserve` does it and ends when nothing is idle; in a forked
child the next buffer made or dropped starts its own). Where many processes run on one machine, lower the bound so that
their number times it is what you can spare. Rust: `memory::buffer_reserve_stats()`, and
`memory::set_buffer_reserve_limit()`, which frees the excess at once.

| Variable | Default | Description |
|---|---|---|
| `S3DLIO_BUFFER_RESERVE_MB` | the smaller of `1024` and 1/32 of the memory: the machine's, or the smallest limit of the process's control group and those above it (`memory.max`, `memory.high`; v1 `memory.limit_in_bytes`) | MiB of dropped buffers kept for reuse, per process. `0` turns recycling (and the huge-page request of the reserve) off. Read once, at first use. |

### Direct I/O (`direct://`) shared bounce-buffer pool

O_DIRECT needs page-aligned memory. A `direct://` PUT whose source address is already page-aligned (pinned
buffers, the result of a `direct://` GET) is written straight from the caller's memory in one `write` per at most
2 GiB: no copy, no pool. Every other transfer is copied through **warm, reused, page-aligned bounce buffers**:

* **One pool per NUMA node, shared by PUTs and GETs.** A request uses the pool of the node its thread runs on
  (`sched_getcpu` mapped through `/sys/devices/system/node/node*/cpulist`); a host with one node, no sysfs, or a
  non-Linux OS has one pool. A node's pool is created lazily on its first use: its buffers are allocated and
  first-touched on that node (an `mbind` to the node, best effort, plus first touch from a thread pinned to the
  node's CPUs) and then kept for the life of the process.
* **Ping-pong pairs.** A request that moves more than one buffer's worth leases one pair (2 buffers) for its whole duration; a smaller one leases a single buffer (see below). PUT: chunk `k+1` is copied
  into one buffer while chunk `k` is written from the other, then they swap (the write runs on a helper thread).
  GET: chunk `k+1` is read into one buffer while chunk `k` is copied out of the other into the destination.
* **Bounded POOLED memory.** The pool buffers total exactly **`nodes x pairs x 2 x size`** (default: 4 pairs x 2 x 16 MiB =
  128 MiB per NUMA node; 8 pairs / 256 MiB on a two-node host) for ALL requests in both directions, and every buffer a request leases comes from there.
  That bound covers the pooled path only; see "Outside the pooled bound" below.
* **When every pair of the node is in use** the request either **waits** (default) in strict FIFO order shared by
  PUTs and GETs, so neither direction can starve the other, or, with `S3DLIO_DIRECT_IO_BOUNCE_WHEN_BUSY=fallback`,
  uses a private buffer of one bounce size for this request (serial copy-then-I/O, no pipelining; extra memory is
  one buffer per concurrent request beyond the pool, counted in `BounceStats::fallback_live_bytes`).
* A transfer of at most one buffer leases ONE buffer; a larger one leases two, ATOMICALLY (all or none, in
  strict FIFO order: no request ever holds one buffer while waiting for another, so mixed traffic cannot
  deadlock). Leases are RAII and are owned by the blocking closure that does the I/O: a cancelled request
  can never return a buffer to the pool while a blocking write or read still uses it, and a request that is
  still WAITING when it is cancelled gives up before any I/O starts.
* **Bound of the pooled path.** With the default `wait` policy the bytes of pool buffers leased at any instant never
  exceed the cap (`nodes x pairs x 2 x size`); `BounceStats::peak_leased_bytes` records the peak at every lease, so a
  test can prove it independent of throughput. This says nothing about the allocations below.
* **Availability first when the pool cannot serve a request.** If a node's pool cannot be created (out of memory;
  retried every 30 s) or cannot give the requested alignment, the transfer does NOT fail: it takes a private per-call
  bounce buffer of up to one bounce size. Those allocations are outside the cap. They are counted
  (`direct_bounce::bounce_stats()`: `implicit_fallbacks` per direction, `implicit_fallback_bytes`, and the cause in
  `pool_unavailable` / `alignment_mismatches`) and the first one is logged; their number is bounded only by the number
  of concurrent requests.
* **Outside the pooled bound, by design:** the opt-in `fallback` buffers and the implicit ones above (each counted
  separately), the zero-padded 4 KiB tail block of a page-aligned PUT (one page per concurrent PUT), the object-sized
  aligned destination a default-mode (`direct`) GET returns, the private buffer of every `direct://` range read (sized
  to the range; ranges larger than the range pool's buffer are admitted by count only, and a store without a range pool
  allocates without admission), and the up-to-64 MiB staging buffer of every unaligned `direct://` streaming writer.
  Only the implicit and `fallback` buffers are counted. Do not read `peak_leased_bytes <= bounce_memory_cap()` as a bound on the process's
  direct-I/O memory.
* A GET can instead read straight into one fresh page-aligned buffer of the object's size (zero copies, but fresh
  page faults on every call): `S3DLIO_DIRECT_IO_GET_MODE=direct`, the current default. `pooled` sends GETs through
  the pool (warm buffers, one copy into the destination). Which is faster depends on load; the default stays
  `direct` until measured. The result of either is page-aligned memory.

| Variable | Default | Description |
|---|---|---|
| `S3DLIO_DIRECT_IO_BOUNCE_SIZE_MB` | `16` | Size of one bounce buffer in MiB, clamped to 4..=64 (`0` or unparseable selects 16). Bigger means fewer syscalls per bounced object; the memory cap grows with it. It does not change the size of a page-aligned (zero-copy) transfer. |
| `S3DLIO_DIRECT_IO_BOUNCE_PAIRS_PER_NODE` | `4` | Ping-pong pairs (2 buffers each) per NUMA node, 1..=64 (`0` or unparseable selects 4). More pairs let more requests use warm buffers at once, at `2 x size` more memory per pair per node. |
| `S3DLIO_DIRECT_IO_BOUNCE_WHEN_BUSY` | `wait` | `wait` (FIFO across PUTs and GETs) or `fallback` (private one-buffer fallback), see above. |
| `S3DLIO_DIRECT_IO_GET_MODE` | `direct` | `direct` (fresh aligned buffer, zero copies) or `pooled` (through the shared pool). Applies to the allocating `get` only: the caller-buffer `get_into` (#295) never allocates a buffer of the object's size, so it reads an aligned destination straight into it and sends an unaligned one (or the sub-alignment tail) through the shared pool whatever this says; the pool is tuned by the three `S3DLIO_DIRECT_IO_BOUNCE_*` variables above. |
| `S3DLIO_DIRECT_IO_UNALIGNED` | `warn` | What `direct://` does with memory of the caller's that does not start on a page, given to `put` (or `put_multipart`) or `get_into`, whatever its size, and what `generate_into_buffer` does with such a buffer. `warn`: use it (one copy through aligned memory) and warn once per process: a `tracing` WARN, or one line on stderr when nothing takes WARN (Python without `init_logging()`). `allow`: use it silently. `error`: refuse before any I/O (`memory::UnalignedBuffer` in Rust, `ValueError` from `generate_into_buffer`, `RuntimeError` otherwise in Python); the destination is untouched and an existing object is neither truncated nor replaced. An aligned start with a partial last page is not unaligned. Rust: `FileSystemConfig::unaligned_buffers`, which the constructors fill from this variable. A program can ask what happened: see the Python API guide, "Zero-Copy Data Flow". |

The default pool shape is **4 pairs x 16 MiB per NUMA node** (128 MiB per node, the same budget as the earlier 1 pair x 64 MiB). It is provisional: chosen from a discrete-event model of the pool, not from a hardware measurement, and to be confirmed with native counters on hardware. The model's advantage is for unaligned (bounced) scenarios, for example a high-concurrency mix of unaligned PUTs, where it estimates roughly 42 GB/s for 4 x 16 MiB against roughly 18 GB/s for 1 x 64 MiB at the same budget; page-aligned controls use no bounce memory and tie. A bounced object larger than 16 MiB takes more, smaller writes or reads than with a 64 MiB buffer (page-aligned transfers are unchanged). To restore the earlier shape set `S3DLIO_DIRECT_IO_BOUNCE_SIZE_MB=64` and `S3DLIO_DIRECT_IO_BOUNCE_PAIRS_PER_NODE=1`.

**Small objects and `min_io_size` (#296).** Every byte of a `direct://` PUT, streaming write, GET and `get_into` uses
O_DIRECT, however small the object is. An object (or the final partial block of a stream) shorter than one alignment unit
(4 KiB) is written zero-padded to a whole block from an aligned bounce buffer and then truncated back to its exact size;
it is read with one O_DIRECT read of the rounded-up size. With `sync_writes` (`high_performance()`) the whole-buffer PUT
makes the truncate durable with an fsync after it (O_SYNC covers the write, not the truncate), as the streaming writer
does with its one fsync, so a returned PUT never leaves a zero-padded object after a crash.

`FileSystemConfig::min_io_size` (a Rust API field, not an environment variable) is no longer a "go buffered below this"
threshold by default: it is an explicit opt-out that defaults to 0, meaning "never". It applies ONLY to the whole-object
operations `put`, `get` and `get_into`; the streaming `DirectIOWriter` always uses O_DIRECT for every byte, including its
tail. **There is no buffered fallback (#318):** where O_DIRECT is refused or fails, the operation returns the OS error
(`O_DIRECT write failed for /x/y: ...`). Use `file://` on such a file system. A failed direct PUT can leave an empty or
partial file.

**Alignment.** Buffers, lengths and file offsets of direct transfers are whole pages: `FileSystemConfig::alignment` is
raised to at least the system page size, and every O_DIRECT call is checked before it is sent.

**Small transfers do not use the bounce pool.** A transfer whose padded size is at most 64 KiB (a small PUT, a small
`get_into`, the sub-block tail of a larger one) uses its own per-call aligned buffer: it never leases a pool pair, never
waits, and does not queue behind bulk transfers, so small-file create/read concurrency (mdtest-style) is not capped by
`S3DLIO_DIRECT_IO_BOUNCE_PAIRS_PER_NODE`. They are counted in `bounce_stats().small_private` (`[put, get]`);
`bounce_stats().waiting` is the live pool queue depth. Larger bounced transfers use the pool as described above.

The streaming `direct://` writer (`DirectIOWriter`) stages up to 64 MiB in its own aligned buffer; a page-aligned
chunk bypasses it. Before v0.9.128 `direct://` wrote and read 4 KiB per system call (issue #244).

## Data Integrity: Write Verification and Retry (v0.9.104+, opt-in as of v0.9.106)

s3dlio can guard object writes with a HEAD verification step and automatic retry: corrupt or truncated objects are detected immediately after the write, deleted, and re-uploaded without requiring any action from the caller.  This protects against backends that return a successful PUT / CompleteMultipartUpload response for an object that is not actually fully or durably stored (see mlcommons/storage#593) — a server-side contract violation observed on some S3-compatible backends (e.g. AIStore) under certain conditions.

**Disabled by default as of v0.9.106.**  HEAD-after-write verification adds one extra round-trip per object.  For benchmark workloads writing many small objects this can meaningfully reduce measured throughput, and every other major S3 client library (e.g. the AWS CRT-based connectors) trusts the server's success response without a follow-up HEAD.  s3dlio now matches that default: a single PUT (or a single CompleteMultipartUpload), no extra round-trip, relying on `S3DLIO_MAX_RETRY_ATTEMPTS` (SDK layer) to cover transient network failures.  Set the verify flags below to opt back into the HEAD-verify-retry behavior on backends where silent truncation has actually been observed.

**Two independent layers, two independent verify flags** — single-part PUT is handled entirely inside the Rust library; multipart upload verification is also in the Rust library, but multipart *retry-the-whole-upload* orchestration is handled by the DLIO Python integration layer.  You can enable verification for one path and not the other.

### Single-Part PUT — Rust library layer

These variables are read by `put_bytes()` / `put_bytes_async()` inside the s3dlio Rust library.  They apply to **every** call to those functions regardless of the calling application.

| Variable | Default | Allowable values | Description |
|----------|---------|-----------------|-------------|
| `S3DLIO_PUT_VERIFY` | `false` | `1`/`true`/`yes`/`on` (case-insensitive) = enabled; anything else / unset = disabled | Opt-in master switch for single-part write verification.  When `false` (default), `put_bytes()` issues a single PUT and returns — no HEAD, no extra round-trip, matching the cost of every other S3 client library.  When `true`, the HEAD-verify-retry behavior below is active. |
| `S3DLIO_PUT_MAX_RETRIES` | `3` | Integer ≥ 1 | **Only takes effect when `S3DLIO_PUT_VERIFY=true`.**  Total PUT attempts (1 initial + N−1 retries) before `put_bytes()` raises an error.  After each attempt the library issues a HEAD request and compares the reported byte count with the expected size.  On mismatch the truncated object is deleted before the next attempt so the retry always writes to a clean slot.  **`1`** = no retries (fail-fast — useful in tests to surface corruption immediately).  **`5`+** = extra resilience against flaky networks.  Non-numeric or < 1 values are silently treated as `3` (the default). |
| `S3DLIO_PUT_RETRY_DELAY_MS` | `1000` | Integer ≥ 0 (milliseconds) | **Only takes effect when `S3DLIO_PUT_VERIFY=true`.**  Milliseconds to wait between PUT retry attempts.  Applies to both network-error retries and size-mismatch retries.  **`0`** = back-to-back retries with no sleep (useful in unit/integration tests where the backend is local and instant).  **`5000`+** recommended on unreliable WAN links to give the storage backend time to recover.  Non-numeric values are silently treated as `1000`. |

> **`file://` and `direct://` bypass:** local stores have OS-level write durability so the HEAD verification round-trip is skipped entirely for those URI schemes, regardless of `S3DLIO_PUT_VERIFY`.

> **Debug tracing:** set `RUST_LOG=s3dlio=debug` to see per-attempt PUT and HEAD trace lines including URI, byte counts, and attempt numbers (only emitted when verification is enabled).

```bash
# Default: single PUT, no verification, no extra round-trip.
# No action needed — this is the out-of-the-box behavior.

# Opt in to write verification with default retry settings (3 attempts, 1s delay).
export S3DLIO_PUT_VERIFY=true

# Opt in, fast-fail for tests and debugging: one attempt, no delay.
export S3DLIO_PUT_VERIFY=true
export S3DLIO_PUT_MAX_RETRIES=1
export S3DLIO_PUT_RETRY_DELAY_MS=0

# Opt in, maximum resilience for unreliable WAN or overloaded cluster.
export S3DLIO_PUT_VERIFY=true
export S3DLIO_PUT_MAX_RETRIES=5
export S3DLIO_PUT_RETRY_DELAY_MS=5000

# Enable per-attempt debug trace for all s3dlio operations.
export RUST_LOG=s3dlio=debug
```

### Multipart Upload — Rust verification + DLIO Python retry orchestration

`S3DLIO_MPU_PUT_VERIFY` is read by the s3dlio Rust library's multipart coordinator (`MultipartUploadWriter`).  `S3DLIO_MULTIPART_THRESHOLD_MB`, `S3DLIO_MPU_MAX_RETRIES`, and `S3DLIO_MPU_RETRY_DELAY_S` are read by `ObjStoreLibStorage` in DLIO (`dlio_benchmark/storage/obj_store_lib.py`) and apply only when DLIO is the calling application (i.e., training data generation / upload via `--storage-library s3dlio`).

| Variable | Layer | Default | Allowable values | Description |
|----------|-------|---------|-----------------|-------------|
| `S3DLIO_MPU_PUT_VERIFY` | Rust | `false` | `1`/`true`/`yes`/`on` (case-insensitive) = enabled; anything else / unset = disabled | Opt-in master switch for multipart write verification.  When `false` (default), `MultipartUploadWriter` does not issue a HEAD after `CompleteMultipartUpload`; `stored_bytes` in the result is set equal to `total_bytes` (unverified-assumed-equal).  When `true`, a HEAD confirms the stored size and a mismatch raises an error — see below for what happens next on the DLIO side. |
| `S3DLIO_MULTIPART_THRESHOLD_MB` | DLIO (Python) | `16` | Integer ≥ 0 (MiB) | Object size threshold in MiB above which DLIO switches from `put_bytes()` (single-part PUT) to `MultipartUploadWriter` (concurrent multi-part upload).  **`0`** = always use multipart (not recommended for small objects — adds MPU overhead with no throughput benefit).  Set to a very large value (e.g. `999999`) to force all writes through `put_bytes()` regardless of size.  Default 16 MiB is a good balance for MinIO with AI/ML dataset files. |
| `S3DLIO_MPU_MAX_RETRIES` | DLIO (Python) | `3` | Integer ≥ 1 | **Only meaningful when `S3DLIO_MPU_PUT_VERIFY=true`** — without it, the Rust layer never raises on a size mismatch, so this retry loop is only reached on genuine API errors (e.g. a failed `UploadPart`).  Total multipart upload attempts before DLIO raises `RuntimeError`.  On each failure DLIO calls `writer.abort()` to free the in-progress upload slot on the server, then starts a fresh `MultipartUploadWriter` for the next attempt.  Because the payload is already in memory (no disk re-read), retrying is cheap.  **`1`** = no retries (raise on the first failure — useful for debugging).  Non-numeric or < 1 values are silently treated as `3`. |
| `S3DLIO_MPU_RETRY_DELAY_S` | DLIO (Python) | `5` | Number ≥ 0 (seconds, floats accepted) | Seconds to sleep between multipart upload retry attempts.  **`0`** = back-to-back retries with no sleep (useful in unit tests).  **`30`+** recommended when the storage backend needs time to recover between attempts (e.g. after an upload quota event).  Non-numeric values are silently treated as `5`. |

```bash
# Default: no HEAD verification after CompleteMultipartUpload, no extra round-trip.
# No action needed — this is the out-of-the-box behavior.

# Opt in to multipart write verification (recommended on backends where
# silent truncation has been observed, e.g. some AIStore configurations).
export S3DLIO_MPU_PUT_VERIFY=true

# Raise the single-part/multipart threshold so only very large objects use multipart.
export S3DLIO_MULTIPART_THRESHOLD_MB=64

# Force all uploads through put_bytes (bypass MultipartUploadWriter entirely).
export S3DLIO_MULTIPART_THRESHOLD_MB=999999

# Opt in to verification with aggressive retry for unreliable storage.
export S3DLIO_MPU_PUT_VERIFY=true
export S3DLIO_MPU_MAX_RETRIES=5
export S3DLIO_MPU_RETRY_DELAY_S=30

# Opt in, fast-fail for debugging (first failure raises immediately, no sleep).
export S3DLIO_MPU_PUT_VERIFY=true
export S3DLIO_MPU_MAX_RETRIES=1
export S3DLIO_MPU_RETRY_DELAY_S=0
```

### How the two layers interact

For any single object write, exactly one path is active — the two are mutually exclusive:

- **`payload_size < S3DLIO_MULTIPART_THRESHOLD_MB MiB`** → DLIO calls `put_bytes()` → the s3dlio Rust library's `S3DLIO_PUT_*` logic runs (HEAD verify only if `S3DLIO_PUT_VERIFY=true`).
- **`payload_size ≥ S3DLIO_MULTIPART_THRESHOLD_MB MiB`** → DLIO calls `MultipartUploadWriter` → the Rust library's `S3DLIO_MPU_PUT_VERIFY` check runs after `CompleteMultipartUpload`; if it raises, DLIO's `S3DLIO_MPU_*` retry loop orchestrates the retry.

There is no double-retry: if the multipart path is active, the single-part Rust retry path is not, and vice versa.  Verification is independently configurable per path — for example, enabling `S3DLIO_MPU_PUT_VERIFY` for large checkpoint objects while leaving `S3DLIO_PUT_VERIFY` off for the high-volume small-object datagen path.

### Multipart Upload threshold — s3dlio-native DLIO integration (v0.9.109+)

The variables above apply to `ObjStoreLibStorage` (`dlio_benchmark/storage/obj_store_lib.py`, a separate file living in the DLIO_local_changes repo).  s3dlio also ships its own DLIO storage backends directly — `S3dlioStorage` (`python/s3dlio/integrations/dlio/s3dlio_storage.py`) and `S3PyTorchConnectorStorage` (`python/s3dlio/integrations/dlio/s3_torch_storage.py`) — which had their own, separately hardcoded multipart threshold with no env var override at all (mlcommons/storage#715; s3dlio issue #153 bug 3.1 / B10).  As of v0.9.109 both backends read the following, via the shared `python/s3dlio/integrations/dlio/_multipart_config.py` module:

| Variable | Default | Allowable values | Description |
|----------|---------|-----------------|-------------|
| `S3DLIO_MULTIPART_THRESHOLD_MB` | `32` | Integer ≥ 0 (MiB) | **Reuses the same variable name as `ObjStoreLibStorage` above** (different default here — 32 MiB, matching s3dlio's Rust-side `DEFAULT_S3_MULTIPART_THRESHOLD`, vs 16 MiB there — but the same env var controls both if you set it, since both backends read the identical name).  Applies to `s3://` objects only: objects of other backends always go through `put_bytes()`.  `0` = always use multipart.  Non-numeric or negative values fall back to the default. |
| `S3DLIO_MULTIPART_PART_SIZE_MB` | `32` | Integer ≥ 1 (MiB) | Part size used when the multipart path is taken.  Unlike the threshold, `0` has no valid meaning here (the upload loop would never advance) and falls back to the default, same as non-numeric or negative values. |
| `S3DLIO_MULTIPART_MAX_IN_FLIGHT` | `8` | Integer ≥ 1 | Concurrent in-flight parts per object during multipart upload.  Non-numeric or non-positive values fall back to the default. |
| `S3DLIO_DISABLE_MULTIPART` | `false` | `1`/`true`/`yes`/`on` (case-insensitive) = disabled; anything else / unset = normal threshold-based behavior | Explicit switch that forces every write through `put_bytes()` regardless of size or the threshold setting — an alternative to setting `S3DLIO_MULTIPART_THRESHOLD_MB` to an implausibly large value. |

```bash
# Lower the threshold so more objects go through multipart (e.g. for benchmarking MPU throughput).
export S3DLIO_MULTIPART_THRESHOLD_MB=8

# Always use multipart, even for tiny objects.
export S3DLIO_MULTIPART_THRESHOLD_MB=0

# Force single-PUT-only behavior regardless of object size.
export S3DLIO_DISABLE_MULTIPART=true

# Tune part size and concurrency for a high-bandwidth link.
export S3DLIO_MULTIPART_PART_SIZE_MB=64
export S3DLIO_MULTIPART_MAX_IN_FLIGHT=16
```

## Object Size Cache

Sizes learned by HEAD/stat are cached (per process for the S3 read path, per store for the
`ObjectStore` implementations) so repeat reads skip the HEAD.

| Variable | Default | Description |
|----------|---------|-------------|
| `S3DLIO_SIZE_CACHE_TTL_SECS` | `3600` | Time-to-live of the process-global S3 size cache, in seconds.  An entry older than this counts as a miss and is removed when it is next looked up. |
| `S3DLIO_SIZE_CACHE_MAX_ENTRIES` | `1048576` | Maximum number of entries in a size cache (issue #241).  When a new URI arrives at the limit the entry written longest ago (the one closest to expiry) is evicted.  A full cache costs roughly 200 bytes per entry for ~60-character URIs (200-300 MB at the default).  Read once per process, before the first cache is created; unparseable values use the default, `0` is raised to `1`.  Eviction is oldest-written-first, not least-recently-read: an epoch loop over more distinct objects than the limit gets almost no hits, so for datasets above about a million objects set this above the object count. |

## Range GET Optimization

| Variable | Default | Description |
|----------|---------|-------------|
| `S3DLIO_ENABLE_RANGE_OPTIMIZATION` | `true` (v0.9.60+) | Parallel range downloads for large S3 objects. Set to `0` to disable (e.g., for small-object or memory-constrained workloads) |
| `S3DLIO_RANGE_THRESHOLD_MB` | `32` (v0.9.60+) | Minimum object size (MB) to trigger range GET optimization |
| `S3DLIO_RANGE_CONCURRENCY` | Auto-tuned | Number of concurrent range requests for large objects. Must be at least 1: since v0.10.0 a zero (or a value above the semaphore limit) is an error naming the variable whenever an S3 range read uses it, for every object size and offset (#235) |
| `S3DLIO_CHUNK_SIZE` | Auto-calculated | Chunk size for range requests (default: 1-8 MB based on object size). Must be at least 1: since v0.10.0 a zero is an error naming the variable whenever an S3 range read uses it, for every object size and offset (#235) |
| `S3DLIO_CONCURRENT_THRESHOLD` | Auto-tuned | Threshold for enabling concurrent operations |
| `S3DLIO_SKIP_HEAD` | unset (loader default: `true`) | `1`/`true`/`yes`/`on` (case-insensitive) = force-enable the process-wide HEAD-skip latch. See [HEAD-Skip Latch](#head-skip-latch-s3dlio_skip_head) below |

### HEAD-Skip Latch (`S3DLIO_SKIP_HEAD`)

`get_object_uri_optimized_async()` (the function backing `S3ObjectStore::get()` and the
data-loader read path) decides per-object whether to issue a HEAD first to learn the
object size before choosing plain-GET vs. range-split.  Since **v0.9.100**, this decision
is gated by a **process-wide latch**, `SKIP_HEAD`, not a per-call flag:

- The `PyBytesAsyncDataLoader` / `PyDataset` loader option `"skip_head"` defaults to
  `True` — the first loader constructed in a process sets the latch, and once set it
  stays `true` for that process's lifetime (it cannot be un-set by a later loader that
  passes `"skip_head": False`).
- Setting `S3DLIO_SKIP_HEAD=1` in the environment before process startup sets the same
  latch, independent of any loader option, and **takes effect on the very first GET**
  regardless of what any individual caller's `skip_head` option says — so it overrides
  a caller/integration layer that hardcodes `skip_head=False` for some objects (e.g. to
  force range-splitting on large records from epoch 1).

```bash
# Force whole-object GETs (no HEAD) for every object, for the life of the process —
# wins over any per-loader skip_head=False set by calling code.
export S3DLIO_SKIP_HEAD=1
```

This is the more targeted lever when the only goal is "never issue a HEAD"; see
`S3DLIO_ENABLE_RANGE_OPTIMIZATION=0` below for disabling the range-split subsystem
entirely (a blunter, related but distinct setting — it also skips HEAD, but as a side
effect of turning off range-splitting rather than as the primary intent). Full
rationale and a "when to use `skip_head=False`" rule of thumb are in
[`Python_Data-Loader.md § HEAD-skip optimisation`](Python_Data-Loader.md#head-skip-optimisation).

### Range Optimization Details

**Enabled by default (v0.9.60+)**
- Range optimization is on by default; requires a HEAD request to determine object size (~10-20ms overhead)
- Objects below the threshold use a single GET request (no HEAD)
- Default threshold is 32 MB — covers most AI/ML dataset file sizes

**When to disable** (small-object or memory-constrained workloads):
```bash
# Disable range optimization (e.g., many small objects < 32 MB)
export S3DLIO_ENABLE_RANGE_OPTIMIZATION=0

# Raise the threshold instead of disabling entirely
export S3DLIO_RANGE_THRESHOLD_MB=128  # Only for very large objects

# For very large objects, aggressive parallel settings
export S3DLIO_RANGE_THRESHOLD_MB=32
export S3DLIO_RANGE_CONCURRENCY=32
export S3DLIO_CHUNK_SIZE=16777216  # 16 MB chunks
```

**Performance impact (measured with 148 MB objects):**
- Objects < threshold: Single GET request (fast path, no HEAD)
- Objects ≥ threshold: HEAD + parallel range GETs (58-76% faster for large objects)

**Actual benchmark results (16x 148 MB objects, MinIO):**

| Threshold | Time | Throughput | Speedup |
|-----------|------|------------|---------|
| Disabled (baseline) | 5.52s | 429 MB/s (0.42 GB/s) | 1.00x |
| 8 MB | 3.50s | 676 MB/s (0.66 GB/s) | 1.58x (58% faster) |
| 16 MB | 3.27s | 725 MB/s (0.71 GB/s) | 1.69x (69% faster) |
| 32 MB | 3.23s | 732 MB/s (0.71 GB/s) | 1.71x (71% faster) |
| 64 MB | 3.14s | 755 MB/s (0.74 GB/s) | 1.76x (76% faster) 🏆 |
| 128 MB | 3.22s | 735 MB/s (0.72 GB/s) | 1.71x (71% faster) |

**Key findings:**
- **32 MB default threshold** is a good balance for typical AI/ML objects (covers most dataset files)
- 16-64 MB range provides excellent performance (69-76% faster)
- Even aggressive 8 MB threshold shows 58% improvement
- HEAD overhead (~10-20ms) is well amortized by parallel download

## S3 Operation Logging

| Variable | Default | Description |
|----------|---------|-------------|
| `S3DLIO_OPLOG_LOSSLESS` | `false` | Enable lossless operation logging (higher memory usage) |
| `S3DLIO_OPLOG_BUF` | `8192` | Bounded channel capacity, in log *entries*, between the calling thread and the background writer thread. Entries are dropped once full (one stderr note per op-log session on the first drop; the exact total is in the warning `finalize_op_log()` prints), unless `S3DLIO_OPLOG_LOSSLESS=true`; `op_log_stats()` counts them (and the entries a failed writer never wrote) and says whether the log is complete. |
| `S3DLIO_OPLOG_WBUFCAP` | `262144` | `BufWriter` capacity, in *bytes*, for the op-log output file. A larger buffer flushes to disk less often. (v0.9.110: corrected from a previously-documented `4096`, which never matched the code default — see Version History.) |
| `S3DLIO_OPLOG_LEVEL` | `1` | Operation logging level (0=off, 1=basic, 2=verbose) |

## AWS Configuration

Standard AWS environment variables are also supported:

| Variable | Description |
|----------|-------------|
| `AWS_ACCESS_KEY_ID` | AWS access key |
| `AWS_SECRET_ACCESS_KEY` | AWS secret key |
| `AWS_SESSION_TOKEN` | AWS session token (for temporary credentials) |
| `AWS_REGION` | AWS region (e.g., `us-east-1`) |
| `AWS_ENDPOINT_URL` | Custom S3 endpoint URL (for MinIO or other S3-compatible storage) |
| `AWS_S3_ADDRESSING_STYLE` | How the bucket is put in S3 requests: `path` (default, `endpoint/bucket/key`), `virtual` or `auto` (`bucket.endpoint/key` where the SDK can; IP-address endpoints fall back to path style). Case-insensitive; any other value is an error. Applies to every S3 request (#315); one setting for all endpoints, no per-endpoint override. |
| `AWS_ENDPOINT_URL_S3` | S3-specific endpoint URL. Takes precedence over `AWS_ENDPOINT_URL`, as in the AWS SDK (issue #183). An empty value counts as unset. `s3-cli --endpoint-url` and Python `configure_s3(endpoint_url=...)` override both. A server named in the URI (`s3://host:port/bucket`) overrides all of them for that URI. **Limitation of the explicit override:** `s3-cli --endpoint-url` and `configure_s3(endpoint_url=...)` work by setting these variables in the running process. Mutating the process environment is not thread-safe against code that reads it through C `getenv` (libc, native libraries, other Python extension modules); s3dlio's own readers are safe. Neither the CLI nor Python `configure_s3` is guaranteed single-threaded (the CLI runs on a Tokio runtime; `configure_s3` can run after s3dlio's runtimes and other threads have started), so call it at start-up, **before the first S3 operation**: the process-wide client is built once from the environment and an override made afterwards does not change it. |
| `AWS_CA_BUNDLE` | Path to custom CA certificate bundle (standard AWS SDK name) |

### `s3://host:port/bucket/key` server-vs-bucket rule (changed in v0.9.120; issues #178, #193, #194)

The first segment of `s3://X/...` names a **server** only when it carries an
explicit port; otherwise it is **always a bucket**. One rule
(`s3dlio::s3_utils::classify_s3_first_segment`) is shared by exactly these
components, so they agree with each other:

- the URI parser (`parse_s3_uri_full`, and `parse_s3_uri` which wraps it);
- the store factory (`store_for_uri`, `store_for_uri_with_logger`,
  `store_for_uri_with_config*`);
- `MultiEndpointStore` (`new` / `from_config`);
- `s3-cli create-bucket` / `delete-bucket` and every `--endpoints` entry.

**Not covered yet.** Other code paths that accept an `s3://` URI do not call this
rule and can still ignore a server named in the URI: the Python store cache and
Python get/stat/get_many helpers (#171) and `S3ObjectStore` operations on a URI that
names a different server than the store's own (#197). Bucket create/delete
(Python `create_bucket` / `delete_bucket` / `put(should_create_bucket=True)`,
`s3-cli put --create-bucket`; #199) and `list_containers` / `s3-cli list-buckets`
(#200) do follow the rule. Until the rest are fixed, use the single-endpoint
`AWS_ENDPOINT_URL` or the paths listed above when a request must reach a
specific server.

**Strict `host:port` grammar.** A server is `host:port` or `[ipv6]:port`, where
the port is plain decimal digits from `1` to `65535` with no sign and no leading
zeros (`:09000`, `:+9000` and `:0` are errors), the bracketed content is a valid
IPv6 address, and there is no userinfo (`user@host:9000` is an error). URLs
(`http://host:9000`), ARNs and an empty first segment are rejected with a message
that says what was wrong; they are not reported as IPv6 problems.

**Host grammar.** The host of an unbracketed `host:port` is 1 to 253 characters,
each an ASCII letter, digit, `-`, `.` or `_` (`_` is kept for container-style
names such as `minio_1`), with no empty label (no leading or trailing `.`, no
`..`). Everything else is an error that names the offending character and the
grammar: `/`, `\`, whitespace, control characters, `%`, `?`, `#`, `;`, non-ASCII
text, and `@` (userinfo). This is checked before any endpoint URI is built, so a
host can never change how `s3://host:port/bucket/key` is split: `--endpoints
node/prefix:9000` is rejected instead of producing `s3://node/prefix:9000/...`,
which would parse as bucket `node` on the global client. A trailing dot (an
absolute FQDN such as `host.example.com.:9000`) was accepted by the previous
revision of this change and is now an error; write `host.example.com:9000`.

| URI | Meaning |
|-----|---------|
| `s3://bucket/key`, `s3://BUCKET/key`, `s3://my.bucket.name/key` | bucket `bucket` / `BUCKET` / `my.bucket.name` (uses `AWS_ENDPOINT_URL` or AWS) |
| `s3://data.example.com/dir/file.bin`, `s3://minio.example.com/bkt/key`, `s3://localhost/bkt/key` | **bucket** `data.example.com` / `minio.example.com` / `localhost` — a dotted DNS name with no port is a bucket, never a server |
| `s3://10.0.0.5:9000/bkt/key` | server `http://10.0.0.5:9000`, bucket `bkt` |
| `s3://host.example.com:443/bkt/key` | server `https://host.example.com:443`, bucket `bkt` |
| `s3://[::1]:9000/bkt/key` | server `http://[::1]:9000`, bucket `bkt` |
| `s3://10.0.0.5/bkt/key` | **error**: an IP address with no port (S3 forbids IP-shaped bucket names, so it is not a bucket either). Add `:port`, e.g. `s3://10.0.0.5:9000/bkt/key` |
| `s3://[::1]/bkt/key`, `s3://::1/bkt/key` | **error**: IPv6 must be bracketed and carry a port (`s3://[::1]:9000/bkt/key`) |

For `s3-cli create-bucket` / `delete-bucket`, `s3://host:port/bkt` creates /
deletes bucket `bkt` **on that server** (before, the bucket name was taken to be
`host:port`). Every `--endpoints` entry must be `host:port` (a portless entry, or
a URL such as `http://host:9000`, is an error).

**Errors, not fallbacks.** `store_for_uri*` and `MultiEndpointStore::new` /
`from_config` now return an error for an invalid first segment (a portless IP, a
malformed port, ...). Previously a parse problem was swallowed and the request
went to the global client.

**`S3DLIO_S3_ENDPOINT_HINT_TLDS` is deprecated and ignored.** It extended a
hostname-suffix heuristic (`com`, `net`, `local`, `internal`, …) that made a
portless name such as `minio.example.com` a server. That heuristic is gone: a
portless name is a bucket. The variable is kept as a no-op rather than removed so
that a script that still exports it keeps running. The variable is checked once,
at the first URI parse in the process (setting it later has no effect and no
warning); if it is set then, s3dlio logs a warning through `tracing` and also
writes it once to stderr, so it is visible without a tracing subscriber. Remove
it and put the port in the URI instead.

`MultiEndpointStore` also logs a warning when an endpoint's first segment is
treated as a bucket but contains a dot (for example an old `s3://minio.example.com/bucket/`
endpoint): it names the endpoint and says to add `:port` if it is a server.

> **Breaking change (v0.9.120).** v0.9.109 – v0.9.114 treated a portless first
> segment as a server when it was an IPv4 literal or ended in a hostname-like
> suffix. Migration: add `:port` to every URI that names a server
> (`s3://minio.example.com/bkt/key` → `s3://minio.example.com:9000/bkt/key`).
> A portless DNS name is now a bucket, and a portless IPv4 address is an error with
> a message that says to add `:port`. A deprecation period is not possible: a
> portless host and a dotted bucket name are the same grammar. An explicit
> `s3+http://` / `s3+https://` form is planned (#195).

### `s3://host:port/bucket/key` per-endpoint TLS detection (v0.9.110+)

When a URI's first segment is a server (an explicit `host:port`, see above), s3dlio creates a dedicated per-endpoint S3 client (see above) and must guess `http` vs `https` from the port alone, since no other scheme hint is available in an `s3://` URI. Port 443 always uses `https`; every other port defaults to `http`.

| Variable | Default | Description |
|----------|---------|-------------|
| `S3DLIO_S3_ENDPOINT_TLS_PORTS` | (unset) | Comma-separated list of additional port numbers to treat as TLS-terminated (`https`) — e.g. `export S3DLIO_S3_ENDPOINT_TLS_PORTS=9001,9443` makes `s3://minio.example:9001/bucket/key` use `https://minio.example:9001`. Useful when a load balancer or reverse proxy terminates TLS on a non-standard port. |

## Azure Blob Storage Configuration

**Authentication.** The storage account is taken from the URI (`az://account/container/key`).
`S3DLIO_AZURE_CREDENTIAL` selects how s3dlio authenticates (case-insensitive; an unknown value is an
error that lists the valid ones):

| Value | What is used | Variables read |
|-------|--------------|----------------|
| `auto` (default) | A fallback chain, like the Azure SDKs' `DefaultAzureCredential`: tries workload identity, client secret, client certificate, managed identity, then `cli`, in that order, and uses the first that yields a token. Never picks `sas` or `none`. On an `http` endpoint (Azurite) `auto` sends no credential. | see below |
| `workload-identity` | AKS / Entra workload identity (federated token) | `AZURE_FEDERATED_TOKEN_FILE`, `AZURE_CLIENT_ID`, `AZURE_TENANT_ID` |
| `client-secret` | Service principal with a secret | `AZURE_TENANT_ID`, `AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET` |
| `client-certificate` | Service principal with a certificate: a PKCS#12 (`.pfx`) file with an RSA key. **Only in builds with the cargo feature `azure-client-certificate`** (it links OpenSSL; not in `full-backends` or the default wheel) | `AZURE_TENANT_ID`, `AZURE_CLIENT_ID`, `AZURE_CLIENT_CERTIFICATE_PATH`, optional `AZURE_CLIENT_CERTIFICATE_PASSWORD`, optional `AZURE_CLIENT_SEND_CERTIFICATE_CHAIN` (read by the SDK) |
| `managed-identity` | Azure VM (instance metadata service), App Service, Arc, Functions managed identity | optional `AZURE_CLIENT_ID` (a user-assigned identity); the SDK reads `IDENTITY_ENDPOINT`, `IDENTITY_HEADER`, `IMDS_ENDPOINT`, `MSI_ENDPOINT`, `MSI_SECRET` |
| `cli` | `az login`, then `azd auth login` (the `az` / `azd` executable must be on `PATH`; it is run for every token request) | none |
| `sas` | No bearer token; `S3DLIO_AZURE_SAS_TOKEN` is appended to every request URL (works over `http` and `https`) | `S3DLIO_AZURE_SAS_TOKEN` |
| `none` | No credential (anonymous access, Azurite) | none |

**How `auto` works.** At the first token request it goes down the chain and skips every member whose variables
are not set: `workload-identity` needs `AZURE_FEDERATED_TOKEN_FILE`, `AZURE_CLIENT_ID` and `AZURE_TENANT_ID`;
`client-secret` needs `AZURE_CLIENT_ID`, `AZURE_TENANT_ID` and `AZURE_CLIENT_SECRET`; `client-certificate` needs
`AZURE_CLIENT_ID`, `AZURE_TENANT_ID` and `AZURE_CLIENT_CERTIFICATE_PATH`; `managed-identity` applies when
`IDENTITY_ENDPOINT` or `MSI_ENDPOINT` is set, or when the instance metadata service at 169.254.169.254:80 answers
`GET /metadata/instance` with an Azure instance document (Google Cloud and AWS VMs answer that address too and are not
taken for Azure); `cli` always applies. A member that fails to produce a token (an identity not assigned to the VM, a
rejected secret, `az` not installed) is passed over and the next is tried. The member that works is remembered for the
process, but not trusted blindly: if it later fails to produce a token, the chain is run again for that request, so a
working member further down is found without a restart (the member that just failed is left to the end of that request's
re-run: asked again only if nothing else works). If none works the error lists each member tried and why. A
configured service principal (workload identity, client secret, client certificate) that fails is logged at `warn`
level before `auto` moves on. The managed-identity attempt has its own deadline, `S3DLIO_AZURE_AUTO_MI_TIMEOUT_MS`
(default 5000): the SDK retries a 404/410/5xx from the instance metadata service with back-off for about 72 s, which
is too long to wait before trying `az`. The same deadline applies when a managed identity that already won stalls on a
later token refresh (the chain is then run again with the managed identity left to the end, so a stall costs one deadline
when another member works, and a lone managed identity still gets its second try). A request forgets the winner only if it
is still the one that request used, which protects a newer winner of a different mode; a re-installed winner of the same
mode is the same credential object, so a late failure can still clear it once, costing one extra chain run. **Only managed identity has a deadline of its own.** The other members are bounded by what the Azure SDK
does: workload identity, client secret and client certificate make HTTPS requests with the SDK's 20 s connect and 60 s
read timeouts (per request, retries not counted), while `az`/`azd` is a subprocess that `azure_identity` 1.0.0 waits for
with no timeout at all, so a hung `az` hangs the token request. The metadata probe runs off the async runtime's workers and is bounded: at
most 250 ms to connect plus one 250 ms deadline to read the answer (under 0.5 s). It runs only when nothing else
decides the managed-identity question, and a "not Azure" answer is believed for 30 s, so a failing chain does not
probe on every request. **Changed in this release:** before, the default was `az`/`azd` only and the
`AZURE_*` service-principal variables were ignored; with `auto` they are now honoured, and a host that is on Azure
tries its managed identity before `az`. Set `S3DLIO_AZURE_CREDENTIAL=cli` for the old behaviour.

`AZURE_AUTHORITY_HOST` (default `https://login.microsoftonline.com`; it must be `https`) is read by the SDK for
`client-secret`, `client-certificate` and `workload-identity`. Each credential is created once per process and shared
for the life of the process, so the SDK caches and refreshes its tokens; a rotated secret, certificate or federated
token file is not picked up until the process restarts. The bearer token itself is cached by each cached per-account
client (at most 64) until it nears expiry. Only `cli` runs a process (per token request, not per object). A request
rejected with 401 or 403 and a failed token request both name the credential mode in the error.
A bearer-token mode needs an `https` endpoint (the SDK refuses a token over `http`); use `sas` or `none` for an
`http` endpoint. The SAS token is never logged and is removed from error messages. Not read: `AZURE_STORAGE_ACCOUNT`,
`AZURE_STORAGE_KEY` and connection strings. Account-key (Shared Key) authentication is **not supported**: the Azure SDK in
use (`azure_storage_blob` 1.1 / `azure_core` 1.1) can only sign requests with bearer tokens or use a SAS.

| Variable | Default | Description |
|----------|---------|-------------|
| `S3DLIO_AZURE_CREDENTIAL` | `auto` | Credential mode (above) |
| `S3DLIO_AZURE_SAS_TOKEN` | (unset) | SAS token for `sas` mode |
| `S3DLIO_AZURE_AUTO_MI_TIMEOUT_MS` | `5000` | In `auto`, how long to wait for a managed-identity token (first attempt, or the refresh of a managed identity that already won) before trying the next member |
| `AZURE_STORAGE_ENDPOINT` | (unset) | **Custom Azure endpoint** (e.g., `http://localhost:10000` for Azurite) |
| `AZURE_BLOB_ENDPOINT_URL` | (unset) | Alternative for `AZURE_STORAGE_ENDPOINT` |
| `S3DLIO_AZURE_DOWNLOAD_MODE` | `auto` | Download strategy: `auto`, `azure-sdk`, `s3dlio`, or `sequential` |
| `S3DLIO_AZURE_CONCURRENT_ENGINE` | `azure-sdk` | Concurrent engine selected by `auto`: `azure-sdk` or `s3dlio` |
| `S3DLIO_AZURE_DOWNLOAD_THRESHOLD_MB` | `32` | Object size at which `auto` switches from one stream to the concurrent engine. In the default mode (`auto` with the `azure-sdk` engine) no size is looked up: every blob is read with the SDK's managed download, which is one request up to the partition size (`S3DLIO_AZURE_DOWNLOAD_PART_SIZE_MB`) and concurrent above it, so the threshold only matters with `S3DLIO_AZURE_CONCURRENT_ENGINE=s3dlio` (or the legacy `enable_range_engine`), where it is compared with a `HEAD` size |
| `S3DLIO_AZURE_DOWNLOAD_CONCURRENCY` | `16` | Parallel requests used by Azure SDK managed downloads |
| `S3DLIO_AZURE_DOWNLOAD_PART_SIZE_MB` | `32` | Partition size used by Azure SDK managed downloads |

Explicit fields supplied through Rust `AzureConfig` take precedence over these
environment-derived defaults. The legacy `AzureConfig.enable_range_engine=true`
setting remains supported and forces the s3dlio RangeEngine above its configured
threshold.

### Azure Custom Endpoint Examples

```bash
# Azurite (local emulator)
export AZURE_STORAGE_ENDPOINT=http://127.0.0.1:10000
sai3-bench util ls az://devstoreaccount1/testcontainer/

# Multi-protocol proxy
export AZURE_STORAGE_ENDPOINT=http://localhost:9001
sai3-bench util ls az://myaccount/mycontainer/
```

## Google Cloud Storage Configuration

| Variable | Description |
|----------|-------------|
| `GOOGLE_APPLICATION_CREDENTIALS` | Path to GCS service account JSON key file |
| `GCS_ENDPOINT_URL` | **Custom GCS endpoint** for the official client, for example `http://localhost:4443`. The value is used as given, so include the scheme (`http://` or `https://`). Wins over `STORAGE_EMULATOR_HOST` |
| `STORAGE_EMULATOR_HOST` | GCS emulator convention: `host:port` (`http://` is prepended when the value has no `http://` or `https://` scheme) |

Either variable means "not Google's production endpoint", exactly as the removed community client
treated any custom endpoint, so the client is built with **anonymous credentials** (no Application
Default Credentials are looked up, no `Authorization` header is sent). Because the credentials are anonymous, `GCS_ENDPOINT_URL` cannot be used to reach an
authenticated private route; unset it and use the normal credentials for that.

Both are read when the first GCS client is built, after the `.env` policy (`S3DLIO_LOAD_DOTENV`), and
apply to the whole process. An empty or blank value counts as unset. With neither set, the client is
built exactly as before and talks to `storage.googleapis.com`. The chosen endpoint is logged once at
INFO (any `user:password@` part is replaced by `***@`).

The endpoint is handed to **both** halves of the official client, which speak different protocols. This
is what s3dlio's code does (read from `src/google_gcs_client.rs`); an endpoint must serve what the
operation uses:

| Operation | Protocol |
|-----------|----------|
| Whole-object and ranged reads (`get`, `get_range`; not the concurrent range engine, which is off by default for GCS and sizes the object first with a gRPC stat) | HTTP/JSON media download |
| `put` (upload) | Storage gRPC API, `BidiWriteObject` (always, also for ordinary buckets) |
| `stat` / `head`, `list`, `delete`, bucket create/delete/list | Storage gRPC API (`StorageControl`) |

Limitation: an emulator that serves only the JSON API supports reads only; the operations that use the
Storage gRPC API fail against it with a connection or protocol error. s3dlio does not choose the
protocol per endpoint.

What was verified: `tests/gcs_emulator_endpoint.rs` and `tests/gcs_endpoint_url_credentials.rs` run a
client built from each variable against a local stand-in listener (not a real emulator). The read
arrives there as `GET /storage/v1/b/<bucket>/o/<object>?alt=media` with no `Authorization` header, and the metadata client opens an HTTP/2 (gRPC) connection to the
same listener. Nothing was run against a real emulator.

### GCS Custom Endpoint Examples

```bash
# Local emulator or test server (anonymous credentials)
export STORAGE_EMULATOR_HOST=localhost:4443
export S3DLIO_GCS_RAPID=0   # standard buckets: skip the bucket-type probe
sai3-bench util ls gs://testbucket/

# The same with a full URL
export GCS_ENDPOINT_URL=http://localhost:4443
```

## Test and Release-Validation Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `S3DLIO_TEST_BUCKET` | (unset) | Read by the Python smoke and benchmark scripts under `python/tests` (not by the library). Names a bucket you own and may write to; with it unset those scripts exit or skip and contact nothing. Since v0.10.0 no test or script reaches a hard-coded bucket. |
| `S3DLIO_TEST_GCS_BUCKET` | (unset) | Read by the live GCS tests and `scripts/test-gcs-*.sh`. A GCS bucket you own; unset means those tests skip with a reason. |
| `AZURE_BLOB_ACCOUNT` and `S3DLIO_TEST_AZURE_CONTAINER` | (unset) | Read by the live Azure tests and scripts. Both must be set for a test to contact Azure; otherwise it skips. `AZURE_BLOB_ACCOUNT` is the storage account the Azure scripts used to hard-code. |
| `S3DLIO_TEST_BIND_MOUNT_DIR` | (unset) | Opt-in for `test_21_bind_mount_of_the_active_file_is_the_same_file` in `tests/test_oplog_lifecycle_permutations_294.py` (skipped when unset; needs root only to set up the mount). A directory that contains `orig/` and `bound/`, with `orig` bind-mounted at `bound`: `D=/tmp/bm; mkdir -p $D/orig $D/bound; sudo mount --bind $D/orig $D/bound; S3DLIO_TEST_BIND_MOUNT_DIR=$D uv run -q --no-project --isolated --python 3.12 --with <wheel> --with pytest python -m pytest tests/test_oplog_lifecycle_permutations_294.py -k test_21; sudo umount $D/bound`. The test fails (it does not skip) if `bound` is not a mount point. |
| `S3DLIO_TEST_DIR` | (unset) | Read by the O_DIRECT and page-cache tests (`tests/common/odirect.rs`, `src/file_get_into_tests.rs`, `file_store_direct.rs` unit tests, `python/tests/test_get_into_file_direct_295.py`; not by the library). A scratch directory on a real disk filesystem. Unset: `target/tmp` of the checkout (Rust) or the system temp dir (Python), which is tmpfs on some machines (then the `direct://` tests skip and the page-cache hint test skips). |
| `S3DLIO_REQUIRE_ODIRECT_TESTS` | (unset) | Read by the same tests and by `python/tests/conftest.py` (not by the library). `1`, `true` or `yes`: a test that would SKIP (scratch filesystem without O_DIRECT, tmpfs for the page-cache hint, running as root where the test needs permissions, missing numpy / pytest-asyncio / native S3 path in the Python files) FAILS instead. CI sets it, with `S3DLIO_TEST_DIR` on the runner's disk, so the suite cannot become a silent no-op. `S3DLIO_FAIL_ON_SKIP=1` does the same for Python tests only. |
| `S3DLIO_TEST_FULL_DIR` | (unset) | Read by `tests/test_direct_io.rs` only (not by the library). A directory on a small filesystem that does O_DIRECT (a 1 MiB tmpfs); the test proves that a full disk is returned as `ENOSPC`. Unset: skipped. |
| `S3DLIO_REQUIRE_TEST_HOOKS` | (unset) | Read by the Python tests only. `1`: a test that needs the hidden test hooks (`s3dlio._hold_async_runtime`, `s3dlio._test_close_exit_gate_after_next_spawn`; wheels built with the non-default `test-hooks` cargo feature, never the PyPI wheels) FAILS instead of skipping when they are missing. CI sets it for its test wheel. |
| `S3DLIO_EXIT_ATTEMPTS` | `3` | Read by `python/tests/test_exit_daemon_threads_298.py` only: how many times each interpreter-exit scenario (#298, #302, #304) is repeated; CI uses `8`. |
| `S3DLIO_TEST_NO_ODIRECT_DIR` | (unset) | Read by `tests/direct_get_into_no_odirect_fs_295.rs` only (not by the library). A writable directory on a filesystem that refuses O_DIRECT; the test then proves that every `direct://` transfer there fails with the OS error and that nothing is done with buffered I/O instead (#318). Unset: the test skips (it is OPT-IN by design and is not run in CI, which has no ramfs mount; run it before changing the refusal path; without root, `unshare -Urm` can mount the ramfs, see the test file: `sudo mkdir -p /mnt/no-odirect && sudo mount -t ramfs -o size=2g ramfs /mnt/no-odirect && sudo chown "$USER" /mnt/no-odirect && S3DLIO_TEST_NO_ODIRECT_DIR=/mnt/no-odirect cargo test --test direct_get_into_no_odirect_fs_295`, then `sudo umount /mnt/no-odirect`). Set to a directory that ACCEPTS O_DIRECT: the test fails. tmpfs accepts O_DIRECT since Linux 6.6, so use ramfs: `sudo mount -t ramfs -o size=1g ramfs /mnt/no-odirect && sudo chown "$USER" /mnt/no-odirect`. |
| `S3DLIO_ZC_BENCH` | (unset) | `1` enables the benchmark case in `python/tests/test_zero_copy_multipart.py` (borrowing versus copying in `MultipartUploadWriter`); run it with `pytest -s`. `scripts/bench_zero_copy.sh` is the whole-API zero-copy benchmark. |
| `S3DLIO_REQUIRE_FULL_BACKENDS` | (unset) | Read by `python/tests/test_full_backend_azure_gcs.py` only (not by the library). Unset or empty: the Azure tests are skipped on a wheel built without the Azure backend (and the GCS test on one without GCS). `1`, `true`, `yes` or `on` (case-insensitive): a missing backend **fails** every test, so an all-skipped run cannot pass for a release gate. `0`, `false`, `no` or `off`: skip, explicitly. Any other value is also a failure (a mistyped flag must not turn into a silent skip). Set it for any run meant to exercise a wheel with Azure (the PyPI/`./build_pyo3.sh` default wheel: the Azure tests need only Azure; the one GCS test needs `./build_pyo3.sh full` and is deselected otherwise), and check the run's pass count too. |

## Usage Examples

### High-Performance Configuration
```bash
# Optimize for high-throughput workloads (large objects, many concurrent GETs)
export S3DLIO_RT_THREADS=32                  # Tokio worker threads
export S3DLIO_RANGE_CONCURRENCY=64           # concurrent range chunks per object
export S3DLIO_RANGE_THRESHOLD_MB=32          # objects ≥ 32 MB use parallel range GETs
export S3DLIO_POOL_MAX_IDLE_PER_HOST=0       # 0 = unlimited; keep idle conns alive between requests
export S3DLIO_POOL_IDLE_TIMEOUT_SECS=300     # don't tear down idle conns for 5 min
export S3DLIO_OPERATION_TIMEOUT_SECS=120     # raise from 60 s default for very large objects

./target/release/s3-cli get s3://bucket/large-dataset/
```

### Cold-Start Fan-Out Configuration (mlperf-storage scale)
```bash
# Mitigate "dispatch failure" at warmup when hundreds of worker processes
# all issue their first GETs simultaneously (e.g. retinanet B200 with 128
# DataLoader workers × 64 prefetch_window = 8 K concurrent connects).
export S3DLIO_CONNECT_TIMEOUT_SECS=30        # raise from 20 s default — the
                                             # endpoint's TCP accept queue may
                                             # take longer under burst
export S3DLIO_OPERATION_TIMEOUT_SECS=120     # plus a generous full-request budget
export S3DLIO_MAX_RETRY_ATTEMPTS=5           # SDK rides out brief transient failures
export S3DLIO_POOL_MAX_IDLE_PER_HOST=0       # never tear down warm conns
export S3DLIO_RT_THREADS=16                  # per-process; tune to ranks_per_node
```

### Debug Configuration — Fast-Fail on Cold-Start Issues
```bash
# When investigating dispatch-failure root cause, you usually want to fail
# in one connect budget instead of three.  This stops retries from masking
# the original symptom and shrinks the time-to-failure roughly 3×.
export S3DLIO_MAX_RETRY_ATTEMPTS=1           # one shot, no retries
export S3DLIO_CONNECT_TIMEOUT_SECS=10        # back to the previous default for a tighter loop
export RUST_BACKTRACE=full                   # full backtrace in the panic / error path
```

### Memory-Constrained Configuration
```bash
# Optimize for lower memory usage
export S3DLIO_RT_THREADS=8
export S3DLIO_RANGE_CONCURRENCY=8
export S3DLIO_POOL_MAX_IDLE_PER_HOST=8       # cap idle conns per host
export S3DLIO_ENABLE_RANGE_OPTIMIZATION=0    # Disable range optimization (on by default since v0.9.60)

./target/release/s3-cli get s3://bucket/files/
```

### Debugging Configuration
```bash
# Enable detailed operation logging
export S3DLIO_OPLOG_LEVEL=2
export S3DLIO_OPLOG_LOSSLESS=true
export S3DLIO_OPLOG_BUF=16384

./target/release/s3-cli --op-log operations.tsv.zst get s3://bucket/test/
```

### Write Integrity Verification — Debug / Fast-Fail

Write verification is off by default (see "Data Integrity" above).  To debug a
suspected silent-corruption issue against a local or test backend, opt in
with fast-fail settings and verbose trace:

```bash
export S3DLIO_PUT_VERIFY=true           # opt in: single-part HEAD verification
export S3DLIO_PUT_MAX_RETRIES=1         # single-part: fail immediately on any PUT error
export S3DLIO_PUT_RETRY_DELAY_MS=0      # no sleep between (there are no) retries
export S3DLIO_MPU_PUT_VERIFY=true       # opt in: multipart HEAD verification
export S3DLIO_MPU_MAX_RETRIES=1         # multipart (DLIO layer): same, fail immediately
export S3DLIO_MPU_RETRY_DELAY_S=0
export RUST_LOG=s3dlio=debug            # see each PUT attempt + HEAD verification line
```

### Write Integrity Verification — Production / Backend With Known Truncation Issues

For a backend where silent truncation has actually been observed (e.g. some
AIStore configurations under storage#593), opt in to verification with
resilient retry settings for a high-latency or intermittently overloaded
cluster:

```bash
export S3DLIO_PUT_VERIFY=true
export S3DLIO_PUT_MAX_RETRIES=5
export S3DLIO_PUT_RETRY_DELAY_MS=5000   # 5-second backoff between single-part retries
export S3DLIO_MPU_PUT_VERIFY=true
export S3DLIO_MPU_MAX_RETRIES=5
export S3DLIO_MPU_RETRY_DELAY_S=30      # 30-second backoff between multipart retries
```

### Write Integrity Verification — Default (No Action Needed)

```bash
# Out-of-the-box behavior as of v0.9.106: no HEAD verification, no extra
# round-trip per object. Matches the default behavior of other S3 client
# libraries. Nothing to set.
```

### Conservative Configuration
```bash
# Use AWS SDK defaults with minimal optimization
export S3DLIO_RT_THREADS=8
export S3DLIO_ENABLE_RANGE_OPTIMIZATION=0    # disable range-split GETs
# (do not set the high-throughput vars above; defaults are conservative)

./target/release/s3-cli get s3://bucket/files/
```

## Performance Tuning Guidelines

### For Large Objects (>100MB)
- Range optimization is **enabled by default** (v0.9.60+); no action needed
- Lower `S3DLIO_RANGE_THRESHOLD_MB` if needed (default is 32 MB)
- Increase `S3DLIO_RANGE_CONCURRENCY` to 32-64
- Set `S3DLIO_POOL_MAX_IDLE_PER_HOST=0` (unlimited) to amortize TCP handshakes across requests
- Raise `S3DLIO_OPERATION_TIMEOUT_SECS` if a single object can exceed the 60 s default
- Consider `S3DLIO_RT_THREADS=32` on high-core systems

> **Note on deprecated/dead names.** Older versions of this guide and external
> tutorials sometimes reference `S3DLIO_USE_OPTIMIZED_HTTP`,
> `S3DLIO_MAX_HTTP_CONNECTIONS`, `S3DLIO_HTTP_IDLE_TIMEOUT_MS`,
> `S3DLIO_MAX_CONCURRENCY`, `S3DLIO_CONNECTION_TIMEOUT`,
> `S3DLIO_READ_TIMEOUT`, `S3DLIO_MULTIPART_THRESHOLD`, or
> `S3DLIO_PART_SIZE` as env vars to export directly. **None of these are
> read as env vars by s3dlio source code.** (v0.9.110: the Rust-only
> `mp::Runner` builder API's `.max_http_connections()`/`.optimized_http()`
> methods now translate to the real wired vars below when spawning worker
> processes — see Changelog — but exporting `S3DLIO_MAX_HTTP_CONNECTIONS`
> or `S3DLIO_USE_OPTIMIZED_HTTP` yourself still has no effect for `s3-cli`,
> Python, or any other direct usage.) Use the wired equivalents below
> instead: `S3DLIO_POOL_MAX_IDLE_PER_HOST`, `S3DLIO_POOL_IDLE_TIMEOUT_SECS`,
> `S3DLIO_CONNECT_TIMEOUT_SECS`, `S3DLIO_OPERATION_TIMEOUT_SECS`,
> `S3DLIO_RANGE_CONCURRENCY`, `S3DLIO_ENABLE_HTTP2`.

### For Many Small Objects
- **Disable range optimization**: `S3DLIO_ENABLE_RANGE_OPTIMIZATION=0` (enabled by default since v0.9.60)
- Enable `S3DLIO_ENABLE_HTTP2=1` for HTTP/2 multiplexing over one connection
- Set `S3DLIO_POOL_MAX_IDLE_PER_HOST=200-400`
- Increase `S3DLIO_RT_THREADS` for better parallelism

### For Bandwidth-Limited Networks
- Reduce `S3DLIO_RANGE_CONCURRENCY` to 8-16
- Increase `S3DLIO_POOL_IDLE_TIMEOUT_SECS` to 60-120
- Use moderate `S3DLIO_POOL_MAX_IDLE_PER_HOST=100`

### For High-Latency Networks
- Increase `S3DLIO_OPERATION_TIMEOUT_SECS` to 300-600
- Use `S3DLIO_POOL_IDLE_TIMEOUT_SECS=120` or higher
- Enable `S3DLIO_ENABLE_HTTP2=1` for better connection reuse

## Version History

- **v0.11.0** *(new: `S3DLIO_DIRECT_IO_UNALIGNED`; `DGEN_THREADS` of dgen-data sets the threads of large generated data)*: `S3DLIO_RT_THREADS` no longer has an effect on generated data; `direct://` never falls back to buffered I/O.
- **v0.10.0** *(no new library environment variables; changed: `GCS_ENDPOINT_URL` and `STORAGE_EMULATOR_HOST` now configure the official GCS client; behaviour change: zero range settings are errors)*: `GCS_ENDPOINT_URL` and `STORAGE_EMULATOR_HOST` were read only by the community GCS client, which is removed in this release (the `gcs-community` feature and the `gcloud-storage` dependency are gone); the official client (`backend-gcs`) previously ignored them. It now reads them when the first GCS client is built (after the `.env` policy): `GCS_ENDPOINT_URL` wins, an empty value counts as unset, either one means anonymous credentials, and the endpoint reaches both the HTTP/JSON and the gRPC halves of the client (see the GCS section). On the S3 concurrent-range read paths, a zero effective `S3DLIO_CHUNK_SIZE` or `S3DLIO_RANGE_CONCURRENCY` is an error naming the variable (#235): on the allocating range GET and known-size range read for every object size and offset, including empty objects and offsets at or past the end, and on `get_into_async` whenever its range fan-out is chosen; reads that never take a range path do not read them; a concurrency above the semaphore limit is also an error. `S3DLIO_EXPORT_QUIESCE_TIMEOUT_SECS` now also governs the new `get_into_async` and `head_async` awaitables, the blocking `put_many`, the checkpoint saves and `MultipartUploadWriter.close()` / `abort()` / `__exit__`, and the awaitables of `put_many_async` and the `MultiEndpointStore` writes. `S3DLIO_UNSIGNED_PAYLOAD` (unchanged, now documented) sets the size from which `MultipartUploadWriter.write()` borrows a buffer (2 KiB unsigned, the part size signed). On S3, `get_into_async` decides between one GET and the range fan-out with the same settings as the allocating GET (`S3DLIO_ENABLE_RANGE_OPTIMIZATION`, `S3DLIO_SKIP_HEAD`, `S3DLIO_RANGE_THRESHOLD_MB`) and sizes the fan-out with `S3DLIO_CHUNK_SIZE` and `S3DLIO_RANGE_CONCURRENCY`; the fan-out always makes its own HEAD for the size and ETag, whatever the size cache holds. Existing settings such as `S3DLIO_MAX_RETRY_ATTEMPTS` (S3) and `S3DLIO_GCS_READ_CHUNK_TIMEOUT_SECS` (GCS) apply to the new reads as to the existing ones. Test-only variables documented: `S3DLIO_TEST_BUCKET`, `S3DLIO_TEST_GCS_BUCKET`, `AZURE_BLOB_ACCOUNT` with `S3DLIO_TEST_AZURE_CONTAINER`, and `S3DLIO_ZC_BENCH`. Full changelog: [`docs/Changelog.md`](Changelog.md).
- **v0.9.128** *(new: `S3DLIO_LOAD_DOTENV`, `S3DLIO_AZURE_CREDENTIAL`, `S3DLIO_AZURE_SAS_TOKEN`, `S3DLIO_AZURE_AUTO_MI_TIMEOUT_MS`, `S3DLIO_SIZE_CACHE_MAX_ENTRIES`, `S3DLIO_EXPORT_QUIESCE_TIMEOUT_SECS`, `S3DLIO_DIRECT_IO_BOUNCE_SIZE_MB`, `S3DLIO_DIRECT_IO_BOUNCE_PAIRS_PER_NODE`, `S3DLIO_DIRECT_IO_BOUNCE_WHEN_BUSY`, `S3DLIO_DIRECT_IO_GET_MODE`, `S3DLIO_REQUIRE_FULL_BACKENDS`; behaviour changes: library use no longer reads `.env`, Azure credential default `auto`, `direct://` bounce-pool default)*: `S3DLIO_LOAD_DOTENV` is the one switch for `.env` loading (`1`/`true`/`yes`/`on`, `0`/`false`/`no`/`off`, or a file path); the default is off for library use (Rust and Python) and on for `s3-cli`. `S3DLIO_AZURE_CREDENTIAL` selects the Azure credential mode (default `auto`, a fallback chain; `cli` restores the old `az`/`azd`-only behaviour), `S3DLIO_AZURE_SAS_TOKEN` supplies the token for `sas` mode, and `S3DLIO_AZURE_AUTO_MI_TIMEOUT_MS` (default 5000) bounds the managed-identity attempt in `auto`; the standard `AZURE_*` variables of each mode are listed in "Azure Blob Storage Configuration" above. `S3DLIO_SIZE_CACHE_MAX_ENTRIES` (default 1048576) bounds the object size cache (#241). `S3DLIO_EXPORT_QUIESCE_TIMEOUT_SECS` (default 30) is how long a borrowed Python buffer put waits for its readers (#238). The four `S3DLIO_DIRECT_IO_*` variables size and tune the shared per-NUMA-node `direct://` bounce pool (new default 4 pairs x 16 MiB per node, provisional) and select the GET mode (#244). `S3DLIO_REQUIRE_FULL_BACKENDS` is read only by the Python test `test_full_backend_azure_gcs.py`, never by the library. Full changelog: [`docs/Changelog.md`](Changelog.md).
- **v0.9.126** *(no new environment variables; behaviour changes are in the changelog)*: an `s3://` URI selects the exact name, its directory or an explicit `*` glob (`--pattern` is the explicit regex); a concurrency, chunk or worker limit of 0 is an error; per-endpoint stores run every operation on their own server; object keys are used exactly as written. First published release after 0.9.112 (0.9.114 through 0.9.124 were not published to PyPI). Full changelog: [`docs/Changelog.md`](Changelog.md).
- **v0.9.124** *(no new environment variables; behaviour changes are in the changelog)*: delete contract (exact delete is one DELETE request, `-r` uses the literal prefix, directories refused without `-r`) for `s3-cli delete` and Python `delete()`; op-log `file:x` destinations rejected; op-log rows with a TAB, LF or CR in an identity field rejected and counted; `build_pyo3.sh` requires both cp312 and cp313 wheels. Full changelog: [`docs/Changelog.md`](Changelog.md).
- **v0.9.122** *(behaviour change: `AWS_ENDPOINT_URL_S3` precedence)*: `AWS_ENDPOINT_URL_S3` now takes precedence over `AWS_ENDPOINT_URL`, as in the AWS SDK; an empty value counts as unset. The op-log helper rows record this effective endpoint. `s3-cli --endpoint-url` and Python `configure_s3(endpoint_url=...)` still win over both. Limitation of `set_s3_endpoint_override`: it writes the process environment (unsafe against native threads that read it concurrently; nothing enforces the ordering), so call it at start-up, before any S3 work or native threads; an override made after the first S3 operation does not move the already-built process-wide client. A server named in a URI (`s3://host:port/bucket`) wins for that URI. Full changelog: [`docs/Changelog.md`](Changelog.md).
- **v0.9.120** *(behaviour change: the `s3://` server-vs-bucket rule; retired: `S3DLIO_S3_ENDPOINT_HINT_TLDS`)*: `s3://X/...` names a server only when `X` carries an explicit port (`host:port` or `[ipv6]:port`). Every other first segment is a bucket, and a portless IP is an error (see "`s3://host:port/bucket/key` server-vs-bucket rule" above). `S3DLIO_S3_ENDPOINT_HINT_TLDS` is retired: it has no effect and warns once. `MultiEndpointStore` uses the same TLS rule as `S3DLIO_S3_ENDPOINT_TLS_PORTS` describes. The op-log accepts `file://` destinations and reports accepted, dropped and written counts through `op_log_stats()`. Full changelog: [`docs/Changelog.md`](Changelog.md).
- **v0.9.114** *(Azure SDK stable 1.x migration)*: Updated Azure Blob Storage and identity clients to the stable 1.x SDK line. Added `S3DLIO_AZURE_DOWNLOAD_MODE`, `S3DLIO_AZURE_CONCURRENT_ENGINE`, `S3DLIO_AZURE_DOWNLOAD_THRESHOLD_MB`, `S3DLIO_AZURE_DOWNLOAD_CONCURRENCY`, and `S3DLIO_AZURE_DOWNLOAD_PART_SIZE_MB` for selecting and tuning Azure SDK managed downloads, s3dlio RangeEngine downloads, or sequential transfers. Raised the Rust MSRV to 1.88. Full changelog: [`docs/Changelog.md`](Changelog.md).
- **v0.9.112** *(new: `S3DLIO_RT_THREADS_UNSAFE`; behavior change: `S3DLIO_RT_THREADS` sanity clamp)*: Added a sanity clamp to `S3DLIO_RT_THREADS` — values below `RT_THREADS_LIMIT/4` are treated as downstream miscomputation and clamped up to `RT_THREADS_LIMIT`, with a stderr warning the first time it fires.  Rationale: the DLIO unet3d datagen bottleneck (2026-07-10, `docs/investigation/DLIO_UNET3D_DATAGEN_BOTTLENECK_INVESTIGATION_2026-07-10.md`) was caused by DLIO's `ObjStoreLibStorage.__init__` computing `S3DLIO_RT_THREADS = write_threads * 1.5` with Hydra's default `write_threads=1`, giving `S3DLIO_RT_THREADS=1` and building a 1-worker Tokio runtime that serialized every concurrent multipart upload part (10× throughput loss, live-measured 214 MB/s vs 1928 MB/s after fix on a 28-core host with s3-ultra).  `S3DLIO_RT_THREADS_UNSAFE=1` bypasses the clamp for legitimate low-thread scenarios (single-threaded test suites, fault-injection).  The clamp is inactive when `configure_thread_pools` was never called (`RT_THREADS_LIMIT=0`), preserving pure-Rust programmatic use.  Also in v0.9.112: FFI-boundary
  hardening (mlcommons/storage#755, s3dlio#161, s3dlio#162). Error conversion at
  the PyO3 boundary now preserves the full `anyhow` cause chain instead of just
  the outermost context label — the fix for #755's `RuntimeError: concurrent
  range chunk failed` reporting no underlying cause. Also: unknown-length
  dataset iteration now raises `TypeError` instead of silently yielding
  nothing; 7 of 9 writer `block_on()` call sites migrated off raw
  `block_on()` to close a reentrancy-panic risk; 3 sync-iterator classes
  switched from `std::sync::Mutex` to `parking_lot::Mutex` so a prior
  unrelated panic no longer permanently wedges the iterator; `MultiEndpointStore`
  gained explicit per-endpoint pinning (`get_from_endpoint`/`put_to_endpoint`/
  `delete_from_endpoint`/`put_all_endpoints`) alongside its existing
  round-robin/least-connections load balancing. Full changelog:
  [`docs/Changelog.md`](Changelog.md).
- **v0.9.110** *(corrected `S3DLIO_OPLOG_BUF`/`S3DLIO_OPLOG_WBUFCAP` defaults; `mp::Runner` HTTP-tuning builder methods now take effect)*: multi-agent bug audit fix release (issues #151–#157, Phase D+E+F, 17 bugs) — closes out the audit scope opened by v0.9.109. Added `S3DLIO_S3_ENDPOINT_TLS_PORTS` (marks additional ports as TLS-terminated for per-endpoint S3 clients addressed via `s3://host:port/...` — see "`s3://host:port/bucket/key` per-endpoint TLS detection" above). Corrected `S3DLIO_OPLOG_BUF`'s code default (256 → 8192, matching the docs) and `S3DLIO_OPLOG_WBUFCAP`'s documented default (4096 → 262144, matching the code). `mp::Runner.max_http_connections()`/`.optimized_http()` now write the real, wired `S3DLIO_POOL_MAX_IDLE_PER_HOST`/`S3DLIO_ENABLE_HTTP2` vars into spawned workers instead of two names nothing ever read. `S3DLIO_PUT_MAX_RETRIES=0` now correctly falls back to the documented default of 3 instead of producing a 0-iteration retry loop. Performance Tuning Guidelines corrected to recommend real wired vars instead of dead ones. Full changelog: [`docs/Changelog.md`](Changelog.md).
- **v0.9.109** *(behavior changes for endpoint-in-URI and DLIO round_robin)*: multi-agent bug audit fix release (issues #151–#157, 22 bugs). Added `S3DLIO_S3_ENDPOINT_HINT_TLDS` (narrows the `parse_s3_uri_full` endpoint-vs-bucket heuristic — see "`s3://host/bucket/key` endpoint-in-URI detection" above), `S3DLIO_MULTIPART_THRESHOLD_MB`/`S3DLIO_MULTIPART_PART_SIZE_MB`/`S3DLIO_MULTIPART_MAX_IN_FLIGHT`/`S3DLIO_DISABLE_MULTIPART` (both DLIO storage integrations now honor a shared, configurable multipart threshold instead of a hardcoded constant — see "Multipart Upload threshold — s3dlio-native DLIO integration" above). DLIO's `round_robin` endpoint-selection strategy now uses MPI/SLURM/PMI rank instead of a static per-process PID hash. Full changelog: [`docs/Changelog.md`](Changelog.md).
- **v0.9.108** *(BREAKING for `https://`)*: complete issue #148 performance/concurrency audit — all 17 in-scope items landed.
  - **Phase 3 (HTTP protocol default reversed):** `S3DLIO_HTTPS_H2` and `S3DLIO_ENABLE_HTTP2` (master switch) added; `S3DLIO_H2C` unchanged. Previously `https://` unconditionally negotiated HTTP/2 via TLS ALPN; now `https://` uses HTTP/1.1 unless `S3DLIO_HTTPS_H2=1` or `S3DLIO_ENABLE_HTTP2=1` is set. `S3DLIO_H2_ADAPTIVE_WINDOW`/`S3DLIO_H2_STREAM_WINDOW_MB`/`S3DLIO_H2_CONN_WINDOW_MB` now apply whenever HTTP/2 is on (either scheme), not just h2c.
  - **Phase 1 (peak memory):** range-assembly path pre-allocates the output buffer, cutting peak memory during concurrent range downloads from ~2× total_size to ~1× total_size at all 4 sites (S3 `concurrent_range_get_impl`, shared `range_engine_generic`, `s3_bytes::ReaderMode::Range`, `file_store_direct` capacity hint). No new env vars.
  - **Phase 2 bug class A (task-level parallelism, 9 sites):** replaces `.buffered(N)`/`join_all(...)`/`try_join_all(...)` with per-fetch `tokio::spawn` + `DropCancel` + `select!`, so per-fetch CPU work distributes across worker cores instead of serializing on one. Fixes the workload pattern reported in mlcommons/storage#701 (many small objects, high concurrency). No new env vars.
  - **Phase 2 bug class B (drop-doesn't-abort, 4 sites):** retrofits short-circuit `while let ... { out.push(res??) }` sites with drain-first-then-first-error so no `JoinHandle` is detached mid-flight. No new env vars.
  - **Phase 4 (streaming connector + centralized retry):** reqwest connector now hands SDK a live streaming body via `SdkBody::from_body_1_x` instead of buffering the full response first. `S3DLIO_MAX_RETRY_ATTEMPTS` now **also** governs the new body-transfer retry layer (the shared `retry_get_body` helper at 4 caller sites) — smithy's own retry no longer covers body-transfer failures once the connector streams, so a bounded-linear-backoff retry loop with the same attempt budget compensates.  No new env vars.
  - See [`docs/enhancement/PERF-CONCURRENCY-AUDIT-issue148.md`](enhancement/PERF-CONCURRENCY-AUDIT-issue148.md) for the full audit,
    [`docs/enhancement/PERF-CONCURRENCY-AUDIT-issue148_Bench-Results.md`](enhancement/PERF-CONCURRENCY-AUDIT-issue148_Bench-Results.md) for measured before/after numbers.
- **v0.9.106**: Write verification (single-part `S3DLIO_PUT_VERIFY` and multipart `S3DLIO_MPU_PUT_VERIFY`) changed from always-on to **opt-in, default `false`** — matches the default behavior of other S3 client libraries and avoids an extra round-trip on every object write for benchmark workloads.  `S3DLIO_PUT_MAX_RETRIES`/`S3DLIO_PUT_RETRY_DELAY_MS` and `S3DLIO_MPU_MAX_RETRIES`/`S3DLIO_MPU_RETRY_DELAY_S` are unchanged but now only take effect when the corresponding verify flag is enabled (mlcommons/storage#593)
- **v0.9.104**: Added `S3DLIO_PUT_MAX_RETRIES` and `S3DLIO_PUT_RETRY_DELAY_MS` — single-part PUT with HEAD verification and automatic retry for all network backends (S3, Azure, GCS); `file://`/`direct://` bypass.  DLIO integration layer adds `S3DLIO_MPU_MAX_RETRIES` and `S3DLIO_MPU_RETRY_DELAY_S` for multipart upload retry (mlcommons/storage#593)
- **v0.9.102**: Added `S3DLIO_CONNECT_TIMEOUT_SECS` (default 20 s, up from 5 s SDK default), `S3DLIO_OPERATION_TIMEOUT_SECS`, `S3DLIO_MAX_RETRY_ATTEMPTS`; unified AWS SDK and reqwest timeout layers
- **v0.9.92**: `S3DLIO_H2C` default changed from `auto` to `0` (HTTP/1.1); `S3DLIO_POOL_MAX_IDLE_PER_HOST` default changed to unlimited; `S3DLIO_H2_ADAPTIVE_WINDOW`, `S3DLIO_H2_STREAM_WINDOW_MB`, `S3DLIO_H2_CONN_WINDOW_MB` added
- **v0.9.60**: Range optimization enabled by default; default threshold changed 64 MB → 32 MB; set `=0` to disable
- **v0.7.5**: Added HTTP client optimization variables
- **v0.7.4**: Added runtime threading control
- **v0.7.0+**: Range GET optimization variables
- **v0.6.0+**: Operation logging variables

## See Also

- [Phase1 GET Optimization Plan](Phase1_GET_Optimization_Plan.md) - Implementation details
- [Performance Optimization Summary](Performance_Optimization_Summary.md) - Performance analysis
- [README.md](../README.md) - Main project documentation
