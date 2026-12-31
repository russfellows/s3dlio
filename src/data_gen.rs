// src/data_gen.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>

//! s3dlio-specific data generation glue.
//!
//! ALL random data comes from the `dgen-data` crate, re-exported from `data_gen_alt`: do not
//! make any here.  This module contains only the s3dlio-specific helpers that wrap Config/ObjectType and the
//! public `fill_controlled_data` API.

use bytes::Bytes;
use tracing::{debug, info};

use crate::config::Config;
use crate::config::ObjectType;
#[cfg(feature = "hdf5")]
use crate::data_formats::build_hdf5;
use crate::data_formats::npz::npz_object;
use crate::data_formats::tfrecord::tfrecord_object;
use crate::data_gen_alt::{generate_controlled_data_alt, generate_vec, GeneratorConfig};

// =============================================================================
// Public API: generate_object
// =============================================================================

/// Build an object payload in the requested format.
///
/// `data_gen_mode`, `data_gen_algorithm` and `chunk_size` are accepted for compatibility: every
/// mode has the same generator.
pub fn generate_object(cfg: &Config) -> anyhow::Result<Bytes> {
    let total_bytes = cfg.elements * cfg.element_size;
    info!(
        "Generating object: type={:?}, elements={}, element_size={} bytes, total_bytes={}, algorithm={:?}, mode={:?}",
        cfg.object_type, cfg.elements, cfg.element_size, total_bytes, cfg.data_gen_algorithm, cfg.data_gen_mode
    );

    let (dedup, compress) = if cfg.use_controlled {
        (cfg.dedup_factor, cfg.compress_factor)
    } else {
        (1, 1)
    };
    // Every format is generated straight into the final object: nothing is generated first and
    // then copied into its container (HDF5 excepted, whose library keeps and copies an image).
    let object = match cfg.object_type {
        ObjectType::Npz => npz_object(total_bytes, total_bytes, dedup, compress)?, // an array of bytes
        #[cfg(feature = "hdf5")]
        ObjectType::Hdf5 => {
            let data = generate_controlled_data_alt(total_bytes, dedup, compress, None);
            build_hdf5(cfg.elements, cfg.element_size, &data)?
        }
        #[cfg(not(feature = "hdf5"))]
        ObjectType::Hdf5 => anyhow::bail!(
            "HDF5 format is not available in this build.\n\
             If you installed via pip, rebuild from source with the hdf5 extra:\n\
             \n\
             pip install --no-binary s3dlio \\'s3dlio[hdf5]\\' \\\n\
             --config-settings cargo-extra-args=\"--features hdf5,extension-module\"\n\
             \n\
             This also requires libhdf5 to be installed on your system:\n\
             Ubuntu/Debian: sudo apt-get install libhdf5-dev\n\
             RHEL/Fedora:   sudo dnf install hdf5-devel\n\
             macOS:         brew install hdf5"
        ),
        ObjectType::TfRecord => tfrecord_object(cfg.elements, cfg.element_size, dedup, compress)?,
        ObjectType::Raw => generate_controlled_data_alt(total_bytes, dedup, compress, None),
    };

    debug!("Generated payload: {} bytes", object.len());
    Ok(object)
}

/// Makes the data of each object when its upload starts, so that at most as many objects are in
/// memory as uploads run at once.
pub struct PerObjectData {
    config: std::sync::Arc<Config>,
    /// The first object is made at once: a config that cannot work fails before any upload.
    first: std::sync::Mutex<Option<Bytes>>,
}

impl PerObjectData {
    pub fn new(config: Config) -> anyhow::Result<Self> {
        let first = generate_object(&config)?;
        Ok(Self {
            config: std::sync::Arc::new(config),
            first: std::sync::Mutex::new(Some(first)),
        })
    }

    /// The data of the next object, generated off the async threads.
    pub async fn next(&self) -> anyhow::Result<Bytes> {
        let first = self.first.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(first) = first {
            return Ok(first);
        }
        let config = std::sync::Arc::clone(&self.config);
        tokio::task::spawn_blocking(move || generate_object(&config)).await?
    }
}

// =============================================================================
// Random data in memory of its own, or of the caller
// =============================================================================

/// `size` random bytes that do not compress.
///
/// Returns a `Vec`, which cannot promise a page boundary: use
/// [`generate_controlled_data_alt`] for a page-aligned `Bytes`.
pub fn generate_random_data(size: usize) -> Vec<u8> {
    generate_vec(size, 1, 1)
}

/// Fill the caller's buffer with random data, on the calling thread or, for a large buffer, with
/// dgen-data's thread pool.
///
/// # Parameters
/// - `buf`: Mutable buffer to fill with generated data
/// - `dedup`: Deduplication factor (0 or 1 = no dedup, N = N:1 dedup ratio), in blocks of 1 MiB
/// - `compress`: Compression factor (1 = incompressible, N = N:1 compressible)
pub fn fill_controlled_data(buf: &mut [u8], dedup: usize, compress: usize) {
    if buf.is_empty() {
        return;
    }
    let written = dgen_data::DataGenerator::new(GeneratorConfig {
        size: buf.len(),
        dedup_factor: dedup.max(1),
        compress_factor: compress.max(1),
        ..Default::default()
    })
    .fill_chunk(buf);
    assert_eq!(written, buf.len(), "dgen-data fills the whole buffer");
}

// =============================================================================
// Streaming API — DataGenerator / ObjectGen
// Used by streaming_writer.rs
// =============================================================================

/// Generate a complete object. `_chunk_size` is accepted for compatibility and changes nothing.
///
/// Returns a `Vec`, which cannot promise a page boundary: use
/// [`generate_controlled_data_alt`] for a page-aligned `Bytes`.
pub fn generate_controlled_data_streaming(
    size: usize,
    dedup: usize,
    compress: usize,
    _chunk_size: usize,
) -> Vec<u8> {
    generate_vec(size, dedup, compress)
}

/// Thin wrapper around `ObjectGenAlt` providing the `new(seed)` / `begin_object()` API
/// used by `streaming_writer.rs`.
pub struct DataGenerator {
    instance_entropy: u64,
}

impl DataGenerator {
    /// Create a new `DataGenerator`.
    ///
    /// - `seed`: `None` = use system entropy (unique per instance).
    ///   `Some(s)` = reproducible data.
    pub fn new(seed: Option<u64>) -> Self {
        Self::new_impl(seed)
    }

    /// Convenience constructor for reproducible data (equivalent to `new(Some(seed))`).
    pub fn new_with_seed(seed: u64) -> Self {
        Self::new(Some(seed))
    }

    fn new_impl(seed: Option<u64>) -> Self {
        let instance_entropy = match seed {
            Some(s) => s,
            None => {
                use std::cell::Cell;
                use std::time::{SystemTime, UNIX_EPOCH};
                thread_local! {
                    static ENTROPY_COUNTER: Cell<u64> = const { Cell::new(0) };
                }
                let base = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos() as u64;
                let counter = ENTROPY_COUNTER.with(|c| {
                    let val = c.get();
                    c.set(val.wrapping_add(1));
                    val
                });
                base.wrapping_add(counter)
            }
        };
        Self { instance_entropy }
    }

    /// Begin streaming generation of one object.
    pub fn begin_object(&self, size: usize, dedup: usize, compress: usize) -> ObjectGen {
        ObjectGen::from_alt(size, dedup, compress, self.instance_entropy)
    }
}

impl Default for DataGenerator {
    fn default() -> Self {
        Self::new(None)
    }
}

/// Per-object streaming generator (wraps `data_gen_alt::ObjectGenAlt`).
pub struct ObjectGen {
    alt_gen: crate::data_gen_alt::ObjectGenAlt,
}

impl ObjectGen {
    fn from_alt(total_size: usize, dedup: usize, compress: usize, call_entropy: u64) -> Self {
        Self {
            alt_gen: crate::data_gen_alt::ObjectGenAlt::new_with_seed(
                total_size,
                dedup,
                compress,
                call_entropy,
            ),
        }
    }

    /// [`fill_chunk`](Self::fill_chunk) into a page-aligned `Bytes`: no `Vec`, no zero-filling.
    pub fn fill_chunk_bytes(&mut self, chunk_size: usize) -> Option<Bytes> {
        assert!(chunk_size > 0, "Chunk size must be greater than 0");
        let len = chunk_size.min(self.total_size().saturating_sub(self.position()));
        if len == 0 {
            return None;
        }
        // SAFETY: the generator has at least `len` bytes left, so it writes them all.
        let filled = unsafe {
            crate::memory::PageVec::filled(len, |out| {
                assert_eq!(self.alt_gen.fill_chunk(out), out.len());
            })
        };
        match filled {
            Ok(chunk) => Some(chunk.into_bytes()),
            Err(e) => std::alloc::handle_alloc_error(
                std::alloc::Layout::from_size_align(e.len, e.align)
                    .unwrap_or(std::alloc::Layout::new::<u8>()),
            ),
        }
    }

    /// Fill the next `chunk_size` bytes of data.
    ///
    /// Returns `None` when all data for this object has been generated.
    ///
    /// Returns a `Vec`, which cannot promise a page boundary: see
    /// [`fill_chunk_bytes`](Self::fill_chunk_bytes).
    pub fn fill_chunk(&mut self, chunk_size: usize) -> Option<Vec<u8>> {
        assert!(chunk_size > 0, "Chunk size must be greater than 0");
        let mut buf = vec![0u8; chunk_size];
        let written = self.alt_gen.fill_chunk(&mut buf);
        if written == 0 {
            return None;
        }
        buf.truncate(written);
        Some(buf)
    }

    /// Returns `true` when the full object has been generated.
    pub fn is_complete(&self) -> bool {
        self.alt_gen.is_complete()
    }

    /// Resets this object generator to the start so data can be re-read.
    pub fn reset(&mut self) {
        self.alt_gen.reset();
    }

    /// Number of bytes generated so far for this object.
    pub fn position(&self) -> usize {
        self.alt_gen.position()
    }

    /// Total byte count this object will produce.
    pub fn total_size(&self) -> usize {
        self.alt_gen.total_size()
    }

    /// Generate all remaining bytes in one call and return them as `Vec<u8>`.
    pub fn fill_remaining(&mut self) -> Vec<u8> {
        match self.total_size().saturating_sub(self.position()) {
            0 => Vec::new(),
            remaining => self.fill_chunk(remaining).unwrap_or_default(),
        }
    }
}

// =============================================================================
// Unit tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const BLOCK: usize = 1024 * 1024; // 1 MiB

    // -------------------------------------------------------------------------
    // generate_random_data
    // -------------------------------------------------------------------------

    #[test]
    fn test_generate_random_data_size() {
        let data = generate_random_data(BLOCK * 3);
        assert_eq!(data.len(), BLOCK * 3);
    }

    #[test]
    fn test_generate_random_data_non_uniform() {
        // Data should not be all-zero (extremely unlikely with random fill)
        let data = generate_random_data(BLOCK);
        let non_zero = data.iter().filter(|&&b| b != 0).count();
        assert!(non_zero > 0, "Random data should not be all zeros");
    }

    // -------------------------------------------------------------------------
    // Data that is asked not to compress does not compress
    // -------------------------------------------------------------------------

    /// Share of `data` that zstd leaves. It also finds what repeats across blocks.
    fn left_by_zstd(data: &[u8]) -> f64 {
        zstd::bulk::compress(data, 1).expect("zstd").len() as f64 / data.len() as f64
    }

    #[test]
    fn data_without_a_ratio_does_not_compress() {
        const LEAST: f64 = 0.99;
        for size in [16 << 10, BLOCK - 1, BLOCK, BLOCK * 3 + 5] {
            let mut filled = vec![0u8; size];
            fill_controlled_data(&mut filled, 1, 1);
            let config = Config::new_with_defaults(ObjectType::Raw, 1, size, 1, 1);
            for (name, data) in [
                ("fill_controlled_data", filled),
                ("generate_random_data", generate_random_data(size)),
                (
                    "generate_object",
                    generate_object(&config).expect("object").to_vec(),
                ),
            ] {
                assert_eq!(data.len(), size, "{name}");
                let left = left_by_zstd(&data);
                assert!(left > LEAST, "{name}, {size} bytes: zstd leaves {left:.3}");
            }
        }
    }

    #[test]
    fn data_with_a_ratio_of_four_compresses_to_a_quarter() {
        let mut data = vec![0u8; BLOCK * 2];
        fill_controlled_data(&mut data, 1, 4);
        let left = left_by_zstd(&data);
        assert!((0.24..0.30).contains(&left), "zstd leaves {left:.3}");
    }

    #[test]
    fn the_shape_of_an_npz_object_is_the_size_of_its_data() {
        let config = Config::new_with_defaults(ObjectType::Npz, 1, 5000, 1, 1);
        let object = generate_object(&config).expect("object");
        let shape = b"'shape': (5000,)";
        assert!(object.windows(shape.len()).any(|w| w == shape));
    }

    // -------------------------------------------------------------------------
    // fill_controlled_data
    // -------------------------------------------------------------------------

    #[test]
    fn test_fill_controlled_data_size_preserved() {
        let mut buf = vec![0u8; BLOCK * 2];
        fill_controlled_data(&mut buf, 1, 1);
        assert_eq!(
            buf.len(),
            BLOCK * 2,
            "fill_controlled_data must not change buffer length"
        );
    }

    #[test]
    fn test_fill_controlled_data_produces_non_zero() {
        let mut buf = vec![0u8; BLOCK];
        fill_controlled_data(&mut buf, 1, 1);
        let non_zero = buf.iter().filter(|&&b| b != 0).count();
        assert!(non_zero > 0, "fill_controlled_data produced all zeros");
    }

    #[test]
    fn test_fill_controlled_data_two_calls_differ() {
        let mut a = vec![0u8; BLOCK];
        let mut b = vec![0u8; BLOCK];
        fill_controlled_data(&mut a, 1, 1);
        fill_controlled_data(&mut b, 1, 1);
        // Each call uses current-time entropy so they should differ
        // (not a strict guarantee but overwhelmingly likely in practice)
        let differs = a.iter().zip(b.iter()).any(|(x, y)| x != y);
        assert!(
            differs,
            "Two fill_controlled_data calls should produce different data"
        );
    }

    #[test]
    fn test_fill_controlled_data_empty_buf() {
        // Should not panic
        let mut buf: Vec<u8> = vec![];
        fill_controlled_data(&mut buf, 1, 1);
    }

    #[test]
    fn test_fill_controlled_data_with_dedup() {
        let mut buf = vec![0u8; BLOCK * 4];
        fill_controlled_data(&mut buf, 4, 1);
        assert_eq!(buf.len(), BLOCK * 4);
    }

    #[test]
    fn test_fill_controlled_data_with_compress() {
        let mut buf = vec![0u8; BLOCK * 2];
        fill_controlled_data(&mut buf, 1, 4);
        assert_eq!(buf.len(), BLOCK * 2);
    }

    // -------------------------------------------------------------------------
    // generate_controlled_data_streaming
    // -------------------------------------------------------------------------

    #[test]
    fn test_generate_controlled_data_streaming_size() {
        let size = BLOCK * 5;
        let data = generate_controlled_data_streaming(size, 1, 1, BLOCK);
        assert_eq!(data.len(), size);
    }

    #[test]
    fn test_generate_controlled_data_streaming_small_chunk() {
        let size = BLOCK * 3;
        let data = generate_controlled_data_streaming(size, 1, 1, 4096);
        assert_eq!(data.len(), size);
    }

    // -------------------------------------------------------------------------
    // DataGenerator / ObjectGen (streaming_writer.rs interface)
    // -------------------------------------------------------------------------

    #[test]
    fn test_data_generator_begin_object_full_read() {
        let total = BLOCK * 4;
        let gen = DataGenerator::new(None);
        let mut obj = gen.begin_object(total, 1, 1);

        let mut collected = 0usize;
        while !obj.is_complete() {
            match obj.fill_chunk(BLOCK) {
                Some(chunk) => {
                    assert!(!chunk.is_empty());
                    collected += chunk.len();
                }
                None => break,
            }
        }

        assert_eq!(collected, total);
        assert!(obj.is_complete());
        assert!(
            obj.fill_chunk(BLOCK).is_none(),
            "fill_chunk after complete must return None"
        );
    }

    #[test]
    fn test_data_generator_seeded() {
        let total = BLOCK * 2;
        let gen = DataGenerator::new(Some(42));
        let mut obj = gen.begin_object(total, 1, 1);

        let mut data = Vec::with_capacity(total);
        while let Some(chunk) = obj.fill_chunk(BLOCK) {
            data.extend_from_slice(&chunk);
        }
        assert_eq!(data.len(), total);
    }

    #[test]
    fn test_data_generator_default() {
        // Default should not panic and should produce data
        let gen = DataGenerator::default();
        let mut obj = gen.begin_object(4096, 1, 1);
        let chunk = obj
            .fill_chunk(4096)
            .expect("First fill_chunk must return data");
        assert_eq!(chunk.len(), 4096);
    }
}
