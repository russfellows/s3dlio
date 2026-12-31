// Issue #312 / RULE #1: a generated object is generated straight into the final object. Nothing
// is generated first and then copied into its container, and nothing grows.
//
// Own process: it installs a counting global allocator.

use s3dlio::config::{Config, DataGenAlgorithm, DataGenMode, ObjectType};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};

const MIB: usize = 1 << 20;

static TRACKING: AtomicBool = AtomicBool::new(false);
static LIVE: AtomicIsize = AtomicIsize::new(0);
static PEAK: AtomicIsize = AtomicIsize::new(0);
/// One measured test at a time: the count is process-wide.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn add(n: isize) {
    if TRACKING.load(Ordering::Relaxed) {
        let now = LIVE.fetch_add(n, Ordering::Relaxed) + n;
        PEAK.fetch_max(now, Ordering::Relaxed);
    }
}

struct Counting;

// SAFETY: every call goes to `System` unchanged; only counts are kept.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        add(l.size() as isize);
        System.alloc(l)
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        add(l.size() as isize);
        System.alloc_zeroed(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        add(-(l.size() as isize));
        System.dealloc(p, l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        add(new as isize - l.size() as isize);
        System.realloc(p, l, new)
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The most bytes alive at once while `f` ran, in MiB.
fn peak_mib<T>(f: impl FnOnce() -> T) -> (f64, T) {
    // Recycling off: a recycled buffer is not allocated, so it would not be counted.
    s3dlio::memory::set_buffer_reserve_limit(0);
    LIVE.store(0, Ordering::Relaxed);
    PEAK.store(0, Ordering::Relaxed);
    TRACKING.store(true, Ordering::Relaxed);
    let out = f();
    TRACKING.store(false, Ordering::Relaxed);
    (PEAK.load(Ordering::Relaxed) as f64 / MIB as f64, out)
}

fn config(object_type: ObjectType, elements: usize, element_size: usize) -> Config {
    Config {
        object_type,
        elements,
        element_size,
        use_controlled: false,
        dedup_factor: 1,
        compress_factor: 1,
        data_gen_algorithm: DataGenAlgorithm::Random,
        data_gen_mode: DataGenMode::Streaming,
        chunk_size: MIB,
    }
}

#[test]
fn generated_npz_and_tfrecord_objects_take_one_buffer() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    const DATA: usize = 64 * MIB;
    for (name, cfg) in [
        ("npz", config(ObjectType::Npz, DATA, 1)),
        ("tfrecord", config(ObjectType::TfRecord, 64, MIB)),
        (
            "tfrecord, small records",
            config(ObjectType::TfRecord, DATA / 4096, 4096),
        ),
        ("raw", config(ObjectType::Raw, DATA, 1)),
    ] {
        // Once without counting, for the thread pools.
        drop(s3dlio::data_gen::generate_object(&cfg).unwrap());
        let (peak, object) = peak_mib(|| s3dlio::data_gen::generate_object(&cfg).unwrap());
        let size = object.len() as f64 / MIB as f64;
        println!("{name}: object {size:.1} MiB, peak {peak:.1} MiB");
        assert!(
            peak < size * 1.2,
            "{name}: {peak:.1} MiB for a {size:.1} MiB object"
        );
    }
}

#[test]
fn an_archive_of_arrays_copies_them_once() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let a = ndarray::ArrayD::from_elem(ndarray::IxDyn(&[8 * MIB]), 1.0f32);
    let (peak, object) = peak_mib(|| {
        s3dlio::data_formats::npz::build_multi_npz(vec![("a", &a), ("b", &a)]).unwrap()
    });
    let size = object.len() as f64 / MIB as f64;
    println!("multi npz: object {size:.1} MiB, peak {peak:.1} MiB");
    assert!(
        peak < size * 1.2,
        "{peak:.1} MiB for a {size:.1} MiB archive"
    );
}
