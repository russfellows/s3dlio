// Issue #312: a caller's buffer that does not start on a page is used as it is and reported
// once per process.
//
// Own process: it installs the global tracing subscriber.

use s3dlio::memory::UnalignedPolicy;
use std::io::Write;
use std::sync::{Arc, Mutex};

#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<u8>>>);

impl Write for Log {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(data);
        Ok(data.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn an_unaligned_caller_buffer_is_reported_exactly_once() {
    let log = Log::default();
    let sink = log.clone();
    tracing_subscriber::fmt()
        .with_writer(move || sink.clone())
        .with_max_level(tracing::Level::WARN)
        .init();
    let reports = || {
        let text = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
        text.lines()
            .filter(|l| l.contains("does not start on a page"))
            .count()
    };

    let buffer = s3dlio::data_gen_alt::generate_controlled_data_alt(1 << 16, 1, 1, None);
    let check = |offset: usize| {
        let start = buffer[offset..].as_ptr();
        s3dlio::memory::check_caller_buffer(start, 100, "test", UnalignedPolicy::Warn).unwrap()
    };
    for _ in 0..100 {
        assert!(check(0));
    }
    assert_eq!(reports(), 0, "an aligned buffer is not reported");

    std::thread::scope(|scope| {
        for offset in 1..9 {
            scope.spawn(move || {
                for _ in 0..100 {
                    assert!(!check(offset));
                }
            });
        }
    });
    assert_eq!(reports(), 1);
    let text = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
    assert!(
        text.contains("direct://") && text.contains("s3dlio.aligned_buffer"),
        "{text}"
    );
}
