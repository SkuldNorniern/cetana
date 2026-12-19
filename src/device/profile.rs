use std::env;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) static UPLOAD_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static DISPATCH_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static DOWNLOAD_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static ALLOC_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static N_DISPATCH: AtomicU64 = AtomicU64::new(0);

pub(crate) fn prof() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env::var("ZEN_PROF").is_ok())
}

pub fn prof_report() -> String {
    let upload_ms = UPLOAD_NS.swap(0, Ordering::Relaxed) as f64 / 1e6;
    let dispatch_ms = DISPATCH_NS.swap(0, Ordering::Relaxed) as f64 / 1e6;
    let download_ms = DOWNLOAD_NS.swap(0, Ordering::Relaxed) as f64 / 1e6;
    let alloc_ms = ALLOC_NS.swap(0, Ordering::Relaxed) as f64 / 1e6;
    let n_dispatch = N_DISPATCH.swap(0, Ordering::Relaxed);
    format!(
        "UPLOAD {upload_ms:.3} ms | DISPATCH {dispatch_ms:.3} ms | DOWNLOAD {download_ms:.3} ms | ALLOC {alloc_ms:.3} ms | dispatch count {n_dispatch}"
    )
}
