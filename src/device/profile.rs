use std::cell::Cell;
use std::cmp::Reverse;
use std::collections::HashMap;
use std::env;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

pub(crate) static UPLOAD_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static DISPATCH_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static DOWNLOAD_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static ALLOC_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static N_DISPATCH: AtomicU64 = AtomicU64::new(0);
thread_local! {
    static DOWNLOADS: Cell<u64> = const { Cell::new(0) };
    static LAUNCHED: Cell<u64> = const { Cell::new(0) };
}

pub(crate) fn count_launches(n: u64) {
    LAUNCHED.with(|c| c.set(c.get() + n));
}

pub(crate) fn count_download() {
    DOWNLOADS.with(|n| n.set(n.get() + 1));
}

/// Kernels launched by the calling thread since it started.
pub fn launches() -> u64 {
    LAUNCHED.with(Cell::get)
}

/// Device to host reads made by the calling thread since it started.
pub fn downloads() -> u64 {
    DOWNLOADS.with(Cell::get)
}

static KERNELS: Mutex<Option<HashMap<String, (u64, u64)>>> = Mutex::new(None);

pub(crate) fn record_kernel(name: String, ns: u64) {
    let mut kernels = KERNELS.lock().unwrap_or_else(PoisonError::into_inner);
    let entry = kernels
        .get_or_insert_with(HashMap::new)
        .entry(name)
        .or_default();
    entry.0 += 1;
    entry.1 += ns;
}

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
    let mut kernels: Vec<(String, (u64, u64))> = KERNELS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take()
        .map(|map| map.into_iter().collect())
        .unwrap_or_default();
    kernels.sort_by_key(|entry| Reverse(entry.1.1));
    let mut top = String::new();
    for (name, (count, ns)) in kernels.iter().take(12) {
        top.push_str(&format!(
            "\n  {name:<28} {count:>6} calls {:>9.3} ms {:>8.1} us/call",
            *ns as f64 / 1e6,
            *ns as f64 / 1e3 / *count as f64
        ));
    }
    format!(
        "UPLOAD {upload_ms:.3} ms | DISPATCH {dispatch_ms:.3} ms | DOWNLOAD {download_ms:.3} ms | ALLOC {alloc_ms:.3} ms | dispatch count {n_dispatch}{top}"
    )
}
