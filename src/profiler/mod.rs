//! Scoped profiler: named ranges, per-kernel launch counts and host time, exported as a
//! Chrome trace (`chrome://tracing`, Perfetto). Every time here is host wall time; ZenGPU
//! exposes no device timestamps for compute launches.

use std::cell::RefCell;
use std::collections::HashMap;
use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::fs;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Instant;

use crate::json::Json;

static ENABLED: AtomicBool = AtomicBool::new(false);
static NEXT_THREAD: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static OPEN: RefCell<Vec<(String, u64)>> = const { RefCell::new(Vec::new()) };
    static THREAD: u64 = NEXT_THREAD.fetch_add(1, Ordering::Relaxed);
}

#[derive(Debug)]
pub enum ProfilerError {
    NoOpenRange { name: String },
    RangeMismatch { open: String, closed: String },
    Io(io::Error),
}

impl Display for ProfilerError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::NoOpenRange { name } => write!(f, "no open profiler range to close as {name:?}"),
            Self::RangeMismatch { open, closed } => {
                write!(f, "profiler range {closed:?} closed while {open:?} is open")
            }
            Self::Io(error) => write!(f, "profiler trace write failed: {error}"),
        }
    }
}

impl Error for ProfilerError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for ProfilerError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

struct Event {
    name: String,
    category: &'static str,
    start_ns: u64,
    duration_ns: u64,
    thread: u64,
}

#[derive(Default)]
struct Store {
    events: Vec<Event>,
    kernels: HashMap<String, (u64, u64)>,
}

static STORE: Mutex<Option<Store>> = Mutex::new(None);

/// Launch count and host time of one kernel since the last [`clear`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelStat {
    pub name: String,
    pub launches: u64,
    pub host_ns: u64,
}

fn now_ns() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

fn thread_id() -> u64 {
    THREAD.with(|id| *id)
}

fn with_store<T>(f: impl FnOnce(&mut Store) -> T) -> T {
    let mut store = STORE.lock().unwrap_or_else(PoisonError::into_inner);
    f(store.get_or_insert_with(Store::default))
}

/// Start recording. Recording is off until this is called.
pub fn enable() {
    let _ = now_ns();
    ENABLED.store(true, Ordering::Relaxed);
}

pub fn disable() {
    ENABLED.store(false, Ordering::Relaxed);
}

pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Drop every recorded range and kernel count.
pub fn clear() {
    *STORE.lock().unwrap_or_else(PoisonError::into_inner) = None;
}

/// Open a named range on this thread. It does nothing while the profiler is off.
pub fn begin_range(name: &str) {
    if !is_enabled() {
        return;
    }
    let start = now_ns();
    OPEN.with(|open| open.borrow_mut().push((name.to_string(), start)));
}

/// Close the innermost open range of this thread, which must be named `name`.
pub fn end_range(name: &str) -> Result<(), ProfilerError> {
    if !is_enabled() {
        return Ok(());
    }
    let end = now_ns();
    let (open, start) =
        OPEN.with(|open| open.borrow_mut().pop())
            .ok_or_else(|| ProfilerError::NoOpenRange {
                name: name.to_string(),
            })?;
    if open != name {
        OPEN.with(|stack| stack.borrow_mut().push((open.clone(), start)));
        return Err(ProfilerError::RangeMismatch {
            open,
            closed: name.to_string(),
        });
    }
    push_event(open, "range", start, end);
    Ok(())
}

fn push_event(name: String, category: &'static str, start: u64, end: u64) {
    let event = Event {
        name,
        category,
        start_ns: start,
        duration_ns: end.saturating_sub(start),
        thread: thread_id(),
    };
    with_store(|store| store.events.push(event));
}

/// A range closed when dropped.
pub struct RangeGuard {
    name: Option<String>,
}

/// Open a named range that closes at the end of the scope.
pub fn range(name: &str) -> RangeGuard {
    if !is_enabled() {
        return RangeGuard { name: None };
    }
    begin_range(name);
    RangeGuard {
        name: Some(name.to_string()),
    }
}

impl Drop for RangeGuard {
    fn drop(&mut self) {
        if let Some(name) = self.name.take() {
            let _ = end_range(&name);
        }
    }
}

/// Note one kernel launch whose host-side submission began at `start`.
#[cfg(feature = "gpu")]
pub(crate) fn record_launch(name: String, start: Instant) {
    let end = now_ns();
    let begin = end.saturating_sub(start.elapsed().as_nanos() as u64);
    with_store(|store| {
        let entry = store.kernels.entry(name.clone()).or_default();
        entry.0 += 1;
        entry.1 += end - begin;
    });
    push_event(name, "kernel", begin, end);
}

#[cfg(feature = "gpu")]
pub(crate) fn launch_start() -> Option<Instant> {
    is_enabled().then(Instant::now)
}

/// Per-kernel launch counts and host time, slowest first.
pub fn kernel_stats() -> Vec<KernelStat> {
    let mut stats: Vec<KernelStat> = with_store(|store| {
        store
            .kernels
            .iter()
            .map(|(name, &(launches, host_ns))| KernelStat {
                name: name.clone(),
                launches,
                host_ns,
            })
            .collect()
    });
    stats.sort_by(|a, b| b.host_ns.cmp(&a.host_ns).then_with(|| a.name.cmp(&b.name)));
    stats
}

/// The recorded events as a Chrome trace document.
pub fn trace_json() -> String {
    let events: Vec<Json> = with_store(|store| {
        store
            .events
            .iter()
            .map(|event| {
                Json::Object(vec![
                    ("name".to_string(), Json::String(event.name.clone())),
                    ("cat".to_string(), Json::String(event.category.to_string())),
                    ("ph".to_string(), Json::String("X".to_string())),
                    ("ts".to_string(), Json::Number(event.start_ns as f64 / 1e3)),
                    (
                        "dur".to_string(),
                        Json::Number(event.duration_ns as f64 / 1e3),
                    ),
                    ("pid".to_string(), Json::Number(1.0)),
                    ("tid".to_string(), Json::Number(event.thread as f64)),
                ])
            })
            .collect()
    });
    Json::Object(vec![
        ("traceEvents".to_string(), Json::Array(events)),
        (
            "displayTimeUnit".to_string(),
            Json::String("ms".to_string()),
        ),
    ])
    .to_string()
}

pub fn write_trace(path: &Path) -> Result<(), ProfilerError> {
    fs::write(path, trace_json())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_nest_and_export_a_parsable_trace() {
        clear();
        enable();
        {
            let _outer = range("step");
            begin_range("inner");
            assert!(matches!(
                end_range("other"),
                Err(ProfilerError::RangeMismatch { .. })
            ));
            end_range("inner").unwrap();
        }
        disable();
        assert!(matches!(
            end_range("none"),
            Ok(()) // disabled: ignored
        ));
        let doc = Json::parse(&trace_json()).unwrap();
        let events = doc.get("traceEvents").and_then(Json::as_array).unwrap();
        let names: Vec<&str> = events
            .iter()
            .filter(|e| e.get("cat").and_then(Json::as_str) == Some("range"))
            .filter_map(|e| e.get("name").and_then(Json::as_str))
            .collect();
        assert_eq!(names, ["inner", "step"]);
        clear();
    }
}
