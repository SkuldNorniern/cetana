//! Scoped profiler: named ranges, per-kernel launch counts and host time, exported as a
//! Chrome trace (`chrome://tracing`, Perfetto). Ranges and `kernel` events are host wall time.
//! Where the device has timestamps, each kernel also gets a `gpu-kernel` event on a track of its
//! own whose duration is device time. The track's position is approximate: a device only reports
//! gaps between its own timestamps, so each batch of launches starts when the host submitted it
//! or when the previous batch ended, whichever is later. Ranges carry the device time of the
//! kernels launched inside them as `gpu_ns`.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::error::Error;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::fs;
use std::io;
use std::path::Path;
#[cfg(feature = "gpu")]
use std::sync::atomic::AtomicU32;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Instant;

#[cfg(feature = "gpu")]
use crate::device::collect_gpu_times;
use crate::json::Json;

static ENABLED: AtomicBool = AtomicBool::new(false);
static NEXT_THREAD: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static OPEN: RefCell<Vec<(String, u64)>> = const { RefCell::new(Vec::new()) };
    static THREAD: u64 = NEXT_THREAD.fetch_add(1, Ordering::Relaxed);
    static LAUNCHES: Cell<u64> = const { Cell::new(0) };
    static DOWNLOADS: Cell<u64> = const { Cell::new(0) };
}

/// Kernels launched by the calling thread since it started, profiler on or off.
pub fn launches() -> u64 {
    LAUNCHES.with(Cell::get)
}

/// Device to host reads made by the calling thread since it started, profiler on or off.
pub fn downloads() -> u64 {
    DOWNLOADS.with(Cell::get)
}

#[cfg(feature = "gpu")]
pub(crate) fn count_launches(n: u64) {
    LAUNCHES.with(|c| c.set(c.get() + n));
}

#[cfg(feature = "gpu")]
pub(crate) fn count_download() {
    DOWNLOADS.with(|c| c.set(c.get() + 1));
}

#[derive(Debug)]
#[non_exhaustive]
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
    /// Device time per kernel name.
    gpu_kernels: HashMap<String, u64>,
    /// Device time of the kernels launched inside a range, by the range's thread and start.
    gpu_ranges: HashMap<(u64, u64), u64>,
    /// Device tracks seen, by device ordinal.
    gpu_tracks: Vec<usize>,
}

/// The first thread id of the device tracks; thread ids count up from 1.
const GPU_TRACK_BASE: u64 = 1 << 32;

static STORE: Mutex<Option<Store>> = Mutex::new(None);

/// Launch count and host time of one kernel since the last [`clear`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelStat {
    pub name: String,
    pub launches: u64,
    pub host_ns: u64,
    /// Device time of the launches, from device timestamps; 0 when the device has none or
    /// the launches have not finished.
    pub gpu_ns: u64,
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

#[cfg(feature = "gpu")]
struct LaunchTag {
    name: String,
    ranges: Vec<(u64, u64)>,
}

#[cfg(feature = "gpu")]
static LAUNCH_TAGS: Mutex<Option<HashMap<u32, LaunchTag>>> = Mutex::new(None);
#[cfg(feature = "gpu")]
static NEXT_TAG: AtomicU32 = AtomicU32::new(1);

/// Remember the kernel `name` and the ranges open on this thread, to put device time on them
/// when the launch finishes. The id goes with the launch; 0 means untagged.
#[cfg(feature = "gpu")]
pub(crate) fn tag_launch(name: &str) -> u32 {
    let ranges = OPEN.with(|open| {
        open.borrow()
            .iter()
            .map(|(_, start)| (thread_id(), *start))
            .collect()
    });
    let id = NEXT_TAG.fetch_add(1, Ordering::Relaxed).max(1);
    LAUNCH_TAGS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get_or_insert_with(HashMap::new)
        .insert(
            id,
            LaunchTag {
                name: name.to_string(),
                ranges,
            },
        );
    id
}

/// Host time on the trace clock.
#[cfg(feature = "gpu")]
pub(crate) fn host_ns() -> u64 {
    now_ns()
}

/// A kernel's device time: `duration_ns` from `begin_ns` on the trace clock, on the track of
/// device `device`. `tag` is what [`tag_launch`] returned for the launch, and `fallback` names
/// the kernel when the tag is gone.
#[cfg(feature = "gpu")]
pub(crate) fn record_gpu_span(
    device: usize,
    tag: u32,
    fallback: &str,
    begin_ns: u64,
    duration_ns: u64,
) {
    let tagged = LAUNCH_TAGS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_mut()
        .and_then(|tags| tags.remove(&tag));
    let (name, ranges) = match tagged {
        Some(tag) => (tag.name, tag.ranges),
        None => (fallback.to_string(), Vec::new()),
    };
    with_store(|store| {
        *store.gpu_kernels.entry(name.clone()).or_default() += duration_ns;
        for key in ranges {
            *store.gpu_ranges.entry(key).or_default() += duration_ns;
        }
        if !store.gpu_tracks.contains(&device) {
            store.gpu_tracks.push(device);
        }
        store.events.push(Event {
            name,
            category: "gpu-kernel",
            start_ns: begin_ns,
            duration_ns,
            thread: GPU_TRACK_BASE + device as u64,
        });
    });
}

/// Per-kernel launch counts and host time, slowest first.
pub fn kernel_stats() -> Vec<KernelStat> {
    #[cfg(feature = "gpu")]
    collect_gpu_times();
    let mut stats: Vec<KernelStat> = with_store(|store| {
        store
            .kernels
            .iter()
            .map(|(name, &(launches, host_ns))| KernelStat {
                name: name.clone(),
                launches,
                host_ns,
                gpu_ns: store.gpu_kernels.get(name).copied().unwrap_or(0),
            })
            .collect()
    });
    stats.sort_by(|a, b| b.host_ns.cmp(&a.host_ns).then_with(|| a.name.cmp(&b.name)));
    stats
}

/// The recorded events as a Chrome trace document. Device time is only present when the
/// device has timestamps; see the module notes for what its track means.
pub fn trace_json() -> String {
    #[cfg(feature = "gpu")]
    collect_gpu_times();
    let events: Vec<Json> = with_store(|store| {
        let mut events: Vec<Json> = store
            .events
            .iter()
            .map(|event| {
                let mut fields = vec![
                    ("name".to_string(), Json::String(event.name.clone())),
                    ("cat".to_string(), Json::String(event.category.to_string())),
                    ("ph".to_string(), Json::String("X".to_string())),
                    ("ts".to_string(), Json::Number(event.start_ns as f64 / 1e3)),
                    (
                        "dur".to_string(),
                        Json::Number(event.duration_ns as f64 / 1e3),
                    ),
                    ("pid".to_string(), Json::Integer(1)),
                    ("tid".to_string(), Json::Integer(event.thread)),
                ];
                if event.category == "range"
                    && let Some(&gpu_ns) = store.gpu_ranges.get(&(event.thread, event.start_ns))
                {
                    fields.push((
                        "args".to_string(),
                        Json::Object(vec![("gpu_ns".to_string(), Json::Integer(gpu_ns))]),
                    ));
                }
                Json::Object(fields)
            })
            .collect();
        for &device in &store.gpu_tracks {
            events.push(Json::Object(vec![
                ("name".to_string(), Json::String("thread_name".to_string())),
                ("ph".to_string(), Json::String("M".to_string())),
                ("pid".to_string(), Json::Integer(1)),
                (
                    "tid".to_string(),
                    Json::Integer(GPU_TRACK_BASE + device as u64),
                ),
                (
                    "args".to_string(),
                    Json::Object(vec![(
                        "name".to_string(),
                        Json::String(format!(
                            "GPU {device}: device time, batch positions approximate"
                        )),
                    )]),
                ),
            ]));
        }
        events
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

    static SERIAL: Mutex<()> = Mutex::new(());

    #[test]
    fn ranges_nest_and_export_a_parsable_trace() {
        let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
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

    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_kernels_carry_device_time_in_the_trace() {
        use crate::device::Device;
        use crate::tensor::Tensor;

        let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        let Ok(device) = Device::gpu(0) else {
            println!("skipping gpu_kernels_carry_device_time_in_the_trace: no adapter");
            return;
        };
        let x = Tensor::from_vec(vec![1.0f32; 1 << 20], &[1 << 10, 1 << 10], &device).unwrap();
        x.matmul(&x).unwrap().to_vec::<f32>().unwrap();
        clear();
        enable();
        {
            let _step = range("work");
            let mut y = x.clone();
            for _ in 0..8 {
                y = y.matmul(&x).unwrap().mul_scalar(1.0 / 1024.0).unwrap();
            }
            y.add(&x).unwrap().to_vec::<f32>().unwrap();
        }
        disable();
        let doc = Json::parse(&trace_json()).unwrap();
        let events = doc.get("traceEvents").and_then(Json::as_array).unwrap();
        let category = |name: &str| {
            events
                .iter()
                .filter(|e| e.get("cat").and_then(Json::as_str) == Some(name))
                .count()
        };
        if category("gpu-kernel") == 0 {
            println!("device has no timestamps");
            clear();
            return;
        }
        let work = events
            .iter()
            .find(|e| e.get("name").and_then(Json::as_str) == Some("work"))
            .unwrap();
        let gpu_ns = work
            .get("args")
            .and_then(|args| args.get("gpu_ns"))
            .and_then(Json::as_f64)
            .unwrap();
        assert!(gpu_ns > 0.0);
        let total: u64 = kernel_stats().iter().map(|k| k.gpu_ns).sum();
        assert!(total as f64 >= gpu_ns);
        clear();
    }
}
