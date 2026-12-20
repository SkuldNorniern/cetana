use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

use numina::Layout;

use super::graph::{Graph, Op, ValueId, ValueInfo};
use crate::tensor::{Tensor, TensorError, TensorResult};

static NEXT_SESSION: AtomicU64 = AtomicU64::new(1);

/// Names a value of one recording session on the tensor that holds it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Tag {
    session: u64,
    value: ValueId,
}

type ConstKey = (usize, Layout);

pub(crate) struct Session {
    id: u64,
    pub(crate) graph: Graph,
    pub(crate) values: Vec<Tensor>,
    consts: HashMap<ConstKey, ValueId>,
}

thread_local! {
    static CURRENT: RefCell<Vec<Session>> = const { RefCell::new(Vec::new()) };
    static ACTIVE: Cell<usize> = const { Cell::new(0) };
    static SUSPENDED: Cell<u32> = const { Cell::new(0) };
}

struct Suspend;

impl Suspend {
    fn new() -> Suspend {
        SUSPENDED.with(|depth| depth.set(depth.get() + 1));
        Suspend
    }
}

impl Drop for Suspend {
    fn drop(&mut self) {
        SUSPENDED.with(|depth| depth.set(depth.get() - 1));
    }
}

/// True while a session records the primitives called on this thread.
pub(crate) fn recording() -> bool {
    ACTIVE.with(Cell::get) > 0 && SUSPENDED.with(Cell::get) == 0
}

/// True while a session exists on this thread, even inside a primitive.
#[cfg(test)]
pub(crate) fn tracing() -> bool {
    ACTIVE.with(Cell::get) > 0
}

/// Fail when called from user code during tracing: `op` reads or writes tensor data
/// that a graph cannot replay.
#[cfg(feature = "gpu")]
pub(crate) fn forbid(op: &'static str) -> TensorResult<()> {
    if recording() {
        Err(TensorError::NotTraceable { op })
    } else {
        Ok(())
    }
}

/// Fail when `t` holds a traced value that user code is about to read from the host or
/// move off its device.
pub(crate) fn forbid_read(op: &'static str, t: &Tensor) -> TensorResult<()> {
    if recording() && t.trace_tag().is_some() {
        Err(TensorError::NotTraceable { op })
    } else {
        Ok(())
    }
}

/// Run `f` on the active session.
pub(crate) fn with_session<R>(f: impl FnOnce(&mut Session) -> R) -> Option<R> {
    CURRENT.with(|cell| cell.borrow_mut().last_mut().map(f))
}

/// Run `f` with every primitive it calls unrecorded.
pub(crate) fn unrecorded<R>(f: impl FnOnce() -> R) -> R {
    let _guard = Suspend::new();
    f()
}

/// Run the primitive `run` and, while tracing, record it as `op` over `inputs`.
pub(crate) fn record(
    op: impl FnOnce() -> Op,
    inputs: &[&Tensor],
    run: impl FnOnce() -> TensorResult<Tensor>,
) -> TensorResult<Tensor> {
    if !recording() {
        return run();
    }
    let out = unrecorded(run)?;
    let mut outs = push(op(), inputs, vec![out]);
    Ok(outs.remove(0))
}

/// Like [`record`] for primitives with several results.
pub(crate) fn record_many(
    op: impl FnOnce() -> Op,
    inputs: &[&Tensor],
    run: impl FnOnce() -> TensorResult<Vec<Tensor>>,
) -> TensorResult<Vec<Tensor>> {
    if !recording() {
        return run();
    }
    let outs = unrecorded(run)?;
    Ok(push(op(), inputs, outs))
}

fn push(op: Op, inputs: &[&Tensor], outs: Vec<Tensor>) -> Vec<Tensor> {
    CURRENT.with(|cell| match cell.borrow_mut().last_mut() {
        Some(session) => session.record(op, inputs, outs),
        None => outs,
    })
}

impl Session {
    fn new() -> Session {
        Session {
            id: NEXT_SESSION.fetch_add(1, Ordering::Relaxed),
            graph: Graph::default(),
            values: Vec::new(),
            consts: HashMap::new(),
        }
    }

    fn tagged(&self, id: ValueId) -> Tensor {
        self.values[id.index()].clone().with_tag(Tag {
            session: self.id,
            value: id,
        })
    }

    fn add(&mut self, op: Op, inputs: Vec<ValueId>, outs: Vec<Tensor>) -> Vec<ValueId> {
        let infos = outs.iter().map(ValueInfo::of).collect();
        let ids = self.graph.push(op, inputs, infos);
        self.values.extend(outs);
        ids
    }

    /// Value of `t`: its own when it came out of this session, otherwise a constant
    /// holding it.
    pub(crate) fn bind(&mut self, t: &Tensor) -> ValueId {
        if let Some(tag) = t.trace_tag().filter(|tag| tag.session == self.id) {
            return tag.value;
        }
        let key = (t.storage_key(), t.layout().clone());
        if let Some(&id) = self.consts.get(&key) {
            return id;
        }
        let ids = self.add(Op::Const(t.clone()), Vec::new(), vec![t.clone()]);
        let id = ids[0];
        self.consts.insert(key, id);
        id
    }

    /// `ts` carrying tags of this session, each position its own value: a tensor that
    /// appears twice gets a free reshape the second time, so transforms can tell the
    /// positions apart.
    pub(crate) fn adopt_distinct(&mut self, ts: &[Tensor]) -> Vec<Tensor> {
        let mut seen = HashSet::new();
        ts.iter()
            .map(|t| {
                let id = self.bind(t);
                if seen.insert(id) {
                    return self.tagged(id);
                }
                let value = self.values[id.index()].clone();
                let alias = self.add(Op::Reshape(t.dims().to_vec()), vec![id], vec![value]);
                seen.insert(alias[0]);
                self.tagged(alias[0])
            })
            .collect()
    }

    /// Value of the tensor `t` when this session recorded it.
    pub(crate) fn value_of(&self, t: &Tensor) -> Option<ValueId> {
        t.trace_tag()
            .filter(|tag| tag.session == self.id)
            .map(|tag| tag.value)
    }

    /// Example tensor of `id`, tagged.
    pub(crate) fn tensor(&self, id: ValueId) -> Tensor {
        self.tagged(id)
    }

    fn record(&mut self, op: Op, inputs: &[&Tensor], outs: Vec<Tensor>) -> Vec<Tensor> {
        let ids: Vec<ValueId> = inputs.iter().map(|t| self.bind(t)).collect();
        if let ([out], Some(&first)) = (outs.as_slice(), inputs.first())
            && out.shares_storage(first)
            && out.layout() == first.layout()
            && out.dtype() == first.dtype()
        {
            return vec![self.tagged(ids[0])];
        }
        let outs = self.add(op, ids, outs);
        outs.into_iter().map(|id| self.tagged(id)).collect()
    }
}

/// Begin a session whose inputs are `examples`; returns them tagged.
fn begin(examples: &[Tensor]) -> Vec<Tensor> {
    let mut session = Session::new();
    let mut ids = Vec::with_capacity(examples.len());
    for (index, example) in examples.iter().enumerate() {
        ids.extend(session.add(Op::Input(index), Vec::new(), vec![example.clone()]));
    }
    let inputs = ids.iter().map(|&id| session.tagged(id)).collect();
    session.graph.inputs = ids;
    CURRENT.with(|cell| cell.borrow_mut().push(session));
    ACTIVE.with(|depth| depth.set(depth.get() + 1));
    inputs
}

/// End the session, marking `outputs` as the graph results.
fn finish(outputs: &[Tensor]) -> Graph {
    let session = CURRENT.with(|cell| cell.borrow_mut().pop());
    ACTIVE.with(|depth| depth.set(depth.get().saturating_sub(1)));
    let Some(mut session) = session else {
        return Graph::default();
    };
    session.graph.outputs = outputs.iter().map(|t| session.bind(t)).collect();
    session.graph
}

/// End the session without a result.
fn abort() {
    CURRENT.with(|cell| cell.borrow_mut().pop());
    ACTIVE.with(|depth| depth.set(depth.get().saturating_sub(1)));
}

/// An open recording session that is aborted on drop unless it was finished.
///
/// A session records even when it begins inside an unrecorded primitive; the enclosing
/// suspension resumes when it ends.
pub(crate) struct Recording {
    open: bool,
    suspended: u32,
}

impl Recording {
    pub(crate) fn begin(examples: &[Tensor]) -> (Recording, Vec<Tensor>) {
        let suspended = SUSPENDED.with(|depth| depth.replace(0));
        let inputs = begin(examples);
        (
            Recording {
                open: true,
                suspended,
            },
            inputs,
        )
    }

    pub(crate) fn finish(mut self, outputs: &[Tensor]) -> Graph {
        self.open = false;
        finish(outputs)
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        if self.open {
            abort();
        }
        SUSPENDED.with(|depth| depth.set(self.suspended));
    }
}

/// The two results of a recorded primitive.
pub(crate) fn pair(outs: Vec<Tensor>) -> TensorResult<(Tensor, Tensor)> {
    <[Tensor; 2]>::try_from(outs)
        .map(|[a, b]| (a, b))
        .map_err(|_| TensorError::NotTraceable { op: "graph node" })
}

/// The three results of a recorded primitive.
pub(crate) fn triple(outs: Vec<Tensor>) -> TensorResult<(Tensor, Tensor, Tensor)> {
    <[Tensor; 3]>::try_from(outs)
        .map(|[a, b, c]| (a, b, c))
        .map_err(|_| TensorError::NotTraceable { op: "graph node" })
}
