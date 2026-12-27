use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::slice::from_ref;
use std::sync::atomic::{AtomicU64, Ordering};

use numina::Layout;

use super::anomaly;
use super::graph::{Graph, Op, ValueId, ValueInfo};
use crate::tensor::{Tensor, TensorError, TensorResult};

static NEXT_SESSION: AtomicU64 = AtomicU64::new(1);

/// Names a value of one recording session on the tensor that holds it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Tag {
    session: u64,
    value: ValueId,
}

type ConstKey = (usize, Layout);

pub(crate) struct Session {
    id: u64,
    pub(crate) graph: Graph,
    /// The tensor of each value while a sweep may read it back: inputs and constants
    /// always, the rest only when recorded under a [`Pin`]. Others are dropped as soon as
    /// the traced code lets go of them, so tracing a step holds no more than running it.
    values: Vec<Option<Tensor>>,
    pins: usize,
    /// Pins among `pins` that let a sweep recompute cheap values instead of keeping them.
    remat_pins: usize,
    /// Values a cheap one-input elementwise node made under such pins alone.
    cheap: Vec<bool>,
    consts: HashMap<ConstKey, ValueId>,
    /// Enclosing sessions whose values become extra inputs instead of constants.
    outer: Vec<u64>,
    lifted: HashMap<Tag, ValueId>,
    captures: Vec<Tensor>,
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

/// Keeps every value the active session records, and the values those read, until
/// dropped, so a reverse or forward sweep can read them back.
pub(crate) struct Pin {
    session: Option<u64>,
    remat: bool,
}

/// Pin the active session.
pub(crate) fn pin() -> Pin {
    pin_with(false)
}

/// Pin the active session except for the results of cheap one-input elementwise nodes,
/// which a sweep that records its work computes again from their kept input.
pub(crate) fn pin_remat() -> Pin {
    pin_with(true)
}

fn pin_with(remat: bool) -> Pin {
    let session = with_session(|s| {
        s.pins += 1;
        s.remat_pins += usize::from(remat);
        s.id
    });
    Pin { session, remat }
}

/// Whether a node of `op` is cheap enough to run again rather than keep its result.
pub(crate) fn recomputable(op: &Op) -> bool {
    matches!(op, Op::Unary(_) | Op::BinaryScalar(..))
}

impl Drop for Pin {
    fn drop(&mut self) {
        CURRENT.with(|cell| {
            let mut sessions = cell.borrow_mut();
            let Some(s) = sessions.iter_mut().find(|s| Some(s.id) == self.session) else {
                return;
            };
            s.pins -= 1;
            s.remat_pins -= usize::from(self.remat);
            if s.pins > 0 {
                return;
            }
            for (slot, node) in s.values.iter_mut().zip(value_ops(&s.graph)) {
                if !node {
                    *slot = None;
                }
            }
        });
    }
}

/// For each value of `graph`, whether an input or constant node made it.
fn value_ops(graph: &Graph) -> Vec<bool> {
    let mut fixed = vec![false; graph.values().len()];
    for node in graph.nodes() {
        if matches!(node.op, Op::Input(_) | Op::Const(_)) {
            for id in &node.outputs {
                fixed[id.index()] = true;
            }
        }
    }
    fixed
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
    let op = op();
    anomaly::note(&op, from_ref(&out))?;
    let mut outs = push(op, inputs, vec![out]);
    Ok(outs.remove(0))
}

/// Like [`record`] for primitives with several results.
pub(crate) fn record_many(
    op: impl FnOnce() -> Op,
    inputs: &[&Tensor],
    run: impl FnOnce() -> TensorResult<Vec<Tensor>>,
) -> TensorResult<Vec<Tensor>> {
    record_node_with(op, inputs, run)
}

/// Like [`record_many`] for a run that can fail with any error.
pub(crate) fn record_node_with<E: From<TensorError>>(
    op: impl FnOnce() -> Op,
    inputs: &[&Tensor],
    run: impl FnOnce() -> Result<Vec<Tensor>, E>,
) -> Result<Vec<Tensor>, E> {
    if !recording() {
        return run();
    }
    let outs = unrecorded(run)?;
    let op = op();
    anomaly::note(&op, &outs)?;
    Ok(push(op, inputs, outs))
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
            pins: 0,
            remat_pins: 0,
            cheap: Vec::new(),
            consts: HashMap::new(),
            outer: Vec::new(),
            lifted: HashMap::new(),
            captures: Vec::new(),
        }
    }

    fn tagged(&self, id: ValueId, t: &Tensor) -> Tensor {
        t.clone().with_tag(Tag {
            session: self.id,
            value: id,
        })
    }

    /// True while one remat pin alone holds the session, so a value it lets go of is
    /// made inside the range its sweep captures.
    fn only_remat(&self) -> bool {
        self.pins == 1 && self.remat_pins == 1
    }

    fn add(&mut self, op: Op, inputs: Vec<ValueId>, outs: &[Tensor]) -> Vec<ValueId> {
        let cheap = self.only_remat() && recomputable(&op);
        let keep = (self.pins > 0 && !cheap) || matches!(op, Op::Input(_) | Op::Const(_));
        let infos = outs.iter().map(ValueInfo::of).collect();
        let ids = self.graph.push(op, inputs, infos);
        self.values
            .extend(outs.iter().map(|t| keep.then(|| t.detached())));
        self.cheap.extend(outs.iter().map(|_| cheap));
        ids
    }

    /// Value of `t`: its own when it came out of this session, a new input when it
    /// came out of an enclosing session this one lifts from, otherwise a constant
    /// holding it.
    pub(crate) fn bind(&mut self, t: &Tensor) -> ValueId {
        if let Some(tag) = t.trace_tag() {
            if tag.session == self.id {
                return tag.value;
            }
            if self.outer.contains(&tag.session) {
                if let Some(&id) = self.lifted.get(&tag) {
                    return id;
                }
                let index = self.graph.inputs.len();
                let id = self.add(Op::Input(index), Vec::new(), from_ref(t))[0];
                self.graph.inputs.push(id);
                self.captures.push(t.clone());
                self.lifted.insert(tag, id);
                return id;
            }
        }
        let key = (t.storage_key(), t.layout().clone());
        if let Some(&id) = self.consts.get(&key) {
            return id;
        }
        let ids = self.add(Op::Const(t.clone()), Vec::new(), from_ref(t));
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
                    return self.tagged(id, t);
                }
                let alias = self.add(Op::Reshape(t.dims().to_vec()), vec![id], from_ref(t));
                seen.insert(alias[0]);
                self.tagged(alias[0], t)
            })
            .collect()
    }

    /// Value of the tensor `t` when this session recorded it.
    pub(crate) fn value_of(&self, t: &Tensor) -> Option<ValueId> {
        t.trace_tag()
            .filter(|tag| tag.session == self.id)
            .map(|tag| tag.value)
    }

    /// Example tensor of `id`, tagged, if the session kept it.
    pub(crate) fn tensor(&self, id: ValueId) -> Option<Tensor> {
        let t = self.values.get(id.index())?.as_ref()?;
        Some(self.tagged(id, t))
    }

    fn record(&mut self, op: Op, inputs: &[&Tensor], outs: Vec<Tensor>) -> Vec<Tensor> {
        let ids: Vec<ValueId> = inputs.iter().map(|t| self.bind(t)).collect();
        if self.pins > 0 {
            let only_remat = self.only_remat();
            for (id, t) in ids.iter().zip(inputs) {
                if only_remat && self.cheap.get(id.index()) == Some(&true) {
                    continue;
                }
                if let Some(slot @ None) = self.values.get_mut(id.index()) {
                    *slot = Some(t.detached());
                }
            }
        }
        if let ([out], Some(&first)) = (outs.as_slice(), inputs.first())
            && !op.runs_body()
            && !op.updates_input()
            && !matches!(op, Op::StopGradient)
            && out.shares_storage(first)
            && out.layout() == first.layout()
            && out.dtype() == first.dtype()
        {
            return vec![self.tagged(ids[0], first)];
        }
        let ids = self.add(op, ids, &outs);
        ids.into_iter()
            .zip(&outs)
            .map(|(id, t)| self.tagged(id, t))
            .collect()
    }
}

/// Begin a session whose inputs are `examples`; returns them tagged. A closed session
/// turns values of the sessions around it into extra inputs.
fn begin(examples: &[Tensor], closed: bool) -> Vec<Tensor> {
    let mut session = Session::new();
    if closed {
        session.outer = CURRENT.with(|cell| cell.borrow().iter().map(|s| s.id).collect());
    }
    let mut ids = Vec::with_capacity(examples.len());
    for (index, example) in examples.iter().enumerate() {
        ids.extend(session.add(Op::Input(index), Vec::new(), from_ref(example)));
    }
    let inputs = ids
        .iter()
        .zip(examples)
        .map(|(&id, t)| session.tagged(id, t))
        .collect();
    session.graph.inputs = ids;
    CURRENT.with(|cell| cell.borrow_mut().push(session));
    ACTIVE.with(|depth| depth.set(depth.get() + 1));
    inputs
}

/// End the session, marking `outputs` as the graph results; also gives the tensors
/// bound to the inputs it lifted.
fn finish(outputs: &[Tensor]) -> (Graph, Vec<Tensor>) {
    let outputs: Vec<ValueId> = CURRENT
        .with(|cell| {
            cell.borrow_mut()
                .last_mut()
                .map(|session| outputs.iter().map(|t| session.bind(t)).collect())
        })
        .unwrap_or_default();
    let session = CURRENT.with(|cell| cell.borrow_mut().pop());
    ACTIVE.with(|depth| depth.set(depth.get().saturating_sub(1)));
    let Some(mut session) = session else {
        return (Graph::default(), Vec::new());
    };
    session.graph.outputs = outputs;
    (session.graph, session.captures)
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
        Recording::start(examples, false)
    }

    /// Like [`begin`](Recording::begin) for a session that lifts values of the
    /// sessions around it into inputs; see [`finish_closed`](Recording::finish_closed).
    pub(crate) fn begin_closed(examples: &[Tensor]) -> (Recording, Vec<Tensor>) {
        Recording::start(examples, true)
    }

    fn start(examples: &[Tensor], closed: bool) -> (Recording, Vec<Tensor>) {
        let suspended = SUSPENDED.with(|depth| depth.replace(0));
        let inputs = begin(examples, closed);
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
        finish(outputs).0
    }

    /// The graph and the outer tensors bound to the inputs it lifted, in input order
    /// after the examples.
    pub(crate) fn finish_closed(mut self, outputs: &[Tensor]) -> (Graph, Vec<Tensor>) {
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
