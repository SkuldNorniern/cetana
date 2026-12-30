use numina::DType;

use super::error::{OptimError, OptimResult};
use super::hyper::Hyper;
use crate::device::Device;
use crate::tensor::Tensor;
use crate::trace::recording;
use crate::tree::{self, Mapper, Tree, TreeError, TreeResult};

/// The leaves of a parameter tree with their names and how each trains.
pub(super) struct Params {
    pub names: Vec<String>,
    pub leaves: Vec<Tensor>,
    pub hyper: Vec<Hyper>,
}

impl Params {
    pub(super) fn of<P: Tree>(
        params: &P,
        hyper: impl Fn(&str, &Tensor) -> Hyper,
    ) -> OptimResult<Params> {
        let names = tree::names(params);
        let leaves = tree::leaves(params);
        let hyper = names
            .iter()
            .zip(&leaves)
            .map(|(name, leaf)| {
                let h = hyper(name, leaf);
                h.validate()?;
                Ok(h)
            })
            .collect::<OptimResult<Vec<_>>>()?;
        Ok(Params {
            names,
            leaves,
            hyper,
        })
    }
}

/// `slot` passed through `m` as `kind.name`, or `kind` for an unnamed single tensor.
pub(super) fn map_slot(
    m: &mut Mapper<'_>,
    kind: &str,
    name: &str,
    slot: &Option<Tensor>,
) -> TreeResult<Option<Tensor>> {
    m.scope(kind, |m| m.field(name, slot))
}

/// A new step count: one `f32` zero in host memory.
pub(super) fn zero_step() -> OptimResult<Tensor> {
    Ok(Tensor::zeros(&[1], DType::F32, &Device::cpu())?)
}

pub(super) fn on_host(t: &Tensor) -> bool {
    t.device().is_cpu()
}

pub(super) fn check_scalar(name: &'static str, t: &Tensor) -> OptimResult<()> {
    if t.numel() == 1 {
        Ok(())
    } else {
        Err(OptimError::NotScalar {
            name,
            dims: t.dims().to_vec(),
        })
    }
}

/// True when the step may run fused kernels and read `lr` and `step` for free: no trace
/// is recording and both live in host memory.
pub(super) fn eager(lr: &Tensor, step: &Tensor) -> bool {
    !recording() && on_host(lr) && on_host(step)
}

/// The value of a one-element tensor; a read-back when it lives on a device.
pub(super) fn read(t: &Tensor) -> OptimResult<f64> {
    Ok(f64::from(t.to_dtype(DType::F32)?.item::<f32>()?))
}

/// A one-element tensor as a rank-0 `f32` on `device`.
pub(super) fn scalar_on(t: &Tensor, device: &Device) -> OptimResult<Tensor> {
    Ok(t.reshape(&[])?.to_dtype(DType::F32)?.to(device)?)
}

/// The leaves of `params` and `grads`, which must have `count` each.
pub(super) fn leaves_of<P: Tree>(
    params: &P,
    grads: &P,
    count: usize,
) -> OptimResult<(Vec<Tensor>, Vec<Tensor>)> {
    let (ws, gs) = (tree::leaves(params), tree::leaves(grads));
    for got in [ws.len(), gs.len()] {
        if got != count {
            return Err(TreeError::LeafCount {
                expected: count,
                got,
            }
            .into());
        }
    }
    Ok((ws, gs))
}

/// What holds a parameter's storage beyond the parameter tree and the optimizer state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Sharer {
    /// A live clone of the parameter outside the tree.
    Param,
    /// A live clone of one of its optimizer state tensors.
    State,
}

/// `None` when nothing but the parameter tree whose leaves are `ws` holds the storage of
/// `ws[i]`, and nothing but the optimizer state holds `slots`, so writing them in place
/// changes no clone; otherwise which of them is shared. Call it before the update clones
/// either. Logs at debug level when a device leaf misses the fused update this way.
pub(super) fn sharer<'a>(
    ws: &[Tensor],
    i: usize,
    slots: impl IntoIterator<Item = &'a Tensor>,
) -> Option<Sharer> {
    let w = &ws[i];
    let held = ws.iter().filter(|t| t.shares_storage(w)).count();
    let (sharer, reason) = if w.storage_holders() != 2 * held {
        (
            Sharer::Param,
            "the parameter has a live clone outside the tree",
        )
    } else if !slots.into_iter().all(|t| t.storage_holders() == 1) {
        (Sharer::State, "optimizer state has a live clone")
    } else {
        return None;
    };
    if w.updates_in_place() {
        log::debug!("optimizer leaf {i} takes the unfused update: {reason}");
    }
    Some(sharer)
}

/// True when [`sharer`] finds nothing shared.
pub(super) fn unshared<'a>(
    ws: &[Tensor],
    i: usize,
    slots: impl IntoIterator<Item = &'a Tensor>,
) -> bool {
    sharer(ws, i, slots).is_none()
}

/// Handles the leaves in `blocked` that could update in place but for shared storage:
/// with `strict` fails on the first, otherwise warns once while `warned` is unset.
pub(super) fn report_shared(
    optimizer: &'static str,
    blocked: &[(usize, Sharer)],
    strict: bool,
    warned: &mut bool,
) -> OptimResult<()> {
    let Some(&(param, sharer)) = blocked.first() else {
        return Ok(());
    };
    if strict {
        return Err(OptimError::SharedStorage {
            param,
            state: sharer == Sharer::State,
        });
    }
    if !*warned {
        *warned = true;
        log::warn!(
            "{optimizer}: {} parameters share storage with live clones and update through \
             fresh copies of their weights and state every step; drop the clones to update \
             in place",
            blocked.len()
        );
    }
    Ok(())
}

/// True when a fused kernel can update `w` in place from `grad` and `state`.
pub(super) fn fusable<'a>(
    w: &Tensor,
    grad: &Tensor,
    state: impl IntoIterator<Item = &'a Tensor>,
) -> bool {
    let device = w.device();
    w.updates_in_place()
        && grad.device() == device
        && grad.dims() == w.dims()
        && state.into_iter().all(|t| t.device() == device)
}

/// True on `device` where the one-element `flag` is not zero, as a rank-0 bool.
pub(super) fn skip_mask(flag: &Tensor, device: &Device) -> OptimResult<Tensor> {
    let flag = scalar_on(flag, device)?;
    Ok(flag.ne(&Tensor::zeros(&[], DType::F32, device)?)?)
}

/// `new`, or `old` where `flag` is set.
pub(super) fn guard(flag: Option<&Tensor>, old: &Tensor, new: Tensor) -> OptimResult<Tensor> {
    match flag {
        None => Ok(new),
        Some(flag) => Ok(skip_mask(flag, &new.device())?.select(old, &new)?),
    }
}

/// One `f32` on the flag's device: 1 where `flag` is set, else 0.
pub(super) fn hit(flag: &Tensor) -> OptimResult<Tensor> {
    let device = flag.device();
    let one = Tensor::ones(&[1], DType::F32, &device)?;
    let zero = Tensor::zeros(&[1], DType::F32, &device)?;
    Ok(skip_mask(flag, &device)?.select(&one, &zero)?)
}

/// `step + 1`, or `step` where `flag` is set.
pub(super) fn next_step(step: &Tensor, flag: Option<&Tensor>) -> OptimResult<Tensor> {
    match flag {
        None => Ok(step.add_scalar(1.0)?),
        Some(flag) => {
            let one = hit(flag)?.mul_scalar(-1.0)?.add_scalar(1.0)?;
            Ok(step.to(&flag.device())?.add(&one)?)
        }
    }
}

/// True when `flag`, read on the host, is set.
pub(super) fn host_skip(flag: Option<&Tensor>) -> OptimResult<bool> {
    match flag {
        Some(flag) => Ok(read(flag)? != 0.0),
        None => Ok(false),
    }
}
