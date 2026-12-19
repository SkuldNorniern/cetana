use std::collections::{HashMap, HashSet};

use numina::NuminaError;

use super::error::{AutodiffError, AutodiffResult};
use super::var::Var;
use crate::tensor::{Tensor, TensorResult};

/// Sum `grad` over broadcast dimensions so it has shape `dims`.
pub(crate) fn sum_to_dims(grad: &Tensor, dims: &[usize]) -> TensorResult<Tensor> {
    if grad.dims() == dims {
        return Ok(grad.clone());
    }
    let lead = grad
        .rank()
        .checked_sub(dims.len())
        .ok_or_else(|| NuminaError::ShapeMismatch {
            expected: dims.to_vec(),
            got: grad.dims().to_vec(),
        })?;
    let mut axes: Vec<usize> = (0..lead).collect();
    axes.extend(
        dims.iter()
            .enumerate()
            .filter(|&(i, &extent)| extent == 1 && grad.dims()[lead + i] != 1)
            .map(|(i, _)| lead + i),
    );
    grad.sum(&axes, true)?.reshape(dims)
}

/// Gradients of unit-step slices of one input along one axis, held until the input's
/// own gradient is needed so they are written into one buffer.
struct Windows {
    axis: usize,
    parts: Vec<(usize, usize, Tensor)>,
}

impl Windows {
    fn into_dense(self, dims: &[usize]) -> TensorResult<Tensor> {
        if let [(start, end, grad)] = &self.parts[..] {
            return grad.scatter_slice(dims, self.axis, *start, *end, 1);
        }
        let ranges: Vec<(usize, usize)> = self.parts.iter().map(|p| (p.0, p.1)).collect();
        let grads: Vec<Tensor> = self.parts.into_iter().map(|p| p.2).collect();
        Tensor::scatter_slices(&grads, dims, self.axis, &ranges)
    }
}

fn topological_order(root: &Var) -> Vec<Var> {
    let mut seen = HashSet::new();
    let mut order = Vec::new();
    let mut stack = vec![(root.clone(), 0usize)];
    seen.insert(root.0.id);
    while let Some((var, next)) = stack.pop() {
        let child = var
            .0
            .edge
            .as_ref()
            .and_then(|edge| edge.inputs.get(next))
            .cloned();
        match child {
            Some(child) => {
                stack.push((var, next + 1));
                if child.requires_grad() && seen.insert(child.0.id) {
                    stack.push((child, 0));
                }
            }
            None => order.push(var),
        }
    }
    order
}

impl Var {
    /// Backpropagate from a one-element value, seeding its gradient with one.
    pub fn backward(&self) -> AutodiffResult<()> {
        let value = self.value();
        if value.numel() != 1 {
            return Err(AutodiffError::NonScalarRoot {
                dims: value.dims().to_vec(),
            });
        }
        let seed = Tensor::ones(value.dims(), value.dtype(), &value.device())?;
        self.backward_with(seed)
    }

    /// Backpropagate from this node with `seed` as its gradient.
    ///
    /// Leaves that require grad accumulate into [`grad`](Var::grad); gradients stay on
    /// the device of their values.
    pub fn backward_with(&self, seed: Tensor) -> AutodiffResult<()> {
        if !self.requires_grad() {
            return Err(AutodiffError::NoGrad);
        }
        let value = self.value();
        if seed.dims() != value.dims() {
            return Err(AutodiffError::ShapeMismatch {
                expected: value.dims().to_vec(),
                got: seed.dims().to_vec(),
            });
        }
        let mut pending: HashMap<u64, Tensor> = HashMap::new();
        let mut windows: HashMap<u64, Windows> = HashMap::new();
        pending.insert(self.0.id, seed);
        for var in topological_order(self).into_iter().rev() {
            if let Some(windows) = windows.remove(&var.0.id) {
                let dense = windows.into_dense(&var.dims())?;
                let next = match pending.remove(&var.0.id) {
                    Some(total) => total.add(&dense)?,
                    None => dense,
                };
                pending.insert(var.0.id, next);
            }
            let Some(grad) = pending.remove(&var.0.id) else {
                continue;
            };
            let Some(edge) = &var.0.edge else {
                var.accumulate_grad(grad)?;
                var.notify_grad_ready();
                continue;
            };
            if let (Some(window), [input]) = (edge.window, &edge.inputs[..]) {
                if input.requires_grad() {
                    let entry = windows.entry(input.0.id).or_insert_with(|| Windows {
                        axis: window.axis,
                        parts: Vec::new(),
                    });
                    if entry.axis == window.axis {
                        entry.parts.push((window.start, window.end, grad));
                        continue;
                    }
                    let dims = input.dims();
                    let dense =
                        grad.scatter_slice(&dims, window.axis, window.start, window.end, 1)?;
                    let next = match pending.remove(&input.0.id) {
                        Some(total) => total.add(&dense)?,
                        None => dense,
                    };
                    pending.insert(input.0.id, next);
                }
                continue;
            }
            let grads = (edge.rule)(&grad)?;
            for (input, grad) in edge.inputs.iter().zip(grads) {
                let Some(grad) = grad.filter(|_| input.requires_grad()) else {
                    continue;
                };
                let grad = sum_to_dims(&grad, &input.dims())?;
                let next = match pending.remove(&input.0.id) {
                    Some(total) => total.add(&grad)?,
                    None => grad,
                };
                pending.insert(input.0.id, next);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use super::*;
    use crate::autodiff::check::{check_device, check_numeric, input, tensor};
    use crate::autodiff::{no_grad, with_no_grad};
    use crate::device::Device;

    fn cpu_var(values: &[f32], dims: &[usize], grad: bool) -> Var {
        Var::leaf(
            Tensor::from_slice(values, dims, &Device::cpu()).unwrap(),
            grad,
        )
    }

    #[test]
    fn arithmetic_matches_finite_differences() {
        let a = input(&[2, 3], 1, -1.5, 1.5);
        let b = input(&[2, 3], 2, 0.5, 2.0);
        let ab = [a, b];
        check_numeric(&|v| v[0].add(&v[1]), &ab, 1e-6);
        check_numeric(&|v| v[0].sub(&v[1]), &ab, 1e-6);
        check_numeric(&|v| v[0].mul(&v[1]), &ab, 1e-6);
        check_numeric(&|v| v[0].div(&v[1]), &ab, 1e-5);
        check_numeric(
            &|v| {
                v[0].mul_scalar(3.0)?
                    .add_scalar(1.0)?
                    .sub_scalar(2.0)?
                    .div_scalar(4.0)
            },
            &ab[..1],
            1e-6,
        );
        check_numeric(&|v| v[0].mean(&[1], true), &ab[..1], 1e-6);
        check_numeric(&|v| v[0].sum(&[0], false)?.mean_all(), &ab[..1], 1e-6);
        check_device(
            &|v| v[0].mul(&v[1])?.div(&v[1])?.sub(&v[0]),
            &ab,
            DType::F32,
            1e-4,
        );
    }

    #[test]
    fn broadcast_gradients_reduce_to_input_shape() {
        let x = cpu_var(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], true);
        let bias = cpu_var(&[10.0, 20.0, 30.0], &[3], true);
        let col = cpu_var(&[1.0, 2.0], &[2, 1], true);
        x.add(&bias)
            .unwrap()
            .mul(&col)
            .unwrap()
            .sum_all()
            .unwrap()
            .backward()
            .unwrap();
        let grad = |v: &Var| v.grad().unwrap().to_vec::<f32>().unwrap();
        assert_eq!(grad(&x), [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);
        assert_eq!(grad(&bias), [3.0, 3.0, 3.0]);
        assert_eq!(grad(&col), [(11.0 + 22.0 + 33.0), (14.0 + 25.0 + 36.0)]);
        assert_eq!(bias.grad().unwrap().dims(), [3]);
    }

    #[test]
    fn reused_var_accumulates_and_grads_add_up_across_calls() {
        let x = cpu_var(&[2.0, -3.0], &[2], true);
        let y = x.mul(&x).unwrap().add(&x).unwrap().sum_all().unwrap();
        y.backward().unwrap();
        assert_eq!(x.grad().unwrap().to_vec::<f32>().unwrap(), [5.0, -5.0]);
        y.backward().unwrap();
        assert_eq!(x.grad().unwrap().to_vec::<f32>().unwrap(), [10.0, -10.0]);
        x.zero_grad();
        assert!(x.grad().is_none());
        let diamond = {
            let h = x.mul_scalar(2.0).unwrap();
            h.mul(&h).unwrap().sum_all().unwrap()
        };
        diamond.backward().unwrap();
        assert_eq!(x.grad().unwrap().to_vec::<f32>().unwrap(), [16.0, -24.0]);
    }

    #[test]
    fn grad_ready_fires_once_per_leaf_with_the_final_gradient() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Mutex};

        let x = cpu_var(&[2.0, -3.0], &[2], true);
        let w = cpu_var(&[1.0, 4.0], &[2], true);
        let frozen = cpu_var(&[5.0, 5.0], &[2], false);
        type Seen = Mutex<Vec<(usize, Vec<f32>)>>;
        let seen: Arc<Seen> = Arc::default();
        let calls = Arc::new(AtomicUsize::new(0));
        for (index, var) in [&x, &w, &frozen].into_iter().enumerate() {
            let seen = Arc::clone(&seen);
            let calls = Arc::clone(&calls);
            var.on_grad_ready(Some(Arc::new(move |leaf: &Var| {
                calls.fetch_add(1, Ordering::SeqCst);
                let grad = leaf.grad().unwrap().to_vec::<f32>().unwrap();
                seen.lock().unwrap().push((index, grad));
            })));
        }
        let loss = x
            .mul(&x)
            .unwrap()
            .add(&x.mul(&w).unwrap())
            .unwrap()
            .add(&frozen)
            .unwrap()
            .sum_all()
            .unwrap();
        loss.backward().unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        let seen = seen.lock().unwrap();
        let grad_of = |index: usize| &seen.iter().find(|(i, _)| *i == index).unwrap().1;
        assert_eq!(grad_of(0), &x.grad().unwrap().to_vec::<f32>().unwrap());
        assert_eq!(grad_of(0), &[5.0, -2.0]);
        assert_eq!(grad_of(1), &[2.0, -3.0]);
        assert!(seen.iter().all(|(index, _)| *index != 2));
        drop(seen);
        x.on_grad_ready(None);
        loss.backward().unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn no_grad_detach_and_errors() {
        let x = cpu_var(&[1.0, 2.0], &[2], true);
        let recorded = with_no_grad(|| x.mul(&x).unwrap());
        assert!(!recorded.requires_grad());
        {
            let _guard = no_grad();
            assert!(!x.add(&x).unwrap().requires_grad());
        }
        assert!(x.add(&x).unwrap().requires_grad());
        let detached = x.mul(&x).unwrap().detach();
        assert!(!detached.requires_grad() && detached.grad().is_none());
        assert!(matches!(
            detached.sum_all().unwrap().backward(),
            Err(AutodiffError::NoGrad)
        ));
        assert!(matches!(
            x.mul(&x).unwrap().backward(),
            Err(AutodiffError::NonScalarRoot { .. })
        ));
        let seed = Tensor::from_slice(&[1.0f32, 0.5], &[2], &Device::cpu()).unwrap();
        x.mul(&x).unwrap().backward_with(seed).unwrap();
        assert_eq!(x.grad().unwrap().to_vec::<f32>().unwrap(), [2.0, 2.0]);
        let wrong = Tensor::from_slice(&[1.0f32], &[1], &Device::cpu()).unwrap();
        assert!(matches!(
            x.mul(&x).unwrap().backward_with(wrong),
            Err(AutodiffError::ShapeMismatch { .. })
        ));
        let constant = Var::new(tensor(
            &input(&[2], 3, 0.0, 1.0),
            DType::F32,
            &Device::cpu(),
        ));
        assert!(constant.mul(&x).unwrap().requires_grad());
    }

    #[test]
    fn long_chain_does_not_overflow_the_stack() {
        let x = cpu_var(&[1.0], &[1], true);
        let mut y = x.clone();
        for _ in 0..20_000 {
            y = y.add_scalar(1.0).unwrap();
        }
        y.sum_all().unwrap().backward().unwrap();
        assert_eq!(x.grad().unwrap().to_vec::<f32>().unwrap(), [1.0]);
    }
}
