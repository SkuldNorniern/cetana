//! Values made of tensors.
//!
//! A [`Tree`] lists its tensors in a fixed order and rebuilds itself from a new list, so
//! a model, its gradients and its optimizer state can pass through
//! [`value_and_grad`](crate::trace::value_and_grad) and [`jit`](crate::trace::jit) and be
//! saved by name. Everything that is not a tensor, such as sizes and flags, is copied
//! from the value `rebuild` is called on.

mod error;

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};

use crate::tensor::Tensor;

pub use error::{TreeError, TreeResult};

/// A value whose tensors are its leaves.
///
/// A model implements it by hand, listing its fields in one order in all three methods:
///
/// ```ignore
/// impl Tree for Mlp {
///     fn leaves(&self, out: &mut Vec<Tensor>) {
///         self.hidden.leaves(out);
///         self.out.leaves(out);
///     }
///     fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Mlp> {
///         Ok(Mlp { hidden: self.hidden.rebuild(leaves)?, out: self.out.rebuild(leaves)? })
///     }
///     fn names(&self, prefix: &str, out: &mut Vec<String>) {
///         self.hidden.names(&join(prefix, "hidden"), out);
///         self.out.names(&join(prefix, "out"), out);
///     }
/// }
/// ```
pub trait Tree {
    /// Append every leaf to `out`, always in the same order.
    fn leaves(&self, out: &mut Vec<Tensor>);

    /// A copy of `self` whose leaves are taken from `leaves` in the order of
    /// [`leaves`](Tree::leaves).
    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Self>
    where
        Self: Sized;

    /// Append a dotted name for every leaf, in the order of [`leaves`](Tree::leaves), each
    /// under `prefix`. By default leaves are named by position.
    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        for index in 0..leaf_count(self) {
            out.push(join(prefix, &index.to_string()));
        }
    }

    /// Feed `state` every part of `self` that is not a leaf and changes what a function
    /// of it computes, such as sizes and flags; [`jit`](crate::trace::jit) compiles again
    /// when it changes. By default nothing.
    fn statics(&self, _state: &mut dyn Hasher) {}
}

/// `prefix.name`, or `name` when `prefix` is empty.
pub fn join(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}.{name}")
    }
}

/// The leaves of `tree`.
pub fn leaves<T: Tree + ?Sized>(tree: &T) -> Vec<Tensor> {
    let mut out = Vec::new();
    tree.leaves(&mut out);
    out
}

/// The number of leaves of `tree`.
pub fn leaf_count<T: Tree + ?Sized>(tree: &T) -> usize {
    leaves(tree).len()
}

/// The leaf names of `tree`.
pub fn names<T: Tree + ?Sized>(tree: &T) -> Vec<String> {
    let mut out = Vec::new();
    tree.names("", &mut out);
    out
}

/// `like` rebuilt from exactly `leaves`.
pub fn from_leaves<T: Tree>(like: &T, leaves: Vec<Tensor>) -> TreeResult<T> {
    let expected = leaf_count(like);
    if leaves.len() != expected {
        return Err(TreeError::LeafCount {
            expected,
            got: leaves.len(),
        });
    }
    like.rebuild(&mut leaves.into_iter())
}

/// `tree` with `f` applied to every leaf.
pub fn map<T: Tree, E: From<TreeError>>(
    tree: &T,
    f: impl FnMut(&Tensor) -> Result<Tensor, E>,
) -> Result<T, E> {
    let mapped = leaves(tree).iter().map(f).collect::<Result<Vec<_>, E>>()?;
    Ok(from_leaves(tree, mapped)?)
}

/// `a` with `f` applied to every pair of leaves of `a` and `b`, which must have as many.
pub fn zip_map<T: Tree, U: Tree + ?Sized, E: From<TreeError>>(
    a: &T,
    b: &U,
    mut f: impl FnMut(&Tensor, &Tensor) -> Result<Tensor, E>,
) -> Result<T, E> {
    let (left, right) = (leaves(a), leaves(b));
    if left.len() != right.len() {
        return Err(TreeError::LeafCount {
            expected: left.len(),
            got: right.len(),
        }
        .into());
    }
    let mapped = left
        .iter()
        .zip(&right)
        .map(|(x, y)| f(x, y))
        .collect::<Result<Vec<_>, E>>()?;
    Ok(from_leaves(a, mapped)?)
}

/// Leaves of `tree` by name.
pub fn named_leaves<T: Tree + ?Sized>(tree: &T) -> BTreeMap<String, Tensor> {
    names(tree).into_iter().zip(leaves(tree)).collect()
}

fn next(leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Tensor> {
    leaves.next().ok_or(TreeError::TooFewLeaves)
}

impl Tree for Tensor {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        out.push(self.clone());
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Tensor> {
        next(leaves)
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        out.push(prefix.to_string());
    }
}

impl Tree for () {
    fn leaves(&self, _: &mut Vec<Tensor>) {}

    fn rebuild(&self, _: &mut dyn Iterator<Item = Tensor>) -> TreeResult<()> {
        Ok(())
    }

    fn names(&self, _: &str, _: &mut Vec<String>) {}
}

fn statics_of_value(value: impl Hash, mut state: &mut dyn Hasher) {
    value.hash(&mut state);
}

/// A plain value that is not a leaf; [`jit`](crate::trace::jit) compiles once per value.
impl Tree for bool {
    fn leaves(&self, _: &mut Vec<Tensor>) {}

    fn rebuild(&self, _: &mut dyn Iterator<Item = Tensor>) -> TreeResult<bool> {
        Ok(*self)
    }

    fn statics(&self, state: &mut dyn Hasher) {
        statics_of_value(self, state);
    }
}

impl Tree for usize {
    fn leaves(&self, _: &mut Vec<Tensor>) {}

    fn rebuild(&self, _: &mut dyn Iterator<Item = Tensor>) -> TreeResult<usize> {
        Ok(*self)
    }

    fn statics(&self, state: &mut dyn Hasher) {
        statics_of_value(self, state);
    }
}

impl Tree for u32 {
    fn leaves(&self, _: &mut Vec<Tensor>) {}

    fn rebuild(&self, _: &mut dyn Iterator<Item = Tensor>) -> TreeResult<u32> {
        Ok(*self)
    }

    fn statics(&self, state: &mut dyn Hasher) {
        statics_of_value(self, state);
    }
}

impl Tree for u64 {
    fn leaves(&self, _: &mut Vec<Tensor>) {}

    fn rebuild(&self, _: &mut dyn Iterator<Item = Tensor>) -> TreeResult<u64> {
        Ok(*self)
    }

    fn statics(&self, state: &mut dyn Hasher) {
        statics_of_value(self, state);
    }
}

impl Tree for i32 {
    fn leaves(&self, _: &mut Vec<Tensor>) {}

    fn rebuild(&self, _: &mut dyn Iterator<Item = Tensor>) -> TreeResult<i32> {
        Ok(*self)
    }

    fn statics(&self, state: &mut dyn Hasher) {
        statics_of_value(self, state);
    }
}

impl Tree for i64 {
    fn leaves(&self, _: &mut Vec<Tensor>) {}

    fn rebuild(&self, _: &mut dyn Iterator<Item = Tensor>) -> TreeResult<i64> {
        Ok(*self)
    }

    fn statics(&self, state: &mut dyn Hasher) {
        statics_of_value(self, state);
    }
}

impl Tree for f32 {
    fn leaves(&self, _: &mut Vec<Tensor>) {}

    fn rebuild(&self, _: &mut dyn Iterator<Item = Tensor>) -> TreeResult<f32> {
        Ok(*self)
    }

    fn statics(&self, state: &mut dyn Hasher) {
        statics_of_value(self.to_bits(), state);
    }
}

impl Tree for f64 {
    fn leaves(&self, _: &mut Vec<Tensor>) {}

    fn rebuild(&self, _: &mut dyn Iterator<Item = Tensor>) -> TreeResult<f64> {
        Ok(*self)
    }

    fn statics(&self, state: &mut dyn Hasher) {
        statics_of_value(self.to_bits(), state);
    }
}

impl<T: Tree> Tree for Option<T> {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        if let Some(inner) = self {
            inner.leaves(out);
        }
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Option<T>> {
        self.as_ref().map(|inner| inner.rebuild(leaves)).transpose()
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        if let Some(inner) = self {
            inner.names(prefix, out);
        }
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.is_some().hash(&mut state);
        if let Some(inner) = self {
            inner.statics(state);
        }
    }
}

impl<T: Tree> Tree for Box<T> {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        (**self).leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Box<T>> {
        Ok(Box::new((**self).rebuild(leaves)?))
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        (**self).names(prefix, out);
    }

    fn statics(&self, state: &mut dyn Hasher) {
        (**self).statics(state);
    }
}

impl<T: Tree> Tree for Vec<T> {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        for item in self {
            item.leaves(out);
        }
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Vec<T>> {
        self.iter().map(|item| item.rebuild(leaves)).collect()
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        for (index, item) in self.iter().enumerate() {
            item.names(&join(prefix, &index.to_string()), out);
        }
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.len().hash(&mut state);
        for item in self {
            item.statics(state);
        }
    }
}

impl<T: Tree, const N: usize> Tree for [T; N] {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        for item in self {
            item.leaves(out);
        }
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<[T; N]> {
        let items = self
            .iter()
            .map(|item| item.rebuild(leaves))
            .collect::<TreeResult<Vec<T>>>()?;
        items.try_into().map_err(|_| TreeError::TooFewLeaves)
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        for (index, item) in self.iter().enumerate() {
            item.names(&join(prefix, &index.to_string()), out);
        }
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.len().hash(&mut state);
        for item in self {
            item.statics(state);
        }
    }
}

impl<T: Tree> Tree for BTreeMap<String, T> {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        for item in self.values() {
            item.leaves(out);
        }
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<BTreeMap<String, T>> {
        self.iter()
            .map(|(name, item)| Ok((name.clone(), item.rebuild(leaves)?)))
            .collect()
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        for (name, item) in self {
            item.names(&join(prefix, name), out);
        }
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.len().hash(&mut state);
        for (name, item) in self {
            name.hash(&mut state);
            item.statics(state);
        }
    }
}

impl<A: Tree, B: Tree> Tree for (A, B) {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        self.0.leaves(out);
        self.1.leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<(A, B)> {
        Ok((self.0.rebuild(leaves)?, self.1.rebuild(leaves)?))
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        self.0.names(&join(prefix, "0"), out);
        self.1.names(&join(prefix, "1"), out);
    }
    fn statics(&self, state: &mut dyn Hasher) {
        self.0.statics(state);
        self.1.statics(state);
    }
}

impl<A: Tree, B: Tree, C: Tree> Tree for (A, B, C) {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        self.0.leaves(out);
        self.1.leaves(out);
        self.2.leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<(A, B, C)> {
        Ok((
            self.0.rebuild(leaves)?,
            self.1.rebuild(leaves)?,
            self.2.rebuild(leaves)?,
        ))
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        self.0.names(&join(prefix, "0"), out);
        self.1.names(&join(prefix, "1"), out);
        self.2.names(&join(prefix, "2"), out);
    }
    fn statics(&self, state: &mut dyn Hasher) {
        self.0.statics(state);
        self.1.statics(state);
        self.2.statics(state);
    }
}

impl<A: Tree, B: Tree, C: Tree, D: Tree> Tree for (A, B, C, D) {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        self.0.leaves(out);
        self.1.leaves(out);
        self.2.leaves(out);
        self.3.leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<(A, B, C, D)> {
        Ok((
            self.0.rebuild(leaves)?,
            self.1.rebuild(leaves)?,
            self.2.rebuild(leaves)?,
            self.3.rebuild(leaves)?,
        ))
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        self.0.names(&join(prefix, "0"), out);
        self.1.names(&join(prefix, "1"), out);
        self.2.names(&join(prefix, "2"), out);
        self.3.names(&join(prefix, "3"), out);
    }
    fn statics(&self, state: &mut dyn Hasher) {
        self.0.statics(state);
        self.1.statics(state);
        self.2.statics(state);
        self.3.statics(state);
    }
}

#[cfg(test)]
mod tests {
    use numina::DType;

    use super::*;
    use crate::device::Device;
    use crate::trace::check::{assert_near, gpu, host64, rand};
    use crate::trace::{TraceError, TraceResult, jit, value_and_grad};

    struct Affine {
        w: Tensor,
        b: Option<Tensor>,
        scale: f64,
    }

    impl Tree for Affine {
        fn leaves(&self, out: &mut Vec<Tensor>) {
            self.w.leaves(out);
            self.b.leaves(out);
        }

        fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Affine> {
            Ok(Affine {
                w: self.w.rebuild(leaves)?,
                b: self.b.rebuild(leaves)?,
                scale: self.scale,
            })
        }

        fn names(&self, prefix: &str, out: &mut Vec<String>) {
            self.w.names(&join(prefix, "w"), out);
            self.b.names(&join(prefix, "b"), out);
        }

        fn statics(&self, state: &mut dyn Hasher) {
            self.b.statics(state);
            self.scale.statics(state);
        }
    }

    type Model = (Affine, Vec<Tensor>);

    fn loss(model: &Model, x: &Tensor) -> TraceResult<Tensor> {
        let (affine, extra) = model;
        let mut y = x.matmul(&affine.w)?.mul_scalar(affine.scale)?;
        if let Some(b) = &affine.b {
            y = y.add(b)?;
        }
        let y = y.tanh()?.mul(&extra[0])?;
        Ok(y.mul(&y)?.sum(&[0, 1], false)?)
    }

    fn model(device: &Device) -> Model {
        let to64 = |t: Tensor| t.to_dtype(DType::F64).unwrap();
        let affine = Affine {
            w: to64(rand(&[3, 2], 1, device)),
            b: Some(to64(rand(&[2], 2, device))),
            scale: 1.5,
        };
        (affine, vec![to64(rand(&[2], 3, device))])
    }

    #[test]
    fn grad_tree_matches_finite_differences() {
        let cpu = Device::cpu();
        let params = model(&cpu);
        let x = rand(&[4, 3], 4, &cpu).to_dtype(DType::F64).unwrap();
        assert_eq!(names(&params), ["0.w", "0.b", "1.0"]);
        let (value, grads) = value_and_grad(loss)(&params, &x).unwrap();
        assert_near(&[value], &[loss(&params, &x).unwrap()], 1e-12);
        let flat = leaves(&params);
        for (index, grad) in leaves(&grads).iter().enumerate() {
            let base = host64(&flat[index]);
            let got = host64(grad);
            for e in 0..base.len() {
                let at = |delta: f64| {
                    let mut data = base.clone();
                    data[e] += delta;
                    let mut moved = flat.clone();
                    moved[index] = Tensor::from_vec(data, flat[index].dims(), &cpu).unwrap();
                    let probe = from_leaves(&params, moved).unwrap();
                    host64(&loss(&probe, &x).unwrap())[0]
                };
                let numeric = (at(1e-6) - at(-1e-6)) / 2e-6;
                assert!((numeric - got[e]).abs() < 1e-6, "{numeric} vs {}", got[e]);
            }
        }
    }

    #[test]
    fn jit_over_a_tree_matches_eager() {
        let mut devices = vec![(Device::cpu(), 1e-12)];
        if let Some(device) = gpu() {
            devices.push((device, 1e-9));
        }
        for (device, tol) in devices {
            let step = |(params, x): &(Model, Tensor)| -> TraceResult<(Tensor, Model)> {
                let (value, grads) = value_and_grad(loss)(params, x)?;
                let next = zip_map(params, &grads, |p, g| -> Result<Tensor, TraceError> {
                    Ok(p.sub(&g.mul_scalar(0.1)?)?)
                })?;
                Ok((value, next))
            };
            let compiled = jit(step);
            let mut params = model(&device);
            let mut eager = model(&device);
            for seed in [5, 6, 7] {
                let x = rand(&[4, 3], seed, &device).to_dtype(DType::F64).unwrap();
                let (value, next) = compiled.call(&(params, x.clone())).unwrap();
                let (want, after) = step(&(eager, x)).unwrap();
                assert_near(&[value], &[want], tol);
                assert_near(&leaves(&next), &leaves(&after), tol);
                assert_eq!(next.0.scale, 1.5);
                (params, eager) = (next, after);
            }
            assert_eq!((compiled.compiles(), compiled.hits()), (1, 2));
        }
    }

    #[test]
    fn jit_recompiles_when_non_leaf_parts_change() {
        let cpu = Device::cpu();
        let x = rand(&[4, 3], 4, &cpu).to_dtype(DType::F64).unwrap();
        let compiled = jit(|(params, x): &(Model, Tensor)| loss(params, x));
        for scale in [1.5, 3.0, 1.5] {
            let mut params = model(&cpu);
            params.0.scale = scale;
            let want = loss(&params, &x).unwrap();
            let got = compiled.call(&(params, x.clone())).unwrap();
            assert_near(&[got], &[want], 1e-12);
        }
        assert_eq!(compiled.compiles(), 2);
        let renamed = jit(|m: &BTreeMap<String, Tensor>| Ok::<_, TraceError>(m.clone()));
        for key in ["a", "b"] {
            let out = renamed
                .call(&BTreeMap::from([(key.to_string(), x.clone())]))
                .unwrap();
            assert_eq!(out.keys().collect::<Vec<_>>(), [key]);
        }
    }
}
