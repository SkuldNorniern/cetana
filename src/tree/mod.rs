//! Values made of tensors.
//!
//! A [`Tree`] lists its tensors once, each under a name, through a [`Mapper`], so a
//! model, its gradients and its optimizer state can pass through
//! [`value_and_grad`](crate::trace::value_and_grad) and [`jit`](crate::trace::jit) and be
//! saved by name. Everything that is not a tensor, such as sizes and flags, is copied
//! from the value being rebuilt.

mod error;

use std::collections::BTreeMap;
use std::fmt::{Display, Write};
use std::hash::{Hash, Hasher};

use numina::DType;

use crate::device::Device;
use crate::tensor::Tensor;

pub use error::{TreeError, TreeResult};

/// A value whose tensors are its leaves.
///
/// A model implements it by hand, passing every field through the mapper once, in a
/// fixed order:
///
/// ```ignore
/// impl Tree for Mlp {
///     fn fields(&self, m: &mut Mapper<'_>) -> TreeResult<Mlp> {
///         Ok(Mlp {
///             hidden: m.field("hidden", &self.hidden)?,
///             out: m.field("out", &self.out)?,
///             act: self.act,
///         })
///     }
/// }
/// ```
pub trait Tree {
    /// A copy of `self` with every leaf passed through `m`, in the same order every call.
    ///
    /// When [`Mapper::collecting`] is true, as under [`leaves`] and [`names`], the copy
    /// is thrown away and what [`Mapper::field`] returns are placeholders: scalar tensors
    /// and empty containers. Take sizes and flags from `self`, never from those values,
    /// and do not fail because of them: an error while collecting cuts the list short.
    /// [`map`], [`zip_map`] and [`from_leaves`] only ever see real values.
    fn fields(&self, m: &mut Mapper<'_>) -> TreeResult<Self>
    where
        Self: Sized;

    /// Feed `state` every part of `self` that is not a leaf and changes what a function
    /// of it computes, such as sizes and flags; [`jit`](crate::trace::jit) compiles again
    /// when it changes. By default nothing.
    fn statics(&self, _state: &mut dyn Hasher) {}
}

enum Mode<'a> {
    Leaves(&'a mut Vec<Tensor>),
    Names {
        path: String,
        out: &'a mut Vec<String>,
    },
    Rebuild(&'a mut dyn Iterator<Item = Tensor>),
}

/// What [`Tree::fields`] does with each leaf: collect it, collect its dotted name, or
/// replace it with the next of a list of tensors.
pub struct Mapper<'a> {
    mode: Mode<'a>,
    /// What leaves come back as while collecting: an empty tensor, cheaper to copy.
    hollow: Option<Tensor>,
}

impl<'a> Mapper<'a> {
    /// `value`, a field named `name`, such as a field name or an index, passed through.
    /// A `name` that prints as nothing adds no part to the names under it.
    pub fn field<T: Tree>(&mut self, name: impl Display, value: &T) -> TreeResult<T> {
        self.scope(name, |m| value.fields(m))
    }

    /// `f` run with the leaves it passes through named under `name`.
    pub fn scope<R>(
        &mut self,
        name: impl Display,
        f: impl FnOnce(&mut Self) -> TreeResult<R>,
    ) -> TreeResult<R> {
        let Mode::Names { path, .. } = &mut self.mode else {
            return f(self);
        };
        let len = path.len();
        if len > 0 {
            path.push('.');
        }
        let _ = write!(path, "{name}");
        if path.len() == len + usize::from(len > 0) {
            path.truncate(len);
        }
        let out = f(self);
        if let Mode::Names { path, .. } = &mut self.mode {
            path.truncate(len);
        }
        out
    }

    /// Whether the value [`Tree::fields`] returns is thrown away, so the values
    /// [`field`](Self::field) returns are placeholders.
    pub fn collecting(&self) -> bool {
        !matches!(self.mode, Mode::Rebuild(_))
    }

    fn collect(mode: Mode<'a>) -> Mapper<'a> {
        Mapper {
            mode,
            hollow: Tensor::zeros(&[], DType::F32, &Device::cpu()).ok(),
        }
    }

    fn leaf(&mut self, value: &Tensor) -> TreeResult<Tensor> {
        match &mut self.mode {
            Mode::Leaves(out) => out.push(value.clone()),
            Mode::Names { path, out } => out.push(path.clone()),
            Mode::Rebuild(leaves) => return leaves.next().ok_or(TreeError::TooFewLeaves),
        }
        Ok(self.hollow.as_ref().unwrap_or(value).clone())
    }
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
pub fn leaves<T: Tree>(tree: &T) -> Vec<Tensor> {
    let mut out = Vec::new();
    let done = tree.fields(&mut Mapper::collect(Mode::Leaves(&mut out)));
    debug_assert!(done.is_ok(), "Tree::fields failed while collecting leaves");
    out
}

/// The number of leaves of `tree`.
pub fn leaf_count<T: Tree>(tree: &T) -> usize {
    leaves(tree).len()
}

/// The leaf names of `tree`.
pub fn names<T: Tree>(tree: &T) -> Vec<String> {
    let mut out = Vec::new();
    let done = tree.fields(&mut Mapper::collect(Mode::Names {
        path: String::new(),
        out: &mut out,
    }));
    debug_assert!(done.is_ok(), "Tree::fields failed while collecting names");
    out
}

/// `like` rebuilt from exactly `leaves`.
pub fn from_leaves<T: Tree>(like: &T, leaves: Vec<Tensor>) -> TreeResult<T> {
    let got = leaves.len();
    let mut rest = leaves.into_iter();
    let rebuilt = like.fields(&mut Mapper {
        mode: Mode::Rebuild(&mut rest),
        hollow: None,
    });
    let left = rest.len();
    match rebuilt {
        Ok(tree) if left == 0 => Ok(tree),
        Ok(_) => Err(TreeError::LeafCount {
            expected: got - left,
            got,
        }),
        Err(TreeError::TooFewLeaves) => Err(TreeError::LeafCount {
            expected: leaf_count(like),
            got,
        }),
        Err(error) => Err(error),
    }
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
pub fn zip_map<T: Tree, U: Tree, E: From<TreeError>>(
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
pub fn named_leaves<T: Tree>(tree: &T) -> BTreeMap<String, Tensor> {
    names(tree).into_iter().zip(leaves(tree)).collect()
}

impl Tree for Tensor {
    fn fields(&self, m: &mut Mapper<'_>) -> TreeResult<Tensor> {
        m.leaf(self)
    }
}

impl Tree for () {
    fn fields(&self, _: &mut Mapper<'_>) -> TreeResult<()> {
        Ok(())
    }
}

fn statics_of_value(value: impl Hash, mut state: &mut dyn Hasher) {
    value.hash(&mut state);
}

/// A plain value that is not a leaf; [`jit`](crate::trace::jit) compiles once per value.
impl Tree for bool {
    fn fields(&self, _: &mut Mapper<'_>) -> TreeResult<bool> {
        Ok(*self)
    }

    fn statics(&self, state: &mut dyn Hasher) {
        statics_of_value(self, state);
    }
}

impl Tree for usize {
    fn fields(&self, _: &mut Mapper<'_>) -> TreeResult<usize> {
        Ok(*self)
    }

    fn statics(&self, state: &mut dyn Hasher) {
        statics_of_value(self, state);
    }
}

impl Tree for u32 {
    fn fields(&self, _: &mut Mapper<'_>) -> TreeResult<u32> {
        Ok(*self)
    }

    fn statics(&self, state: &mut dyn Hasher) {
        statics_of_value(self, state);
    }
}

impl Tree for u64 {
    fn fields(&self, _: &mut Mapper<'_>) -> TreeResult<u64> {
        Ok(*self)
    }

    fn statics(&self, state: &mut dyn Hasher) {
        statics_of_value(self, state);
    }
}

impl Tree for i32 {
    fn fields(&self, _: &mut Mapper<'_>) -> TreeResult<i32> {
        Ok(*self)
    }

    fn statics(&self, state: &mut dyn Hasher) {
        statics_of_value(self, state);
    }
}

impl Tree for i64 {
    fn fields(&self, _: &mut Mapper<'_>) -> TreeResult<i64> {
        Ok(*self)
    }

    fn statics(&self, state: &mut dyn Hasher) {
        statics_of_value(self, state);
    }
}

impl Tree for f32 {
    fn fields(&self, _: &mut Mapper<'_>) -> TreeResult<f32> {
        Ok(*self)
    }

    fn statics(&self, state: &mut dyn Hasher) {
        statics_of_value(self.to_bits(), state);
    }
}

impl Tree for f64 {
    fn fields(&self, _: &mut Mapper<'_>) -> TreeResult<f64> {
        Ok(*self)
    }

    fn statics(&self, state: &mut dyn Hasher) {
        statics_of_value(self.to_bits(), state);
    }
}

/// `None` adds no leaves; `Some` adds the leaves of its value under the same name.
impl<T: Tree> Tree for Option<T> {
    fn fields(&self, m: &mut Mapper<'_>) -> TreeResult<Option<T>> {
        self.as_ref().map(|inner| inner.fields(m)).transpose()
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.is_some().hash(&mut state);
        if let Some(inner) = self {
            inner.statics(state);
        }
    }
}

impl<T: Tree> Tree for Box<T> {
    fn fields(&self, m: &mut Mapper<'_>) -> TreeResult<Box<T>> {
        Ok(Box::new((**self).fields(m)?))
    }

    fn statics(&self, state: &mut dyn Hasher) {
        (**self).statics(state);
    }
}

/// Items are named by position.
impl<T: Tree> Tree for Vec<T> {
    fn fields(&self, m: &mut Mapper<'_>) -> TreeResult<Vec<T>> {
        if m.collecting() {
            for (index, item) in self.iter().enumerate() {
                m.field(index, item)?;
            }
            return Ok(Vec::new());
        }
        self.iter()
            .enumerate()
            .map(|(index, item)| m.field(index, item))
            .collect()
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.len().hash(&mut state);
        for item in self {
            item.statics(state);
        }
    }
}

impl<T: Tree, const N: usize> Tree for [T; N] {
    fn fields(&self, m: &mut Mapper<'_>) -> TreeResult<[T; N]> {
        let items = self
            .iter()
            .enumerate()
            .map(|(index, item)| m.field(index, item))
            .collect::<TreeResult<Vec<T>>>()?;
        items.try_into().map_err(|_| TreeError::TooFewLeaves)
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.len().hash(&mut state);
        for item in self {
            item.statics(state);
        }
    }
}

/// Items are named by key.
impl<T: Tree> Tree for BTreeMap<String, T> {
    fn fields(&self, m: &mut Mapper<'_>) -> TreeResult<BTreeMap<String, T>> {
        if m.collecting() {
            for (name, item) in self {
                m.field(name, item)?;
            }
            return Ok(BTreeMap::new());
        }
        self.iter()
            .map(|(name, item)| Ok((name.clone(), m.field(name, item)?)))
            .collect()
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.len().hash(&mut state);
        for (name, item) in self {
            name.hash(&mut state);
            item.statics(state);
        }
    }
}

/// Items are named by position.
impl<A: Tree, B: Tree> Tree for (A, B) {
    fn fields(&self, m: &mut Mapper<'_>) -> TreeResult<(A, B)> {
        Ok((m.field(0, &self.0)?, m.field(1, &self.1)?))
    }

    fn statics(&self, state: &mut dyn Hasher) {
        self.0.statics(state);
        self.1.statics(state);
    }
}

impl<A: Tree, B: Tree, C: Tree> Tree for (A, B, C) {
    fn fields(&self, m: &mut Mapper<'_>) -> TreeResult<(A, B, C)> {
        Ok((
            m.field(0, &self.0)?,
            m.field(1, &self.1)?,
            m.field(2, &self.2)?,
        ))
    }

    fn statics(&self, state: &mut dyn Hasher) {
        self.0.statics(state);
        self.1.statics(state);
        self.2.statics(state);
    }
}

impl<A: Tree, B: Tree, C: Tree, D: Tree> Tree for (A, B, C, D) {
    fn fields(&self, m: &mut Mapper<'_>) -> TreeResult<(A, B, C, D)> {
        Ok((
            m.field(0, &self.0)?,
            m.field(1, &self.1)?,
            m.field(2, &self.2)?,
            m.field(3, &self.3)?,
        ))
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
    use crate::nn::{BlockNorm, Linear, Lstm, RecurrentConfig, TransformerBlock};
    use crate::trace::check::{assert_near, gpu, host64, rand};
    use crate::trace::{TraceError, TraceResult, jit, value_and_grad};

    struct Affine {
        w: Tensor,
        b: Option<Tensor>,
        scale: f64,
    }

    impl Tree for Affine {
        fn fields(&self, m: &mut Mapper<'_>) -> TreeResult<Affine> {
            Ok(Affine {
                w: m.field("w", &self.w)?,
                b: m.field("b", &self.b)?,
                scale: self.scale,
            })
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

    #[test]
    fn nested_names_keep_their_paths_and_rebuild_takes_exactly_as_many_leaves() {
        let cpu = Device::cpu();
        let f32 = DType::F32;
        let norm = BlockNorm::Layer(1e-5);
        let block = TransformerBlock::new(8, 2, 16, norm, 1, f32, &cpu).unwrap();
        let both = RecurrentConfig {
            bidirectional: true,
            dropout: 0.0,
        };
        let lstm = Lstm::new(3, 4, 1, both, 2, f32, &cpu).unwrap();
        let head = Linear::new(2, 2, false, 3, f32, &cpu).unwrap();
        let model = (
            vec![block],
            lstm,
            BTreeMap::from([("cls".to_string(), head)]),
        );
        let want = [
            "0.0.ln1.weight",
            "0.0.ln1.bias",
            "0.0.attn.qkv.weight",
            "0.0.attn.qkv.bias",
            "0.0.attn.proj.weight",
            "0.0.attn.proj.bias",
            "0.0.ln2.weight",
            "0.0.ln2.bias",
            "0.0.up.weight",
            "0.0.up.bias",
            "0.0.down.weight",
            "0.0.down.bias",
            "1.weight_ih_l0",
            "1.weight_hh_l0",
            "1.bias_ih_l0",
            "1.bias_hh_l0",
            "1.weight_ih_l0_reverse",
            "1.weight_hh_l0_reverse",
            "1.bias_ih_l0_reverse",
            "1.bias_hh_l0_reverse",
            "2.cls.weight",
        ];
        assert_eq!(names(&model), want);
        let flat = leaves(&model);
        let n = want.len();
        assert_eq!(flat.len(), n);
        let mut extra = flat.clone();
        extra.push(flat[0].clone());
        let count = |got| Some(TreeError::LeafCount { expected: n, got });
        assert_eq!(from_leaves(&model, extra).err(), count(n + 1));
        assert_eq!(from_leaves(&model, flat[1..].to_vec()).err(), count(n - 1));
        let rebuilt = from_leaves(&model, flat.clone()).unwrap();
        assert_eq!(names(&rebuilt), want);
    }
}
