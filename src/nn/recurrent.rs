use std::sync::atomic::{AtomicU64, Ordering};

use numina::DType;

use super::error::{NnError, NnResult};
use super::init::Init;
use super::module::{Module, moved};
use crate::autodiff::{Var, functional};
use crate::device::Device;
use crate::tensor::Tensor;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cell {
    Lstm,
    Gru,
}

impl Cell {
    fn gates(self) -> usize {
        match self {
            Cell::Lstm => 4,
            Cell::Gru => 3,
        }
    }

    fn module(self) -> &'static str {
        match self {
            Cell::Lstm => "Lstm",
            Cell::Gru => "Gru",
        }
    }
}

/// Shape of a recurrent stack beyond its sizes.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RecurrentOptions {
    /// Run a second pass over the sequence backwards in every layer and concatenate both
    /// outputs, so a layer yields `2 * hidden` features and the state has one entry per
    /// layer and direction, ordered layer by layer, forward then reverse.
    pub bidirectional: bool,
    /// Probability of zeroing the outputs of every layer but the last while training, in
    /// `[0, 1)`.
    pub dropout: f64,
}

#[derive(Debug)]
struct Layer {
    w_ih: Var,
    w_hh: Var,
    b_ih: Var,
    b_hh: Var,
}

/// Hidden and cell state of an [`Lstm`], one `[batch, hidden]` entry per layer.
#[derive(Debug, Clone)]
pub struct LstmState {
    pub h: Vec<Var>,
    pub c: Vec<Var>,
}

#[derive(Debug)]
struct Stack {
    cell: Cell,
    layers: Vec<Layer>,
    hidden: usize,
    directions: usize,
    dropout: f64,
    seed: u64,
    calls: AtomicU64,
    training: bool,
}

type Cells = (Vec<Var>, Vec<Var>);

impl Stack {
    #[allow(clippy::too_many_arguments)]
    fn new(
        cell: Cell,
        input: usize,
        hidden: usize,
        layers: usize,
        options: RecurrentOptions,
        seed: u64,
        dtype: DType,
        device: &Device,
    ) -> NnResult<Stack> {
        if input == 0 || hidden == 0 || layers == 0 {
            return Err(NnError::InvalidConfig {
                module: cell.module(),
                field: "size",
            });
        }
        if !(0.0..1.0).contains(&options.dropout) {
            return Err(NnError::InvalidConfig {
                module: cell.module(),
                field: "dropout",
            });
        }
        let directions = if options.bidirectional { 2 } else { 1 };
        let bound = 1.0 / (hidden as f64).sqrt();
        let init = Init::Uniform {
            low: -bound,
            high: bound,
        };
        let gh = cell.gates() * hidden;
        let mut stack = Vec::with_capacity(layers * directions);
        for index in 0..layers * directions {
            let seed = seed + 4 * index as u64;
            let width = if index < directions {
                input
            } else {
                hidden * directions
            };
            let make = |shape: &[usize], offset: u64| -> NnResult<Var> {
                Ok(Var::parameter(init.tensor(
                    shape,
                    dtype,
                    seed + offset,
                    device,
                )?))
            };
            stack.push(Layer {
                w_ih: make(&[gh, width], 0)?,
                w_hh: make(&[gh, hidden], 1)?,
                b_ih: make(&[gh], 2)?,
                b_hh: make(&[gh], 3)?,
            });
        }
        Ok(Stack {
            cell,
            layers: stack,
            hidden,
            directions,
            dropout: options.dropout,
            seed: seed.wrapping_add(0x9e37_79b9),
            calls: AtomicU64::new(0),
            training: true,
        })
    }

    fn zeros(&self, batch: usize, like: &Var) -> NnResult<Vec<Var>> {
        (0..self.layers.len())
            .map(|_| {
                let zeros = Tensor::zeros(&[batch, self.hidden], like.dtype(), &like.device())?;
                Ok(Var::new(zeros))
            })
            .collect()
    }

    fn step(&self, layer: &Layer, x_proj: &Var, h: &Var, c: &Var) -> NnResult<(Var, Var)> {
        let h_proj = functional::linear(h, &layer.w_hh, Some(&layer.b_hh))?;
        let hs = self.hidden;
        match self.cell {
            Cell::Lstm => {
                let gates = x_proj.add(&h_proj)?;
                let i = gates.narrow(1, 0, hs)?.sigmoid()?;
                let f = gates.narrow(1, hs, hs)?.sigmoid()?;
                let g = gates.narrow(1, 2 * hs, hs)?.tanh()?;
                let o = gates.narrow(1, 3 * hs, hs)?.sigmoid()?;
                let c = f.mul(c)?.add(&i.mul(&g)?)?;
                Ok((o.mul(&c.tanh()?)?, c))
            }
            Cell::Gru => {
                let r = x_proj
                    .narrow(1, 0, hs)?
                    .add(&h_proj.narrow(1, 0, hs)?)?
                    .sigmoid()?;
                let z = x_proj
                    .narrow(1, hs, hs)?
                    .add(&h_proj.narrow(1, hs, hs)?)?
                    .sigmoid()?;
                let n = x_proj
                    .narrow(1, 2 * hs, hs)?
                    .add(&r.mul(&h_proj.narrow(1, 2 * hs, hs)?)?)?
                    .tanh()?;
                let keep = z.mul(h)?;
                let new = z.neg()?.add_scalar(1.0)?.mul(&n)?;
                Ok((new.add(&keep)?, c.clone()))
            }
        }
    }

    fn run(&self, x: &Var, state: Option<Cells>) -> NnResult<(Var, Cells)> {
        let dims = x.dims();
        if dims.len() != 3 || dims[1] == 0 {
            return Err(NnError::InvalidInput {
                module: self.cell.module(),
                dims,
            });
        }
        let (batch, time) = (dims[0], dims[1]);
        let (mut h, mut c) = match state {
            Some((h, c)) => (h, c),
            None => (self.zeros(batch, x)?, self.zeros(batch, x)?),
        };
        if h.len() != self.layers.len() || c.len() != self.layers.len() {
            return Err(NnError::InvalidInput {
                module: self.cell.module(),
                dims: vec![h.len(), c.len()],
            });
        }
        let mut current = x.clone();
        let depth = self.layers.len() / self.directions;
        for depth_index in 0..depth {
            let mut sides = Vec::with_capacity(self.directions);
            for direction in 0..self.directions {
                let index = depth_index * self.directions + direction;
                let layer = &self.layers[index];
                let projected = functional::linear(&current, &layer.w_ih, Some(&layer.b_ih))?;
                let mut outputs = Vec::with_capacity(time);
                for step in 0..time {
                    let t = if direction == 0 {
                        step
                    } else {
                        time - 1 - step
                    };
                    let x_proj = projected.narrow(1, t, 1)?.squeeze(1)?;
                    let (next_h, next_c) = self.step(layer, &x_proj, &h[index], &c[index])?;
                    outputs.push(next_h.clone());
                    h[index] = next_h;
                    c[index] = next_c;
                }
                if direction == 1 {
                    outputs.reverse();
                }
                sides.push(Var::stack(&outputs, 1)?);
            }
            current = match &sides[..] {
                [only] => only.clone(),
                _ => Var::cat(&sides, 2)?,
            };
            if self.training && self.dropout > 0.0 && depth_index + 1 < depth {
                let seed = self
                    .seed
                    .wrapping_add(self.calls.fetch_add(1, Ordering::Relaxed));
                let key = Tensor::random_key(seed, 0, &current.device())?;
                current = functional::dropout(&current, self.dropout, &key, true)?;
            }
        }
        Ok((current, (h, c)))
    }

    fn parameters(&self) -> Vec<(String, Var)> {
        let mut parameters = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            let (depth, direction) = (index / self.directions, index % self.directions);
            let suffix = if direction == 1 { "_reverse" } else { "" };
            for (name, var) in [
                ("weight_ih", &layer.w_ih),
                ("weight_hh", &layer.w_hh),
                ("bias_ih", &layer.b_ih),
                ("bias_hh", &layer.b_hh),
            ] {
                parameters.push((format!("{name}_l{depth}{suffix}"), var.clone()));
            }
        }
        parameters
    }

    fn to(&mut self, device: &Device) -> NnResult<()> {
        for layer in &mut self.layers {
            layer.w_ih = moved(&layer.w_ih, device)?;
            layer.w_hh = moved(&layer.w_hh, device)?;
            layer.b_ih = moved(&layer.b_ih, device)?;
            layer.b_hh = moved(&layer.b_hh, device)?;
        }
        Ok(())
    }
}

/// Stacked LSTM over `[batch, time, features]`, with parameters named as
/// in PyTorch (`weight_ih_l0`, ...) and gates ordered input, forget, cell, output.
#[derive(Debug)]
pub struct Lstm {
    stack: Stack,
}

impl Lstm {
    /// `layers` stacked layers of `hidden` units; weights drawn uniformly from
    /// `±1 / sqrt(hidden)`.
    pub fn new(
        input: usize,
        hidden: usize,
        layers: usize,
        seed: u64,
        dtype: DType,
        device: &Device,
    ) -> NnResult<Lstm> {
        Lstm::with_options(
            input,
            hidden,
            layers,
            RecurrentOptions::default(),
            seed,
            dtype,
            device,
        )
    }

    /// [`new`](Self::new) with bidirectional layers and dropout between layers.
    pub fn with_options(
        input: usize,
        hidden: usize,
        layers: usize,
        options: RecurrentOptions,
        seed: u64,
        dtype: DType,
        device: &Device,
    ) -> NnResult<Lstm> {
        let stack = Stack::new(
            Cell::Lstm,
            input,
            hidden,
            layers,
            options,
            seed,
            dtype,
            device,
        )?;
        Ok(Lstm { stack })
    }

    /// Outputs `[batch, time, hidden]` of the last layer and the final state, starting
    /// from `state` or zeros.
    pub fn run(&self, x: &Var, state: Option<LstmState>) -> NnResult<(Var, LstmState)> {
        let (output, (h, c)) = self.stack.run(x, state.map(|s| (s.h, s.c)))?;
        Ok((output, LstmState { h, c }))
    }
}

impl Module for Lstm {
    /// Outputs of the last layer from zero initial state.
    fn forward(&self, x: &Var) -> NnResult<Var> {
        Ok(self.run(x, None)?.0)
    }

    fn parameters(&self) -> Vec<(String, Var)> {
        self.stack.parameters()
    }

    fn train(&mut self, training: bool) {
        self.stack.training = training;
    }

    fn is_training(&self) -> bool {
        self.stack.training
    }

    fn to(&mut self, device: &Device) -> NnResult<()> {
        self.stack.to(device)
    }
}

/// Stacked GRU over `[batch, time, features]`, with parameters named as
/// in PyTorch and gates ordered reset, update, new.
#[derive(Debug)]
pub struct Gru {
    stack: Stack,
}

impl Gru {
    /// `layers` stacked layers of `hidden` units; weights drawn uniformly from
    /// `±1 / sqrt(hidden)`.
    pub fn new(
        input: usize,
        hidden: usize,
        layers: usize,
        seed: u64,
        dtype: DType,
        device: &Device,
    ) -> NnResult<Gru> {
        Gru::with_options(
            input,
            hidden,
            layers,
            RecurrentOptions::default(),
            seed,
            dtype,
            device,
        )
    }

    /// [`new`](Self::new) with bidirectional layers and dropout between layers.
    pub fn with_options(
        input: usize,
        hidden: usize,
        layers: usize,
        options: RecurrentOptions,
        seed: u64,
        dtype: DType,
        device: &Device,
    ) -> NnResult<Gru> {
        let stack = Stack::new(
            Cell::Gru,
            input,
            hidden,
            layers,
            options,
            seed,
            dtype,
            device,
        )?;
        Ok(Gru { stack })
    }

    /// Outputs `[batch, time, hidden]` of the last layer and the final hidden state of
    /// each layer, starting from `state` or zeros.
    pub fn run(&self, x: &Var, state: Option<Vec<Var>>) -> NnResult<(Var, Vec<Var>)> {
        let cells = match state {
            Some(h) => {
                let c = h.clone();
                Some((h, c))
            }
            None => None,
        };
        let (output, (h, _)) = self.stack.run(x, cells)?;
        Ok((output, h))
    }
}

impl Module for Gru {
    /// Outputs of the last layer from zero initial state.
    fn forward(&self, x: &Var) -> NnResult<Var> {
        Ok(self.run(x, None)?.0)
    }

    fn parameters(&self) -> Vec<(String, Var)> {
        self.stack.parameters()
    }

    fn train(&mut self, training: bool) {
        self.stack.training = training;
    }

    fn is_training(&self) -> bool {
        self.stack.training
    }

    fn to(&mut self, device: &Device) -> NnResult<()> {
        self.stack.to(device)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::check::{check_device, check_numeric, input};
    use crate::nn::autodiff_result;

    fn sigmoid(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    fn set(layer: &Var, values: &[f32]) {
        let value = Tensor::from_vec(values.to_vec(), &layer.dims(), &Device::cpu()).unwrap();
        layer.set_value(value).unwrap();
    }

    fn scalar_reference(cell: Cell, w: [f64; 3], b: [f64; 3], xs: &[f64]) -> Vec<f64> {
        let (mut h, mut c) = (0.0f64, 0.0f64);
        let mut out = Vec::new();
        for &x in xs {
            let input = |k: usize| x * (w[0] + 0.1 * k as f64) + b[0] + 0.1 * k as f64;
            let hidden = |k: usize, h: f64| h * (w[1] + 0.1 * k as f64) + b[1] + 0.1 * k as f64;
            match cell {
                Cell::Lstm => {
                    let gate = |k: usize| input(k) + hidden(k, h);
                    let (i, f) = (sigmoid(gate(0)), sigmoid(gate(1)));
                    let (g, o) = (gate(2).tanh(), sigmoid(gate(3)));
                    c = f * c + i * g;
                    h = o * c.tanh();
                }
                Cell::Gru => {
                    let r = sigmoid(input(0) + hidden(0, h));
                    let z = sigmoid(input(1) + hidden(1, h));
                    let n = (input(2) + r * hidden(2, h)).tanh();
                    h = (1.0 - z) * n + z * h;
                }
            }
            out.push(h);
        }
        out
    }

    #[test]
    fn single_unit_matches_the_cell_equations() {
        let cpu = Device::cpu();
        let xs = [0.5f32, -1.0, 2.0];
        let x = Var::new(Tensor::from_vec(xs.to_vec(), &[1, 3, 1], &cpu).unwrap());
        let (w, b) = ([0.7, -0.4, 0.0], [0.1, -0.2, 0.0]);
        let lstm = Lstm::new(1, 1, 1, 1, DType::F32, &cpu).unwrap();
        let gru = Gru::new(1, 1, 1, 1, DType::F32, &cpu).unwrap();
        for (params, cell) in [
            (lstm.parameters(), Cell::Lstm),
            (gru.parameters(), Cell::Gru),
        ] {
            let g = cell.gates();
            let spread =
                |base: f32| -> Vec<f32> { (0..g).map(|k| base + k as f32 * 0.1).collect() };
            set(&params[0].1, &spread(w[0] as f32));
            set(&params[1].1, &spread(w[1] as f32));
            set(&params[2].1, &spread(b[0] as f32));
            set(&params[3].1, &spread(b[1] as f32));
        }
        let xs64: Vec<f64> = xs.iter().map(|&v| v as f64).collect();
        for (cell, got) in [
            (Cell::Lstm, lstm.forward(&x).unwrap()),
            (Cell::Gru, gru.forward(&x).unwrap()),
        ] {
            let want = scalar_reference(cell, w, b, &xs64);
            let got = got.value().to_vec::<f32>().unwrap();
            for (a, e) in got.iter().zip(want) {
                assert!((*a as f64 - e).abs() < 1e-5, "{cell:?}: {a} vs {e}");
            }
        }
    }

    #[test]
    fn state_carries_across_chunks_and_gradients_flow() {
        let cpu = Device::cpu();
        let lstm = Lstm::new(3, 4, 2, 5, DType::F32, &cpu).unwrap();
        let data: Vec<f32> = (0..24).map(|i| (i as f32 * 0.37).sin()).collect();
        let x = Var::new(Tensor::from_vec(data, &[2, 4, 3], &cpu).unwrap());
        let (full, _) = lstm.run(&x, None).unwrap();
        let (head, state) = lstm.run(&x.narrow(1, 0, 2).unwrap(), None).unwrap();
        let (tail, _) = lstm.run(&x.narrow(1, 2, 2).unwrap(), Some(state)).unwrap();
        let joined = Var::cat(&[head, tail], 1).unwrap();
        assert_eq!(
            full.value().to_vec::<f32>().unwrap(),
            joined.value().to_vec::<f32>().unwrap()
        );
        assert_eq!(lstm.parameters().len(), 8);
        assert!(Lstm::new(3, 0, 1, 1, DType::F32, &cpu).is_err());

        let op = |v: &[Var]| {
            let dtype = v[0].dtype();
            let layer = Gru::new(2, 3, 2, 7, dtype, &v[0].device()).unwrap();
            autodiff_result(
                layer
                    .run(&v[0], Some(vec![v[1].clone(), v[2].clone()]))
                    .map(|r| r.0),
            )
        };
        let inputs = [
            input(&[2, 3, 2], 1, -1.0, 1.0),
            input(&[2, 3], 2, -1.0, 1.0),
            input(&[2, 3], 3, -1.0, 1.0),
        ];
        check_numeric(&op, &inputs, 1e-5);
        check_device(&op, &inputs, DType::F32, 5e-3);
    }

    #[test]
    fn bidirectional_halves_match_one_way_runs_and_dropout_guards_hold() {
        let cpu = Device::cpu();
        let options = RecurrentOptions {
            bidirectional: true,
            dropout: 0.0,
        };
        let bi = Lstm::with_options(3, 2, 1, options, 4, DType::F32, &cpu).unwrap();
        let params = bi.parameters();
        assert_eq!(params[4].0, "weight_ih_l0_reverse");
        let data: Vec<f32> = (0..18).map(|i| (i as f32 * 0.41).cos()).collect();
        let x = Tensor::from_vec(data.clone(), &[2, 3, 3], &cpu).unwrap();
        let (out, state) = bi.run(&Var::new(x.clone()), None).unwrap();
        assert_eq!((out.dims(), state.h.len()), (vec![2, 3, 4], 2));
        let direct = out.value().to_vec::<f32>().unwrap();
        let mut flipped = vec![0.0f32; 18];
        for row in 0..6 {
            let (b, t) = (row / 3, row % 3);
            let dst = (b * 3 + (2 - t)) * 3;
            flipped[dst..dst + 3].copy_from_slice(&data[row * 3..row * 3 + 3]);
        }
        let mirrored = Var::new(Tensor::from_vec(flipped, &[2, 3, 3], &cpu).unwrap());
        for (side, input) in [(0usize, Var::new(x)), (1, mirrored)] {
            let one = Lstm::new(3, 2, 1, 1, DType::F32, &cpu).unwrap();
            for (mine, theirs) in one.parameters().iter().zip(&params[side * 4..side * 4 + 4]) {
                mine.1.set_value(theirs.1.value()).unwrap();
            }
            let got = one
                .forward(&input)
                .unwrap()
                .value()
                .to_vec::<f32>()
                .unwrap();
            for row in 0..6 {
                let (b, t) = (row / 3, row % 3);
                let at = if side == 0 { t } else { 2 - t };
                for f in 0..2 {
                    let want = direct[row * 4 + side * 2 + f];
                    assert!((got[(b * 3 + at) * 2 + f] - want).abs() < 1e-6);
                }
            }
        }

        let dropped = RecurrentOptions {
            bidirectional: false,
            dropout: 0.5,
        };
        let mut gru = Gru::with_options(3, 4, 2, dropped, 1, DType::F32, &cpu).unwrap();
        let x = Var::new(Tensor::from_vec(data, &[2, 3, 3], &cpu).unwrap());
        let train = gru.forward(&x).unwrap().value().to_vec::<f32>().unwrap();
        gru.train(false);
        let first = gru.forward(&x).unwrap().value().to_vec::<f32>().unwrap();
        assert_eq!(
            first,
            gru.forward(&x).unwrap().value().to_vec::<f32>().unwrap()
        );
        assert_ne!(train, first);
        let bad = RecurrentOptions {
            bidirectional: false,
            dropout: 1.0,
        };
        assert!(Lstm::with_options(3, 2, 2, bad, 1, DType::F32, &cpu).is_err());
    }
}
