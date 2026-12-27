use numina::DType;
use std::hash::{Hash, Hasher};

use super::error::{NnError, NnResult};
use super::functional;
use super::init::{Init, fold_seed};
use crate::device::Device;
use crate::tensor::{RandomKind, Tensor};
use crate::tree::{Tree, TreeResult, join};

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
pub struct RecurrentConfig {
    /// Run a second pass over the sequence backwards in every layer and concatenate both
    /// outputs, so a layer yields `2 * hidden` features and the state has one entry per
    /// layer and direction, ordered layer by layer, forward then reverse.
    pub bidirectional: bool,
    /// Probability of zeroing the outputs of every layer but the last when a key is
    /// given, in `[0, 1)`.
    pub dropout: f64,
}

impl RecurrentConfig {
    fn directions(&self) -> usize {
        if self.bidirectional { 2 } else { 1 }
    }
}

/// Weights of one layer and direction: `[weight_ih, weight_hh, bias_ih, bias_hh]`, shaped
/// `[gates * hidden, in]`, `[gates * hidden, hidden]`, `[gates * hidden]` twice.
pub type RecurrentWeights = [Tensor; 4];

/// Hidden and cell state of an [`Lstm`], one `[batch, hidden]` entry per layer and
/// direction.
#[derive(Debug, Clone)]
pub struct LstmState {
    pub h: Vec<Tensor>,
    pub c: Vec<Tensor>,
}

impl Tree for LstmState {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        self.h.leaves(out);
        self.c.leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<LstmState> {
        Ok(LstmState {
            h: self.h.rebuild(leaves)?,
            c: self.c.rebuild(leaves)?,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        self.h.names(&join(prefix, "h"), out);
        self.c.names(&join(prefix, "c"), out);
    }
}

#[allow(clippy::too_many_arguments)]
fn new_layers(
    cell: Cell,
    input: usize,
    hidden: usize,
    layers: usize,
    config: RecurrentConfig,
    seed: u64,
    dtype: DType,
    device: &Device,
) -> NnResult<Vec<RecurrentWeights>> {
    if input == 0 || hidden == 0 || layers == 0 {
        return Err(NnError::InvalidConfig {
            module: cell.module(),
            field: "size",
        });
    }
    if !(0.0..1.0).contains(&config.dropout) {
        return Err(NnError::InvalidConfig {
            module: cell.module(),
            field: "dropout",
        });
    }
    let directions = config.directions();
    let bound = 1.0 / (hidden as f64).sqrt();
    let init = Init::Uniform {
        low: -bound,
        high: bound,
    };
    let gh = cell.gates() * hidden;
    (0..layers * directions)
        .map(|index| {
            let seed = fold_seed(seed, index as u32);
            let width = if index < directions {
                input
            } else {
                hidden * directions
            };
            let make = |shape: &[usize], field: u32| {
                init.tensor(shape, dtype, fold_seed(seed, field), device)
            };
            Ok([
                make(&[gh, width], 0)?,
                make(&[gh, hidden], 1)?,
                make(&[gh], 2)?,
                make(&[gh], 3)?,
            ])
        })
        .collect()
}

fn layer_names(
    layers: &[RecurrentWeights],
    directions: usize,
    prefix: &str,
    out: &mut Vec<String>,
) {
    for index in 0..layers.len() {
        let (depth, direction) = (index / directions, index % directions);
        let suffix = if direction == 1 { "_reverse" } else { "" };
        for name in ["weight_ih", "weight_hh", "bias_ih", "bias_hh"] {
            out.push(join(prefix, &format!("{name}_l{depth}{suffix}")));
        }
    }
}

fn step(
    cell: Cell,
    hidden: usize,
    layer: &RecurrentWeights,
    x_proj: &Tensor,
    h: &Tensor,
    c: &Tensor,
) -> NnResult<(Tensor, Tensor)> {
    let h_proj = functional::linear(h, &layer[1], Some(&layer[3]))?;
    let hs = hidden;
    match cell {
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

type Cells = (Vec<Tensor>, Vec<Tensor>);

fn run(
    cell: Cell,
    layers: &[RecurrentWeights],
    config: RecurrentConfig,
    x: &Tensor,
    state: Option<Cells>,
    key: Option<&Tensor>,
) -> NnResult<(Tensor, Cells)> {
    let invalid = |field| NnError::InvalidConfig {
        module: cell.module(),
        field,
    };
    let directions = config.directions();
    if layers.is_empty() || layers.len() % directions != 0 {
        return Err(invalid("layers"));
    }
    let hidden = match layers[0][1].dims() {
        &[rows, hidden] if rows == cell.gates() * hidden && hidden > 0 => hidden,
        _ => return Err(invalid("weight_hh")),
    };
    let dims = x.dims();
    if dims.len() != 3 || dims[1] == 0 {
        return Err(NnError::InvalidInput {
            module: cell.module(),
            dims: dims.to_vec(),
        });
    }
    let (batch, time) = (dims[0], dims[1]);
    let (mut h, mut c) = match state {
        Some(cells) => cells,
        None => {
            let zeros = |_| Tensor::zeros(&[batch, hidden], x.dtype(), &x.device());
            let h = (0..layers.len())
                .map(zeros)
                .collect::<Result<Vec<_>, _>>()?;
            (h.clone(), h)
        }
    };
    if h.len() != layers.len() || c.len() != layers.len() {
        return Err(NnError::InvalidInput {
            module: cell.module(),
            dims: vec![h.len(), c.len()],
        });
    }
    let depth = layers.len() / directions;
    let masks = match key {
        Some(key) if config.dropout > 0.0 && depth > 1 => {
            if !(0.0..1.0).contains(&config.dropout) {
                return Err(NnError::InvalidProbability { p: config.dropout });
            }
            let kind = RandomKind::Mask {
                p: config.dropout as f32,
            };
            let shape = [depth - 1, batch, time, hidden * directions];
            Some(Tensor::random(kind, &shape, x.dtype(), key)?)
        }
        _ => None,
    };
    let mut current = x.clone();
    for depth_index in 0..depth {
        let mut sides = Vec::with_capacity(directions);
        for direction in 0..directions {
            let index = depth_index * directions + direction;
            let layer = &layers[index];
            let projected = functional::linear(&current, &layer[0], Some(&layer[2]))?;
            let mut outputs = Vec::with_capacity(time);
            for s in 0..time {
                let t = if direction == 0 { s } else { time - 1 - s };
                let x_proj = projected.narrow(1, t, 1)?.squeeze(1)?;
                let (next_h, next_c) = step(cell, hidden, layer, &x_proj, &h[index], &c[index])?;
                outputs.push(next_h.clone());
                h[index] = next_h;
                c[index] = next_c;
            }
            if direction == 1 {
                outputs.reverse();
            }
            sides.push(Tensor::stack(&outputs, 1)?);
        }
        current = match &sides[..] {
            [only] => only.clone(),
            _ => Tensor::cat(&sides, 2)?,
        };
        if let Some(masks) = &masks
            && depth_index + 1 < depth
        {
            current = current.mul(&masks.narrow(0, depth_index, 1)?.squeeze(0)?)?;
        }
    }
    Ok((current, (h, c)))
}

/// Stacked LSTM over `[batch, time, features]`, with parameters named as in PyTorch
/// (`weight_ih_l0`, ...) and gates ordered input, forget, cell, output. `layers` holds one
/// entry per layer and direction, ordered layer by layer, forward then reverse.
#[derive(Debug, Clone)]
pub struct Lstm {
    pub layers: Vec<RecurrentWeights>,
    pub config: RecurrentConfig,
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
        Lstm::with_config(
            input,
            hidden,
            layers,
            RecurrentConfig::default(),
            seed,
            dtype,
            device,
        )
    }

    /// [`new`](Self::new) with bidirectional layers and dropout between layers.
    pub fn with_config(
        input: usize,
        hidden: usize,
        layers: usize,
        config: RecurrentConfig,
        seed: u64,
        dtype: DType,
        device: &Device,
    ) -> NnResult<Lstm> {
        let layers = new_layers(
            Cell::Lstm,
            input,
            hidden,
            layers,
            config,
            seed,
            dtype,
            device,
        )?;
        Ok(Lstm { layers, config })
    }

    /// Outputs `[batch, time, hidden]` of the last layer and the final state, starting
    /// from `state` or zeros. With a `key` the outputs of every layer but the last are
    /// dropped out with masks drawn from it.
    pub fn forward(
        &self,
        x: &Tensor,
        state: Option<&LstmState>,
        key: Option<&Tensor>,
    ) -> NnResult<(Tensor, LstmState)> {
        let cells = state.map(|s| (s.h.clone(), s.c.clone()));
        let (output, (h, c)) = run(Cell::Lstm, &self.layers, self.config, x, cells, key)?;
        Ok((output, LstmState { h, c }))
    }
}

impl Tree for Lstm {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        self.layers.leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Lstm> {
        Ok(Lstm {
            layers: self.layers.rebuild(leaves)?,
            config: self.config,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        layer_names(&self.layers, self.config.directions(), prefix, out);
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.layers.statics(state);
        self.config.bidirectional.hash(&mut state);
        self.config.dropout.to_bits().hash(&mut state);
    }
}

/// Stacked GRU over `[batch, time, features]`, with parameters named as in PyTorch and
/// gates ordered reset, update, new. `layers` is laid out as in [`Lstm`].
#[derive(Debug, Clone)]
pub struct Gru {
    pub layers: Vec<RecurrentWeights>,
    pub config: RecurrentConfig,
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
        Gru::with_config(
            input,
            hidden,
            layers,
            RecurrentConfig::default(),
            seed,
            dtype,
            device,
        )
    }

    /// [`new`](Self::new) with bidirectional layers and dropout between layers.
    pub fn with_config(
        input: usize,
        hidden: usize,
        layers: usize,
        config: RecurrentConfig,
        seed: u64,
        dtype: DType,
        device: &Device,
    ) -> NnResult<Gru> {
        let layers = new_layers(
            Cell::Gru,
            input,
            hidden,
            layers,
            config,
            seed,
            dtype,
            device,
        )?;
        Ok(Gru { layers, config })
    }

    /// Outputs `[batch, time, hidden]` of the last layer and the final hidden state of
    /// each layer, starting from `state` or zeros. `key` is as in [`Lstm::forward`].
    pub fn forward(
        &self,
        x: &Tensor,
        state: Option<&[Tensor]>,
        key: Option<&Tensor>,
    ) -> NnResult<(Tensor, Vec<Tensor>)> {
        let cells = state.map(|h| (h.to_vec(), h.to_vec()));
        let (output, (h, _)) = run(Cell::Gru, &self.layers, self.config, x, cells, key)?;
        Ok((output, h))
    }
}

impl Tree for Gru {
    fn leaves(&self, out: &mut Vec<Tensor>) {
        self.layers.leaves(out);
    }

    fn rebuild(&self, leaves: &mut dyn Iterator<Item = Tensor>) -> TreeResult<Gru> {
        Ok(Gru {
            layers: self.layers.rebuild(leaves)?,
            config: self.config,
        })
    }

    fn names(&self, prefix: &str, out: &mut Vec<String>) {
        layer_names(&self.layers, self.config.directions(), prefix, out);
    }

    fn statics(&self, mut state: &mut dyn Hasher) {
        self.layers.statics(state);
        self.config.bidirectional.hash(&mut state);
        self.config.dropout.to_bits().hash(&mut state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::check::{check_device, check_numeric, input};
    use crate::tree::names;

    fn sigmoid(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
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

    fn host(t: &Tensor) -> Vec<f32> {
        t.to_vec::<f32>().unwrap()
    }

    #[test]
    fn single_unit_matches_the_cell_equations() {
        let cpu = Device::cpu();
        let xs = [0.5f32, -1.0, 2.0];
        let x = Tensor::from_vec(xs.to_vec(), &[1, 3, 1], &cpu).unwrap();
        let (w, b) = ([0.7, -0.4, 0.0], [0.1, -0.2, 0.0]);
        let weights = |cell: Cell| -> RecurrentWeights {
            let g = cell.gates();
            let spread = |base: f64, dims: &[usize]| {
                let values = (0..g).map(|k| base as f32 + k as f32 * 0.1).collect();
                Tensor::from_vec(values, dims, &cpu).unwrap()
            };
            [
                spread(w[0], &[g, 1]),
                spread(w[1], &[g, 1]),
                spread(b[0], &[g]),
                spread(b[1], &[g]),
            ]
        };
        let mut lstm = Lstm::new(1, 1, 1, 1, DType::F32, &cpu).unwrap();
        let mut gru = Gru::new(1, 1, 1, 1, DType::F32, &cpu).unwrap();
        lstm.layers[0] = weights(Cell::Lstm);
        gru.layers[0] = weights(Cell::Gru);
        let xs64: Vec<f64> = xs.iter().map(|&v| v as f64).collect();
        for (cell, got) in [
            (Cell::Lstm, lstm.forward(&x, None, None).unwrap().0),
            (Cell::Gru, gru.forward(&x, None, None).unwrap().0),
        ] {
            let want = scalar_reference(cell, w, b, &xs64);
            for (a, e) in host(&got).iter().zip(want) {
                assert!((*a as f64 - e).abs() < 1e-5, "{cell:?}: {a} vs {e}");
            }
        }
    }

    #[test]
    fn state_carries_across_chunks_and_gradients_flow() {
        let cpu = Device::cpu();
        let lstm = Lstm::new(3, 4, 2, 5, DType::F32, &cpu).unwrap();
        let data: Vec<f32> = (0..24).map(|i| (i as f32 * 0.37).sin()).collect();
        let x = Tensor::from_vec(data, &[2, 4, 3], &cpu).unwrap();
        let (full, _) = lstm.forward(&x, None, None).unwrap();
        let (head, state) = lstm
            .forward(&x.narrow(1, 0, 2).unwrap(), None, None)
            .unwrap();
        let (tail, _) = lstm
            .forward(&x.narrow(1, 2, 2).unwrap(), Some(&state), None)
            .unwrap();
        let joined = Tensor::cat(&[head, tail], 1).unwrap();
        assert_eq!(host(&full), host(&joined));
        assert_eq!(names(&lstm).len(), 8);
        assert!(Lstm::new(3, 0, 1, 1, DType::F32, &cpu).is_err());

        let op = |v: &[Tensor]| {
            let layer = Gru::new(2, 3, 2, 7, v[0].dtype(), &v[0].device()).unwrap();
            let state = [v[1].clone(), v[2].clone()];
            Ok(layer.forward(&v[0], Some(&state), None)?.0)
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
    fn bidirectional_halves_match_one_way_runs_and_dropout_follows_the_key() {
        let cpu = Device::cpu();
        let options = RecurrentConfig {
            bidirectional: true,
            dropout: 0.0,
        };
        let bi = Lstm::with_config(3, 2, 1, options, 4, DType::F32, &cpu).unwrap();
        assert_eq!(names(&bi)[4], "weight_ih_l0_reverse");
        let data: Vec<f32> = (0..18).map(|i| (i as f32 * 0.41).cos()).collect();
        let x = Tensor::from_vec(data.clone(), &[2, 3, 3], &cpu).unwrap();
        let (out, state) = bi.forward(&x, None, None).unwrap();
        assert_eq!((out.dims(), state.h.len()), (&[2usize, 3, 4][..], 2));
        let direct = host(&out);
        let mut flipped = vec![0.0f32; 18];
        for row in 0..6 {
            let (b, t) = (row / 3, row % 3);
            let dst = (b * 3 + (2 - t)) * 3;
            flipped[dst..dst + 3].copy_from_slice(&data[row * 3..row * 3 + 3]);
        }
        let mirrored = Tensor::from_vec(flipped, &[2, 3, 3], &cpu).unwrap();
        for (side, input) in [(0usize, x), (1, mirrored)] {
            let mut one = Lstm::new(3, 2, 1, 1, DType::F32, &cpu).unwrap();
            one.layers[0] = bi.layers[side].clone();
            let got = host(&one.forward(&input, None, None).unwrap().0);
            for row in 0..6 {
                let (b, t) = (row / 3, row % 3);
                let at = if side == 0 { t } else { 2 - t };
                for f in 0..2 {
                    let want = direct[row * 4 + side * 2 + f];
                    assert!((got[(b * 3 + at) * 2 + f] - want).abs() < 1e-6);
                }
            }
        }

        let dropped = RecurrentConfig {
            bidirectional: false,
            dropout: 0.5,
        };
        let gru = Gru::with_config(3, 4, 2, dropped, 1, DType::F32, &cpu).unwrap();
        let x = Tensor::from_vec(data, &[2, 3, 3], &cpu).unwrap();
        let run = |key: Option<&Tensor>| host(&gru.forward(&x, None, key).unwrap().0);
        let key = Tensor::random_key(3, 0, &cpu).unwrap();
        let plain = run(None);
        assert_eq!(plain, run(None));
        assert_eq!(run(Some(&key)), run(Some(&key)));
        assert_ne!(plain, run(Some(&key)));
        let bad = RecurrentConfig {
            bidirectional: false,
            dropout: 1.0,
        };
        assert!(Lstm::with_config(3, 2, 2, bad, 1, DType::F32, &cpu).is_err());
    }
}
