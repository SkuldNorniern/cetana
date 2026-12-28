use std::f64::consts::{FRAC_1_SQRT_2, PI};

use numina::DType;

use super::dense::Tensor;
use super::error::TensorResult;
use super::window::host_compute;
use crate::device::Device;
use crate::trace::{Op, record};

/// Float elementwise functions beyond the numina set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MathOp {
    /// Gauss error function.
    Erf,
    /// `1 - erf(x)` without the cancellation for large `x`.
    Erfc,
    /// GELU with the exact normal CDF, `x * Φ(x)`.
    GeluErf,
    /// `ln(1 + x)`, accurate near zero.
    Log1p,
    /// `e^x - 1`, accurate near zero.
    Expm1,
    /// `-1`, `0` or `1` by sign; zeros keep their sign and NaN stays NaN.
    Sign,
    Floor,
    Ceil,
    /// Nearest integer, ties to even.
    Round,
    /// `ln(1 + e^x)`, without overflow for large `x`.
    Softplus,
}

/// Float classification tests that give a bool tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FloatClass {
    Nan,
    Inf,
    Finite,
}

impl MathOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            MathOp::Erf => "erf",
            MathOp::Erfc => "erfc",
            MathOp::GeluErf => "gelu_erf",
            MathOp::Log1p => "log1p",
            MathOp::Expm1 => "expm1",
            MathOp::Sign => "sign",
            MathOp::Floor => "floor",
            MathOp::Ceil => "ceil",
            MathOp::Round => "round",
            MathOp::Softplus => "softplus",
        }
    }

    pub(crate) fn eval(self, x: f64) -> f64 {
        match self {
            MathOp::Erf => erf(x),
            MathOp::Erfc => erfc(x),
            MathOp::GeluErf => 0.5 * x * erfc(-x * FRAC_1_SQRT_2),
            MathOp::Log1p => x.ln_1p(),
            MathOp::Expm1 => x.exp_m1(),
            MathOp::Sign if x > 0.0 => 1.0,
            MathOp::Sign if x < 0.0 => -1.0,
            MathOp::Sign => x,
            MathOp::Floor => x.floor(),
            MathOp::Ceil => x.ceil(),
            MathOp::Round => x.round_ties_even(),
            MathOp::Softplus => x.max(0.0) + (-x.abs()).exp().ln_1p(),
        }
    }
}

impl FloatClass {
    pub(crate) fn name(self) -> &'static str {
        match self {
            FloatClass::Nan => "isnan",
            FloatClass::Inf => "isinf",
            FloatClass::Finite => "isfinite",
        }
    }

    fn test(self, x: f64) -> bool {
        match self {
            FloatClass::Nan => x.is_nan(),
            FloatClass::Inf => x.is_infinite(),
            FloatClass::Finite => x.is_finite(),
        }
    }
}

const SERIES_LIMIT: f64 = 2.5;

fn erf_series(x: f64) -> f64 {
    let x2 = x * x;
    let mut term = x;
    let mut sum = x;
    for n in 1..200 {
        term *= -x2 / n as f64;
        let next = term / (2 * n + 1) as f64;
        sum += next;
        if next.abs() < 1e-17 * sum.abs() {
            break;
        }
    }
    sum * 2.0 / PI.sqrt()
}

fn erfc_tail(x: f64) -> f64 {
    let mut f = x;
    for k in (1..=80).rev() {
        f = x + 0.5 * f64::from(k) / f;
    }
    (-x * x).exp() / (PI.sqrt() * f)
}

fn erf(x: f64) -> f64 {
    if x.abs() < SERIES_LIMIT {
        erf_series(x)
    } else {
        (1.0 - erfc_tail(x.abs())).copysign(x)
    }
}

fn erfc(x: f64) -> f64 {
    if x >= SERIES_LIMIT {
        erfc_tail(x)
    } else if x <= -SERIES_LIMIT {
        2.0 - erfc_tail(-x)
    } else {
        1.0 - erf_series(x)
    }
}

fn host_floats(t: &Tensor) -> TensorResult<Vec<f64>> {
    match t.dtype() {
        DType::F64 => t.to_vec::<f64>(),
        _ => Ok(t.to_vec::<f32>()?.into_iter().map(f64::from).collect()),
    }
}

fn host_values(values: Vec<f64>, dims: &[usize], dtype: DType) -> TensorResult<Tensor> {
    let cpu = Device::cpu();
    match dtype {
        DType::F64 => Tensor::from_vec(values, dims, &cpu),
        _ => Tensor::from_vec(
            values.into_iter().map(|v| v as f32).collect::<Vec<f32>>(),
            dims,
            &cpu,
        ),
    }
}

impl Tensor {
    /// Elementwise `op`; floats only.
    pub fn math(&self, op: MathOp) -> TensorResult<Tensor> {
        record(|| Op::Math(op), &[self], || self.math_run(op))
    }

    fn math_run(&self, op: MathOp) -> TensorResult<Tensor> {
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::math(op, self);
        }
        if let Some(wide) = host_compute(op.name(), self)? {
            return self.to_dtype(wide)?.math(op)?.to_dtype(self.dtype());
        }
        let values = host_floats(self)?.into_iter().map(|x| op.eval(x)).collect();
        host_values(values, self.dims(), self.dtype())
    }

    /// Bool tensor marking elements of `class`; floats only.
    pub fn classify(&self, class: FloatClass) -> TensorResult<Tensor> {
        record(|| Op::Classify(class), &[self], || self.classify_run(class))
    }

    fn classify_run(&self, class: FloatClass) -> TensorResult<Tensor> {
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::classify(class, self);
        }
        if let Some(wide) = host_compute(class.name(), self)? {
            return self.to_dtype(wide)?.classify(class);
        }
        let flags: Vec<bool> = host_floats(self)?
            .into_iter()
            .map(|x| class.test(x))
            .collect();
        Tensor::from_vec(flags, self.dims(), &Device::cpu())
    }

    /// `atan2(self, x)` with broadcasting: the angle of the point `(x, self)`.
    pub fn atan2(&self, x: &Tensor) -> TensorResult<Tensor> {
        record(|| Op::Atan2, &[self, x], || self.atan2_run(x))
    }

    fn atan2_run(&self, x: &Tensor) -> TensorResult<Tensor> {
        self.same_device(x)?;
        self.same_dtype("atan2", x)?;
        #[cfg(feature = "gpu")]
        if self.on_gpu() {
            return super::gpu::atan2(self, x);
        }
        if let Some(wide) = host_compute("atan2", self)? {
            return self
                .to_dtype(wide)?
                .atan2(&x.to_dtype(wide)?)?
                .to_dtype(self.dtype());
        }
        let shape = numina::broadcast_shapes(self.shape(), x.shape())?;
        let (y, x) = (
            host_floats(&self.broadcast_to(shape.dims())?)?,
            host_floats(&x.broadcast_to(shape.dims())?)?,
        );
        let values = y.iter().zip(&x).map(|(y, x)| y.atan2(*x)).collect();
        host_values(values, shape.dims(), self.dtype())
    }

    /// Gauss error function.
    pub fn erf(&self) -> TensorResult<Tensor> {
        self.math(MathOp::Erf)
    }

    /// Complementary error function.
    pub fn erfc(&self) -> TensorResult<Tensor> {
        self.math(MathOp::Erfc)
    }

    /// GELU with the exact normal CDF.
    pub fn gelu_erf(&self) -> TensorResult<Tensor> {
        self.math(MathOp::GeluErf)
    }

    /// `ln(1 + x)`.
    pub fn log1p(&self) -> TensorResult<Tensor> {
        self.math(MathOp::Log1p)
    }

    /// `e^x - 1`.
    pub fn expm1(&self) -> TensorResult<Tensor> {
        self.math(MathOp::Expm1)
    }

    /// `ln(1 + e^x)`.
    pub fn softplus(&self) -> TensorResult<Tensor> {
        self.math(MathOp::Softplus)
    }

    /// Sign of each element; NaN stays NaN.
    pub fn sign(&self) -> TensorResult<Tensor> {
        self.math(MathOp::Sign)
    }

    /// Largest integer not above each element.
    pub fn floor(&self) -> TensorResult<Tensor> {
        self.math(MathOp::Floor)
    }

    /// Smallest integer not below each element.
    pub fn ceil(&self) -> TensorResult<Tensor> {
        self.math(MathOp::Ceil)
    }

    /// Nearest integer, ties to even.
    pub fn round(&self) -> TensorResult<Tensor> {
        self.math(MathOp::Round)
    }

    /// True where the element is NaN.
    pub fn isnan(&self) -> TensorResult<Tensor> {
        self.classify(FloatClass::Nan)
    }

    /// True where the element is infinite.
    pub fn isinf(&self) -> TensorResult<Tensor> {
        self.classify(FloatClass::Inf)
    }

    /// True where the element is neither infinite nor NaN.
    pub fn isfinite(&self) -> TensorResult<Tensor> {
        self.classify(FloatClass::Finite)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::check::{gpu, values};
    use crate::nn::check::{check_device, check_numeric, input};

    #[test]
    fn erf_matches_reference_values() {
        let cases = [
            (0.5, 0.520_499_877_813_046_5),
            (1.0, 0.842_700_792_949_714_9),
            (2.0, 0.995_322_265_018_952_7),
            (-3.0, -0.999_977_909_503_001_4),
        ];
        for (x, want) in cases {
            assert!((erf(x) - want).abs() < 1e-15, "erf({x})");
        }
        assert!((erfc(3.0) / 2.209_049_699_858_544e-5 - 1.0).abs() < 1e-13);
        assert!((erfc(5.0) / 1.537_459_794_428_035e-12 - 1.0).abs() < 1e-13);
        assert!((erfc(-1.0) - 1.842_700_792_949_715).abs() < 1e-15);
        assert_eq!(erf(f64::INFINITY), 1.0);
        assert!(erf(f64::NAN).is_nan());
    }

    const OPS: [MathOp; 10] = [
        MathOp::Erf,
        MathOp::Erfc,
        MathOp::GeluErf,
        MathOp::Log1p,
        MathOp::Expm1,
        MathOp::Sign,
        MathOp::Floor,
        MathOp::Ceil,
        MathOp::Round,
        MathOp::Softplus,
    ];

    fn edge_values() -> Vec<f32> {
        let mut values: Vec<f32> = values(63, 3, -4.0, 4.0)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        values.extend([
            0.0,
            -0.0,
            0.5,
            -0.5,
            1.5,
            2.5,
            -2.5,
            0.49,
            1e-6,
            -1e-7,
            30.0,
            -30.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ]);
        values
    }

    fn close(got: &Tensor, want: &Tensor, tol: f32) {
        assert_eq!(got.dims(), want.dims());
        let host = |t: &Tensor| {
            t.to(&Device::cpu())
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
        };
        let (got, want) = (host(got), host(want));
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            let same = a == b || (a.is_nan() && b.is_nan());
            assert!(
                same || (a - b).abs() <= tol * (1.0 + b.abs()),
                "element {i}: {a} vs {b}"
            );
        }
    }

    #[test]
    fn softplus_gradient_matches_differences_and_device() {
        let x = [input(&[4, 5], 7, -25.0, 25.0)];
        let op = |v: &[Tensor]| Ok(v[0].softplus()?.mul(&v[0])?);
        check_numeric(&op, &x, 1e-6);
        check_device(&op, &x, DType::F32, 1e-4);
        check_device(&op, &x, DType::BF16, 3e-2);
    }

    #[test]
    fn device_matches_host() {
        let Some(dev) = gpu() else {
            return;
        };
        let values = edge_values();
        let n = values.len();
        let cpu = Tensor::from_slice(&values, &[n], &Device::cpu()).unwrap();
        let gpu = cpu.to(&dev).unwrap();
        for op in OPS {
            close(&gpu.math(op).unwrap(), &cpu.math(op).unwrap(), 2e-6);
            let (cb, gb) = (
                cpu.to_dtype(DType::BF16).unwrap(),
                gpu.to_dtype(DType::BF16).unwrap(),
            );
            close(&gb.math(op).unwrap(), &cb.math(op).unwrap(), 1e-2);
        }
        for class in [FloatClass::Nan, FloatClass::Inf, FloatClass::Finite] {
            let want = cpu.classify(class).unwrap().to_vec::<bool>().unwrap();
            let got = gpu.classify(class).unwrap().to_vec::<bool>().unwrap();
            assert_eq!(got, want);
        }
        let y = cpu.reshape(&[n / 3, 3]).unwrap();
        let x = Tensor::from_slice(&[-1.0f32, 0.0, 2.0], &[3], &Device::cpu()).unwrap();
        let want = y.atan2(&x).unwrap();
        close(
            &y.to(&dev).unwrap().atan2(&x.to(&dev).unwrap()).unwrap(),
            &want,
            2e-6,
        );
        let round = cpu.round().unwrap().to_vec::<f32>().unwrap();
        assert_eq!(round[n - 11], 2.0);
        assert_eq!(round[n - 10], 2.0);
        assert_eq!(round[n - 9], -2.0);
        assert!(cpu.sign().unwrap().to_vec::<f32>().unwrap()[n - 1].is_nan());
    }
}
