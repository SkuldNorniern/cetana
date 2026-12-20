use zengpu::Scalar;

use super::launch::groups_for;
use super::walk::float_buffer;
use crate::device::{DeviceBuffer, DeviceError, Gpu, Kernel, Result, expect_len};

/// Sliding-window geometry over `planes` images of `h * w` pixels producing `oh * ow`
/// outputs per plane with a `kh * kw` window.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Window {
    pub planes: usize,
    pub size: [usize; 2],
    pub out: [usize; 2],
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    pub pad: [usize; 2],
    pub dilation: [usize; 2],
    pub count_pad: bool,
}

impl Window {
    fn taps(&self) -> usize {
        self.kernel[0] * self.kernel[1]
    }

    pub(super) fn pixels(&self) -> usize {
        self.planes * self.size[0] * self.size[1]
    }

    fn columns(&self) -> usize {
        self.planes * self.taps() * self.out[0] * self.out[1]
    }

    fn scalars(&self, op: &'static str, total: usize) -> Result<Vec<Scalar>> {
        [
            total,
            self.size[0],
            self.size[1],
            self.out[0],
            self.out[1],
            self.kernel[0],
            self.kernel[1],
            self.stride[0],
            self.stride[1],
            self.pad[0],
            self.pad[1],
            self.dilation[0],
            self.dilation[1],
            usize::from(self.count_pad),
        ]
        .into_iter()
        .map(|v| {
            u32::try_from(v)
                .map(Scalar::U32)
                .map_err(|_| DeviceError::SizeOverflow { op })
        })
        .collect()
    }
}

const PUSH: &str = "push P { total: u32, h: u32, w: u32, oh: u32, ow: u32, kh: u32, kw: u32, sh: u32, sw: u32, ph: u32, pw: u32, dh: u32, dw: u32, ci: u32 }\n@workgroup_size(256)\n";

const IM2COL: &str =
    "kernel im2col(x: device buffer<$T>, out: device mut buffer<$T>, p: P, id: global_id) {
let i = id.x
if i < p.total {
let l = p.oh * p.ow
let pos = i % l
let row = i / l
let taps = p.kh * p.kw
let k = row % taps
let plane = row / taps
let oy = pos / p.ow
let ox = pos % p.ow
let iy = i32(oy * p.sh + (k / p.kw) * p.dh) - i32(p.ph)
let ix = i32(ox * p.sw + (k % p.kw) * p.dw) - i32(p.pw)
let v: f32 = 0.0
if iy >= 0 && iy < i32(p.h) && ix >= 0 && ix < i32(p.w) {
v = x[(plane * p.h + u32(iy)) * p.w + u32(ix)]
}
out[i] = v
}
}
";

const COL2IM: &str =
    "kernel col2im(cols: device buffer<$T>, out: device mut buffer<$T>, p: P, id: global_id) {
let i = id.x
if i < p.total {
let px = i % p.w
let py = (i / p.w) % p.h
let plane = i / (p.w * p.h)
let l = p.oh * p.ow
let taps = p.kh * p.kw
let acc: f32 = 0.0
for ky in 0..p.kh {
let ty = i32(py + p.ph) - i32(ky * p.dh)
for kx in 0..p.kw {
let tx = i32(px + p.pw) - i32(kx * p.dw)
if ty >= 0 && tx >= 0 {
let oy = u32(ty) / p.sh
let ox = u32(tx) / p.sw
if u32(ty) % p.sh == 0u32 && u32(tx) % p.sw == 0u32 && oy < p.oh && ox < p.ow {
acc = acc + cols[(plane * taps + ky * p.kw + kx) * l + oy * p.ow + ox]
}
}
}
}
out[i] = acc
}
}
";

impl Gpu {
    pub(super) fn run_window(
        &self,
        op: &'static str,
        body: &str,
        buffers: &[&DeviceBuffer],
        win: &Window,
        total: usize,
        ty: &'static str,
    ) -> Result<()> {
        let scalars = win.scalars(op, total)?;
        let groups = groups_for(op, total)?;
        self.launch_groups(
            Kernel::new(op, ty),
            || Ok(format!("{PUSH}{}", body.replace("$T", ty))),
            buffers,
            &scalars,
            groups,
        )
    }

    pub(super) fn window_type(buf: &DeviceBuffer) -> Result<&'static str> {
        let dtype = buf.dtype();
        float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })
    }

    /// Unfold `x`, shaped `[planes, h, w]`, into `[planes * kh * kw, oh * ow]` columns.
    pub(crate) fn im2col_dev(&self, x: &DeviceBuffer, win: &Window) -> Result<DeviceBuffer> {
        let op = "im2col";
        let ty = Self::window_type(x)?;
        expect_len(op, x.len(), win.pixels())?;
        let out = self.alloc_dev_dtype(win.columns(), x.dtype())?;
        if win.columns() != 0 {
            self.run_window(op, IM2COL, &[x, &out], win, win.columns(), ty)?;
        }
        Ok(out)
    }

    /// Fold columns back into `[planes, h, w]`, summing overlapping taps: the adjoint of
    /// [`Gpu::im2col_dev`].
    pub(crate) fn col2im_dev(&self, cols: &DeviceBuffer, win: &Window) -> Result<DeviceBuffer> {
        let op = "col2im";
        let ty = Self::window_type(cols)?;
        expect_len(op, cols.len(), win.columns())?;
        let out = self.alloc_dev_dtype(win.pixels(), cols.dtype())?;
        if win.pixels() != 0 {
            self.run_window(op, COL2IM, &[cols, &out], win, win.pixels(), ty)?;
        }
        Ok(out)
    }
}
