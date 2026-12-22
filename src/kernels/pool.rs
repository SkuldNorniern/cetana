use numina::DType;

use crate::device::{DeviceBuffer, DeviceResult, Gpu, expect_dtype, expect_len};
use crate::tensor::Geom;

impl Geom {
    fn outputs(&self) -> usize {
        self.planes() * self.out[0] * self.out[1]
    }
}

const MAX_POOL: &str = "kernel max_pool(x: device buffer<$T>, out: device mut buffer<$T>, arg: device mut buffer<i32>, p: P, id: global_id) {
let i = id.x
if i < p.total {
let ox = i % p.ow
let oy = (i / p.ow) % p.oh
let plane = i / (p.ow * p.oh)
let best: f32 = bitcast_f32(4286578688u32)
let at: u32 = 0u32
for ky in 0..p.kh {
let iy = i32(oy * p.sh + ky * p.dh) - i32(p.ph)
for kx in 0..p.kw {
let ix = i32(ox * p.sw + kx * p.dw) - i32(p.pw)
if iy >= 0 && iy < i32(p.h) && ix >= 0 && ix < i32(p.w) {
let at_in = u32(iy) * p.w + u32(ix)
let v = x[plane * p.h * p.w + at_in]
if v > best {
best = v
at = at_in
}
}
}
}
out[i] = best
arg[i] = i32(at)
}
}
";

const MAX_POOL_BACKWARD: &str = "kernel max_pool_backward(g: device buffer<$T>, arg: device buffer<i32>, out: device mut buffer<$T>, p: P, id: global_id) {
let i = id.x
if i < p.total {
let px = i % p.w
let py = (i / p.w) % p.h
let plane = i / (p.w * p.h)
let here = i32(py * p.w + px)
let acc: f32 = 0.0
for ky in 0..p.kh {
let ty = i32(py + p.ph) - i32(ky * p.dh)
for kx in 0..p.kw {
let tx = i32(px + p.pw) - i32(kx * p.dw)
if ty >= 0 && tx >= 0 {
let oy = u32(ty) / p.sh
let ox = u32(tx) / p.sw
if u32(ty) % p.sh == 0u32 && u32(tx) % p.sw == 0u32 && oy < p.oh && ox < p.ow {
let o = (plane * p.oh + oy) * p.ow + ox
if arg[o] == here {
acc = acc + g[o]
}
}
}
}
}
out[i] = acc
}
}
";

const AVG_POOL: &str =
    "kernel avg_pool(x: device buffer<$T>, out: device mut buffer<$T>, p: P, id: global_id) {
let i = id.x
if i < p.total {
let ox = i % p.ow
let oy = (i / p.ow) % p.oh
let plane = i / (p.ow * p.oh)
let acc: f32 = 0.0
for ky in 0..p.kh {
let iy = i32(oy * p.sh + ky * p.dh) - i32(p.ph)
for kx in 0..p.kw {
let ix = i32(ox * p.sw + kx * p.dw) - i32(p.pw)
if iy >= 0 && iy < i32(p.h) && ix >= 0 && ix < i32(p.w) {
acc = acc + x[(plane * p.h + u32(iy)) * p.w + u32(ix)]
}
}
}
let hs = i32(oy * p.sh) - i32(p.ph)
let he = hs + i32(p.kh)
if he > i32(p.h + p.ph) {
he = i32(p.h + p.ph)
}
let ws = i32(ox * p.sw) - i32(p.pw)
let we = ws + i32(p.kw)
if we > i32(p.w + p.pw) {
we = i32(p.w + p.pw)
}
let div: f32 = f32((he - hs) * (we - ws))
if p.ci == 0u32 {
if hs < 0 {
hs = 0
}
if ws < 0 {
ws = 0
}
if he > i32(p.h) {
he = i32(p.h)
}
if we > i32(p.w) {
we = i32(p.w)
}
div = f32((he - hs) * (we - ws))
}
out[i] = acc / div
}
}
";

const AVG_POOL_BACKWARD: &str = "kernel avg_pool_backward(g: device buffer<$T>, out: device mut buffer<$T>, p: P, id: global_id) {
let i = id.x
if i < p.total {
let px = i % p.w
let py = (i / p.w) % p.h
let plane = i / (p.w * p.h)
let acc: f32 = 0.0
for ky in 0..p.kh {
let ty = i32(py + p.ph) - i32(ky * p.dh)
for kx in 0..p.kw {
let tx = i32(px + p.pw) - i32(kx * p.dw)
if ty >= 0 && tx >= 0 {
let oy = u32(ty) / p.sh
let ox = u32(tx) / p.sw
if u32(ty) % p.sh == 0u32 && u32(tx) % p.sw == 0u32 && oy < p.oh && ox < p.ow {
let hs = i32(oy * p.sh) - i32(p.ph)
let he = hs + i32(p.kh)
if he > i32(p.h + p.ph) {
he = i32(p.h + p.ph)
}
let ws = i32(ox * p.sw) - i32(p.pw)
let we = ws + i32(p.kw)
if we > i32(p.w + p.pw) {
we = i32(p.w + p.pw)
}
let div: f32 = f32((he - hs) * (we - ws))
if p.ci == 0u32 {
if hs < 0 {
hs = 0
}
if ws < 0 {
ws = 0
}
if he > i32(p.h) {
he = i32(p.h)
}
if we > i32(p.w) {
we = i32(p.w)
}
div = f32((he - hs) * (we - ws))
}
acc = acc + g[(plane * p.oh + oy) * p.ow + ox] / div
}
}
}
}
out[i] = acc
}
}
";

const ADAPTIVE_POOL: &str =
    "kernel adaptive_pool(x: device buffer<$T>, out: device mut buffer<$T>, p: P, id: global_id) {
let i = id.x
if i < p.total {
let ox = i % p.ow
let oy = (i / p.ow) % p.oh
let plane = i / (p.ow * p.oh)
let y0 = (oy * p.h) / p.oh
let y1 = ((oy + 1u32) * p.h + p.oh - 1u32) / p.oh
let x0 = (ox * p.w) / p.ow
let x1 = ((ox + 1u32) * p.w + p.ow - 1u32) / p.ow
let acc: f32 = 0.0
for iy in y0..y1 {
for ix in x0..x1 {
acc = acc + x[(plane * p.h + iy) * p.w + ix]
}
}
out[i] = acc / f32((y1 - y0) * (x1 - x0))
}
}
";

const ADAPTIVE_POOL_BACKWARD: &str = "kernel adaptive_pool_backward(g: device buffer<$T>, out: device mut buffer<$T>, p: P, id: global_id) {
let i = id.x
if i < p.total {
let px = i % p.w
let py = (i / p.w) % p.h
let plane = i / (p.w * p.h)
let acc: f32 = 0.0
for oy in 0..p.oh {
let y0 = (oy * p.h) / p.oh
let y1 = ((oy + 1u32) * p.h + p.oh - 1u32) / p.oh
for ox in 0..p.ow {
let x0 = (ox * p.w) / p.ow
let x1 = ((ox + 1u32) * p.w + p.ow - 1u32) / p.ow
if py >= y0 && py < y1 && px >= x0 && px < x1 {
acc = acc + g[(plane * p.oh + oy) * p.ow + ox] / f32((y1 - y0) * (x1 - x0))
}
}
}
out[i] = acc
}
}
";

impl Gpu {
    /// Window maxima and the flat in-plane index of each maximum.
    pub(crate) fn max_pool_dev(
        &self,
        x: &DeviceBuffer,
        win: &Geom,
    ) -> DeviceResult<(DeviceBuffer, DeviceBuffer)> {
        let op = "max_pool";
        let ty = Self::window_type(x)?;
        expect_len(op, x.len(), win.pixels())?;
        let out = self.alloc_dev_dtype(win.outputs(), x.dtype())?;
        let arg = self.alloc_dev_dtype(win.outputs(), DType::I32)?;
        if win.outputs() != 0 {
            self.run_window(op, MAX_POOL, &[x, &out, &arg], win, win.outputs(), ty)?;
        }
        Ok((out, arg))
    }

    /// Route `g` to the input positions recorded by [`Gpu::max_pool_dev`].
    pub(crate) fn max_pool_backward_dev(
        &self,
        g: &DeviceBuffer,
        arg: &DeviceBuffer,
        win: &Geom,
    ) -> DeviceResult<DeviceBuffer> {
        let op = "max_pool_backward";
        let ty = Self::window_type(g)?;
        expect_dtype(op, arg.dtype(), DType::I32)?;
        expect_len(op, g.len(), win.outputs())?;
        expect_len(op, arg.len(), win.outputs())?;
        let out = self.alloc_dev_dtype(win.pixels(), g.dtype())?;
        if win.pixels() != 0 {
            self.run_window(
                op,
                MAX_POOL_BACKWARD,
                &[g, arg, &out],
                win,
                win.pixels(),
                ty,
            )?;
        }
        Ok(out)
    }

    /// Window means with zero padding counted in the divisor.
    pub(crate) fn avg_pool_dev(&self, x: &DeviceBuffer, win: &Geom) -> DeviceResult<DeviceBuffer> {
        let op = "avg_pool";
        let ty = Self::window_type(x)?;
        expect_len(op, x.len(), win.pixels())?;
        let out = self.alloc_dev_dtype(win.outputs(), x.dtype())?;
        if win.outputs() != 0 {
            self.run_window(op, AVG_POOL, &[x, &out], win, win.outputs(), ty)?;
        }
        Ok(out)
    }

    /// Gradient of [`Gpu::avg_pool_dev`].
    pub(crate) fn avg_pool_backward_dev(
        &self,
        g: &DeviceBuffer,
        win: &Geom,
    ) -> DeviceResult<DeviceBuffer> {
        let op = "avg_pool_backward";
        let ty = Self::window_type(g)?;
        expect_len(op, g.len(), win.outputs())?;
        let out = self.alloc_dev_dtype(win.pixels(), g.dtype())?;
        if win.pixels() != 0 {
            self.run_window(op, AVG_POOL_BACKWARD, &[g, &out], win, win.pixels(), ty)?;
        }
        Ok(out)
    }

    /// Mean over the `ceil`/`floor` partition of each plane into `oh * ow` regions.
    pub(crate) fn adaptive_pool_dev(
        &self,
        x: &DeviceBuffer,
        win: &Geom,
    ) -> DeviceResult<DeviceBuffer> {
        let op = "adaptive_pool";
        let ty = Self::window_type(x)?;
        expect_len(op, x.len(), win.pixels())?;
        let out = self.alloc_dev_dtype(win.outputs(), x.dtype())?;
        if win.outputs() != 0 {
            self.run_window(op, ADAPTIVE_POOL, &[x, &out], win, win.outputs(), ty)?;
        }
        Ok(out)
    }

    /// Gradient of [`Gpu::adaptive_pool_dev`].
    pub(crate) fn adaptive_pool_backward_dev(
        &self,
        g: &DeviceBuffer,
        win: &Geom,
    ) -> DeviceResult<DeviceBuffer> {
        let op = "adaptive_pool_backward";
        let ty = Self::window_type(g)?;
        expect_len(op, g.len(), win.outputs())?;
        let out = self.alloc_dev_dtype(win.pixels(), g.dtype())?;
        if win.pixels() != 0 {
            self.run_window(
                op,
                ADAPTIVE_POOL_BACKWARD,
                &[g, &out],
                win,
                win.pixels(),
                ty,
            )?;
        }
        Ok(out)
    }
}
