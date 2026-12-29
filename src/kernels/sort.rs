use numina::DType;
use zengpu::hal::Scalar;

use super::launch::groups_for;
use super::walk::float_buffer;
use crate::device::{DeviceBuffer, DeviceError, DeviceResult, Gpu, Kernel};

const PUSH: &str = "push P { total: u32, n: u32, padded: u32, base: u32, k: u32, j: u32 }\n";

fn load_source(ty: &str, key: &str) -> String {
    let fill = if key == "f32" {
        "select(inside, v, 0.0)"
    } else {
        "v"
    };
    format!(
        "{PUSH}@workgroup_size(256)\nkernel sort_load(x: device buffer<{ty}>, keys: device mut buffer<{key}>, ids: device mut buffer<u32>, p: P, id: global_id) {{\nlet t = id.x\nif t < p.total {{\nlet row = t / p.padded\nlet i = t - row * p.padded\nlet inside = i < p.n\nlet at = select(inside, p.base + row * p.n + i, 0u32)\nlet v = x[at]\nkeys[t] = {fill}\nids[t] = i\n}}\n}}\n"
    )
}

/// Rank of an element before its value: padding after everything, NaN on the large end.
fn class(descending: bool, key: &str, v: &str, i: &str) -> String {
    if key != "f32" {
        return format!("select({i} >= p.n, 3u32, 1u32)");
    }
    let nan = if descending { "0u32" } else { "2u32" };
    format!("select({i} >= p.n, 3u32, select(isnan({v}), {nan}, 1u32))")
}

fn step_source(descending: bool, key: &str) -> String {
    let (ca, cb) = (
        class(descending, key, "va", "ia"),
        class(descending, key, "vb", "ib"),
    );
    let order = if descending { "vb < va" } else { "va < vb" };
    format!(
        "{PUSH}@workgroup_size(256)\nkernel sort_step(keys: device mut buffer<{key}>, ids: device mut buffer<u32>, p: P, id: global_id) {{\nlet t = id.x\nif t < p.total {{\nlet row = t / p.padded\nlet i = t - row * p.padded\nlet q = i ^ p.j\nif q > i {{\nlet a = row * p.padded + i\nlet b = row * p.padded + q\nlet va = keys[a]\nlet vb = keys[b]\nlet ia = ids[a]\nlet ib = ids[b]\nlet ka = {ca}\nlet kb = {cb}\nlet same = ka == kb\nlet before = select(same, select(ka == 1u32 && va != vb, {order}, ia < ib), ka < kb)\nlet up = select((i & p.k) == 0u32, 1u32, 0u32)\nif select(before, 1u32, 0u32) != up {{\nkeys[a] = vb\nkeys[b] = va\nids[a] = ib\nids[b] = ia\n}}\n}}\n}}\n}}\n"
    )
}

fn store_source(ty: &str, key: &str) -> String {
    format!(
        "{PUSH}@workgroup_size(256)\nkernel sort_store(keys: device buffer<{key}>, ids: device buffer<u32>, values: device mut buffer<{ty}>, index: device mut buffer<i32>, p: P, id: global_id) {{\nlet t = id.x\nif t < p.total {{\nlet row = t / p.n\nlet i = t - row * p.n\nlet from = row * p.padded + i\nvalues[t] = keys[from]\nindex[t] = i32(ids[from])\n}}\n}}\n"
    )
}

impl Gpu {
    /// Stable sort of each of `rows` rows of `n` elements from element `base` of `x`, a
    /// float or `I32` buffer, NaN as the largest value, by a bitonic network; gives the
    /// values and the `I32` position each came from.
    pub(crate) fn sort_rows_dev(
        &self,
        x: &DeviceBuffer,
        base: usize,
        rows: usize,
        n: usize,
        descending: bool,
    ) -> DeviceResult<(DeviceBuffer, DeviceBuffer)> {
        let op = "sort";
        let dtype = x.dtype();
        let (ty, key) = match dtype {
            DType::I32 => ("i32", "i32"),
            _ => (
                float_buffer(dtype).ok_or(DeviceError::UnsupportedDType { dtype })?,
                "f32",
            ),
        };
        let total = rows
            .checked_mul(n)
            .ok_or(DeviceError::SizeOverflow { op })?;
        if total
            .checked_add(base)
            .is_none_or(|end| end > x.len() || end > i32::MAX as usize)
        {
            return Err(DeviceError::InvalidShape { op });
        }
        let values = self.alloc_dev_dtype(total, dtype)?;
        let index = self.alloc_dev_dtype(total, DType::I32)?;
        if total == 0 {
            return Ok((values, index));
        }
        let padded = n.next_power_of_two();
        let wide = rows
            .checked_mul(padded)
            .filter(|&w| w <= i32::MAX as usize)
            .ok_or(DeviceError::SizeOverflow { op })?;
        let keys =
            self.alloc_dev_dtype(wide, if key == "f32" { DType::F32 } else { DType::I32 })?;
        let ids = self.alloc_dev_dtype(wide, DType::I32)?;
        let u = |v: usize| Scalar::U32(v as u32);
        let args =
            |count: usize, k: usize, j: usize| [u(count), u(n), u(padded), u(base), u(k), u(j)];
        self.launch_groups(
            Kernel::new("sort_load", ty),
            || Ok(load_source(ty, key)),
            &[x, &keys, &ids],
            &args(wide, 0, 0),
            groups_for(op, wide)?,
        )?;
        let mut k = 2;
        while k <= padded {
            let mut j = k / 2;
            while j > 0 {
                self.launch_groups(
                    Kernel::new("sort_step", key).with(u64::from(descending)),
                    || Ok(step_source(descending, key)),
                    &[&keys, &ids],
                    &args(wide, k, j),
                    groups_for(op, wide)?,
                )?;
                j /= 2;
            }
            k *= 2;
        }
        self.launch_groups(
            Kernel::new("sort_store", ty),
            || Ok(store_source(ty, key)),
            &[&keys, &ids, &values, &index],
            &args(total, 0, 0),
            groups_for(op, total)?,
        )?;
        Ok((values, index))
    }
}
