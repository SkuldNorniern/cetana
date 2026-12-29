use zengpu::shader::{ZslShader, zsl_shader};

/// One value per row, or per `chunk` of a row split over `splits` groups.
pub(super) const ROWS: ZslShader = zsl_shader!(
    // A `ReduceKind`: sum 0, mean 1, max 2, min 3.
    const KIND: u32 = 0
    // 0 where another pass adds the splits up, which then divides for the mean.
    const WHOLE: u32 = 1
    type T = f32
    type OUT = f32
    type ACC = f32
    push P { rows: u32, n: u32, base: u32, splits: u32, chunk: u32, count: u32 }
    @workgroup_size(256)
    kernel reduce_rows(x: device buffer<T>, out: device mut buffer<OUT>, p: P) {
        let g = group_id().x
        let r = g / p.splits
        let s = g - r * p.splits
        let lane = local_id().x
        let start = s * p.chunk
        let stop = min(start + p.chunk, p.n)
        let row = p.base + r * p.n
        let acc: ACC = 0.0
        let nan: ACC = 0.0
        if KIND == 2 { acc = ACC(bitcast_f32(0xff800000)) }
        if KIND == 3 { acc = ACC(bitcast_f32(0x7f800000)) }
        let chunks = (stop - start + 255) / 256
        for c in 0..chunks {
            let j = start + lane + c * 256
            if j < stop {
                let v = x[row + j]
                if KIND < 2 { acc = acc + v }
                if KIND == 2 { acc = select(v > acc, v, acc) }
                if KIND == 3 { acc = select(v < acc, v, acc) }
                if KIND >= 2 { nan = select(isnan(v), 1.0, nan) }
            }
        }
        if KIND < 2 { acc = workgroup_reduce_add(acc) }
        if KIND == 2 { acc = workgroup_reduce_max(acc) }
        if KIND == 3 { acc = workgroup_reduce_min(acc) }
        if KIND >= 2 {
            nan = workgroup_reduce_max(nan)
            acc = select(nan > 0.5, ACC(bitcast_f32(0x7fc00000)), acc)
        }
        if KIND == 1 && WHOLE == 1 { acc = acc / ACC(p.count) }
        if lane == 0 { out[g] = acc }
    }
);

/// One thread per row, for short rows.
pub(super) const SMALL: ZslShader = zsl_shader!(
    const KIND: u32 = 0
    type T = f32
    type ACC = f32
    push P { rows: u32, n: u32, base: u32, splits: u32, chunk: u32, count: u32 }
    @workgroup_size(256)
    kernel reduce_small(x: device buffer<T>, out: device mut buffer<T>, p: P, id: global_id) {
        let r = id.x
        if r < p.rows {
            let acc: ACC = 0.0
            let nan: ACC = 0.0
            if KIND == 2 { acc = ACC(bitcast_f32(0xff800000)) }
            if KIND == 3 { acc = ACC(bitcast_f32(0x7f800000)) }
            let row = p.base + r * p.n
            for j in 0..p.n {
                let v = x[row + j]
                if KIND < 2 { acc = acc + v }
                if KIND == 2 { acc = select(v > acc, v, acc) }
                if KIND == 3 { acc = select(v < acc, v, acc) }
                if KIND >= 2 { nan = select(isnan(v), 1.0, nan) }
            }
            if KIND == 1 { acc = acc / ACC(p.count) }
            if KIND >= 2 { acc = select(nan > 0.5, ACC(bitcast_f32(0x7fc00000)), acc) }
            out[r] = acc
        }
    }
);

/// One value per column. A group covers 32 of them, each with [`LANES`](super::OUTER_LANES)
/// threads taking turns at the rows.
pub(super) const OUTER: ZslShader = zsl_shader!(
    const KIND: u32 = 0
    const LANES: u32 = 16
    const THREADS: u32 = LANES * 32
    type T = f32
    type ACC = f32
    push P { rows: u32, n: u32, base: u32, count: u32 }
    @workgroup_size(THREADS)
    kernel reduce_outer(x: device buffer<T>, out: device mut buffer<T>, p: P) {
        shared sa: array<ACC, THREADS>
        shared sn: array<ACC, THREADS>
        let lane = local_id().x
        let tx = lane % 32
        let ty = lane / 32
        let col = group_id().x * 32 + tx
        let acc: ACC = 0.0
        let nan: ACC = 0.0
        if KIND == 2 { acc = ACC(bitcast_f32(0xff800000)) }
        if KIND == 3 { acc = ACC(bitcast_f32(0x7f800000)) }
        let steps = (p.rows + LANES - 1 - ty) / LANES
        if col < p.n {
            for k in 0..steps {
                let v = x[p.base + (ty + k * LANES) * p.n + col]
                if KIND < 2 { acc = acc + v }
                if KIND == 2 { acc = select(v > acc, v, acc) }
                if KIND == 3 { acc = select(v < acc, v, acc) }
                if KIND >= 2 { nan = select(isnan(v), 1.0, nan) }
            }
        }
        sa[lane] = acc
        sn[lane] = nan
        barrier()
        if ty == 0 && col < p.n {
            for k in 1..LANES {
                let v = sa[tx + 32 * k]
                if KIND < 2 { acc = acc + v }
                if KIND == 2 { acc = select(v > acc, v, acc) }
                if KIND == 3 { acc = select(v < acc, v, acc) }
                if KIND >= 2 { nan = select(sn[tx + 32 * k] > 0.5, 1.0, nan) }
            }
            if KIND == 1 { acc = acc / ACC(p.count) }
            if KIND >= 2 { acc = select(nan > 0.5, ACC(bitcast_f32(0x7fc00000)), acc) }
            out[col] = acc
        }
    }
);

/// Index of the first extreme of each row, or of its first NaN, as the low word of an `i64`.
pub(super) const ARG_ROWS: ZslShader = zsl_shader!(
    const LARGEST: u32 = 1
    type T = f32
    push P { rows: u32, n: u32, base: u32, splits: u32, chunk: u32, count: u32 }
    @workgroup_size(256)
    kernel arg_rows(x: device buffer<T>, out: device mut buffer<u32>, p: P) {
        let r = group_id().x
        let lane = local_id().x
        let row = p.base + r * p.n
        let chunks = (p.n + 255) / 256
        let bv = bitcast_f32(0x7f800000)
        if LARGEST == 1 { bv = bitcast_f32(0xff800000) }
        let bi = 0xffffffff
        for c in 0..chunks {
            let j = lane + c * 256
            if j < p.n {
                let v = x[row + j]
                let better = v < bv
                if LARGEST == 1 { better = v > bv }
                if bi == 0xffffffff || (isnan(v) && bv == bv) || better {
                    bv = v
                    bi = j
                }
            }
        }
        let first_nan = workgroup_reduce_min(select(isnan(bv), bi, 0xffffffff))
        let best = bv
        if LARGEST == 1 { best = workgroup_reduce_max(bv) } else { best = workgroup_reduce_min(bv) }
        let first_best = workgroup_reduce_min(select(bv == best, bi, 0xffffffff))
        if lane == 0 {
            out[2 * r] = select(first_nan != 0xffffffff, first_nan, first_best)
            out[2 * r + 1] = 0
        }
    }
);
