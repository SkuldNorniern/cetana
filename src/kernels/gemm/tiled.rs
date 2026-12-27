use numina::DType;
use zengpu::shader::{ZslShader, ZslVariant, zsl};

use super::Gemm;

const KERNEL: ZslShader = zsl!(
    // Square tile one workgroup covers.
    const TILE: u32 = 64
    // 1 where the operand is stored transposed.
    const TA: u32 = 0
    const TB: u32 = 0
    // 1 to add `bias`, which is read only then.
    const BIAS: u32 = 0
    const THREADS: u32 = 256
    const BK: u32 = 16
    const PITCH: u32 = TILE + 1
    const STAGE: u32 = BK * PITCH
    const LOADS: u32 = TILE * BK / THREADS
    const REG: u32 = TILE / 16
    const REGS: u32 = REG * REG
    type T = f32
    // What products add up in.
    type ACC = f32
    push P { m: u32, n: u32, k: u32, n1: u32, a_off: u32, a_s0: u32, a_s1: u32, a_ld: u32, b_off: u32, b_s0: u32, b_s1: u32, b_ld: u32, bias_off: u32, bias_st: u32 }
    @workgroup_size(THREADS)
    kernel gemm(a: device buffer<T>, b: device buffer<T>, c: device mut buffer<T>, bias: device buffer<T>, p: P) {
        shared a_tile: array<ACC, STAGE>
        shared b_tile: array<ACC, STAGE>
        let tid = local_id().x
        let tx = tid % 16
        let ty = tid / 16
        let row0 = group_id().y * TILE
        let col0 = group_id().x * TILE
        let batch = group_id().z
        let z0 = batch / p.n1
        let z1 = batch - z0 * p.n1
        let a_base = p.a_off + z0 * p.a_s0 + z1 * p.a_s1
        let b_base = p.b_off + z0 * p.b_s0 + z1 * p.b_s1
        let acc: array<ACC, REGS>
        let tiles = (p.k + BK - 1) / BK
        for t in 0..tiles {
            let k0 = t * BK
            for l in 0..LOADS {
                let v = tid + l * THREADS
                let kk = v % BK
                let mm = v / BK
                if TA == 1 {
                    kk = v / TILE
                    mm = v % TILE
                }
                let gr = row0 + mm
                let gk = k0 + kk
                let x: ACC = ACC(0.0)
                if gr < p.m && gk < p.k {
                    if TA == 1 {
                        x = a[a_base + gk * p.a_ld + gr]
                    } else {
                        x = a[a_base + gr * p.a_ld + gk]
                    }
                }
                a_tile[kk * PITCH + mm] = x
                let kb = v % BK
                let nn = v / BK
                if TB == 0 {
                    kb = v / TILE
                    nn = v % TILE
                }
                let gc = col0 + nn
                let gkb = k0 + kb
                let y: ACC = ACC(0.0)
                if gc < p.n && gkb < p.k {
                    if TB == 1 {
                        y = b[b_base + gc * p.b_ld + gkb]
                    } else {
                        y = b[b_base + gkb * p.b_ld + gc]
                    }
                }
                b_tile[kb * PITCH + nn] = y
            }
            barrier()
            for q in 0..BK {
                let ar: array<ACC, REG>
                let br: array<ACC, REG>
                for i in 0..REG {
                    ar[i] = a_tile[q * PITCH + ty + 16 * i]
                    br[i] = b_tile[q * PITCH + tx + 16 * i]
                }
                for i in 0..REG {
                    for j in 0..REG {
                        acc[i * REG + j] = acc[i * REG + j] + ar[i] * br[j]
                    }
                }
            }
            barrier()
        }
        for i in 0..REG {
            let row = row0 + ty + 16 * i
            for j in 0..REG {
                let col = col0 + tx + 16 * j
                if row < p.m && col < p.n {
                    let v = acc[i * REG + j]
                    if BIAS == 1 { v = v + bias[p.bias_off + col * p.bias_st] }
                    c[batch * p.m * p.n + row * p.n + col] = v
                }
            }
        }
    }
);

/// The tiled product of `dtype` operands stored as `shape` says, adding up in `f64` for `f64` and
/// in `f32` otherwise.
pub(super) fn kernel(dtype: DType, shape: &Gemm, tile: u32, bias: bool) -> ZslVariant<'static> {
    use zengpu::DType::{Bf16, F16, F32, F64};
    let (stored, acc) = match dtype {
        DType::F64 => (F64, F64),
        DType::F16 => (F16, F32),
        DType::BF16 => (Bf16, F32),
        _ => (F32, F32),
    };
    KERNEL
        .with("TILE", tile)
        .with("TA", u32::from(shape.a.transposed))
        .with("TB", u32::from(shape.b.transposed))
        .with("BIAS", u32::from(bias))
        .with("T", stored)
        .with("ACC", acc)
}
