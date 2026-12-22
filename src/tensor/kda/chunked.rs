use super::{CHUNK, Extent, Host, HostGrads};

/// `op(a) op(b)`, an `[m, n]` result over an inner extent `inner`; a transposed operand is
/// stored the other way round.
fn product(a: &[f64], ta: bool, b: &[f64], tb: bool, [m, inner, n]: [usize; 3]) -> Vec<f64> {
    let mut c = vec![0.0; m * n];
    for i in 0..m {
        for x in 0..inner {
            let av = if ta { a[x * m + i] } else { a[i * inner + x] };
            let row = &mut c[i * n..][..n];
            for (j, out) in row.iter_mut().enumerate() {
                *out += av * if tb { b[j * inner + x] } else { b[x * n + j] };
            }
        }
    }
    c
}

/// One chunk of one head and what the chunked form derives from it before the state
/// enters. `gc` is the decay summed in log space from the chunk's start, `e^gc` the decay
/// from there; with `E(t, i) = e^(gc_t - gc_i)`,
/// `a[t, i] = sum k_t k_i E(t, i)` for `i < t` and `p[t, i] = sum q_t k_i E(t, i)` for
/// `i <= t`. `tri = (I + diag(beta) a)^-1`, `w = tri diag(beta) kg` and
/// `u0 = tri diag(beta) v`, so the chunk's residuals times beta are `u0 - w S`.
struct Chunk {
    len: usize,
    q: Vec<f64>,
    k: Vec<f64>,
    v: Vec<f64>,
    beta: Vec<f64>,
    gc: Vec<f64>,
    a: Vec<f64>,
    p: Vec<f64>,
    tri: Vec<f64>,
    qg: Vec<f64>,
    kg: Vec<f64>,
    kd: Vec<f64>,
    gl: Vec<f64>,
    w: Vec<f64>,
    u0: Vec<f64>,
}

impl Chunk {
    fn new(x: &Host, e: &Extent, (first, len): (usize, usize), h: usize) -> Chunk {
        let (kd, vd) = (e.k, e.v);
        let rows = |src: &[f64], d: usize| -> Vec<f64> {
            (first..first + len)
                .flat_map(|t| src[(t * e.heads + h) * d..][..d].iter().copied())
                .collect()
        };
        let (q, k, v, g) = (
            rows(&x.q, kd),
            rows(&x.k, kd),
            rows(&x.v, vd),
            rows(&x.g, kd),
        );
        let beta: Vec<f64> = (first..first + len)
            .map(|t| x.beta[t * e.heads + h])
            .collect();
        let mut gc = g;
        for i in kd..len * kd {
            gc[i] += gc[i - kd];
        }
        let last = &gc[(len - 1) * kd..][..kd];
        let gl: Vec<f64> = last.iter().map(|x| x.exp()).collect();
        let scaled = |m: &[f64], f: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
            (0..len * kd).map(|i| m[i] * f(i / kd, i % kd)).collect()
        };
        let qg = scaled(&q, &|t, r| gc[t * kd + r].exp());
        let kg = scaled(&k, &|t, r| gc[t * kd + r].exp());
        let kdec = scaled(&k, &|t, r| (last[r] - gc[t * kd + r]).exp());
        let (mut a, mut p) = (vec![0.0; len * len], vec![0.0; len * len]);
        for t in 0..len {
            for i in 0..=t {
                for r in 0..kd {
                    let decay = (gc[t * kd + r] - gc[i * kd + r]).exp() * k[i * kd + r];
                    p[t * len + i] += q[t * kd + r] * decay;
                    if i < t {
                        a[t * len + i] += k[t * kd + r] * decay;
                    }
                }
            }
        }
        let mut tri = vec![0.0; len * len];
        for i in 0..len {
            tri[i * len + i] = 1.0;
            for j in 0..i {
                let s: f64 = (j..i).map(|m| a[i * len + m] * tri[m * len + j]).sum();
                tri[i * len + j] = -beta[i] * s;
            }
        }
        let xk = scaled(&kg, &|t, _| beta[t]);
        let yv: Vec<f64> = (0..len * vd).map(|i| beta[i / vd] * v[i]).collect();
        let w = product(&tri, false, &xk, false, [len, len, kd]);
        let u0 = product(&tri, false, &yv, false, [len, len, vd]);
        Chunk {
            len,
            q,
            k,
            v,
            beta,
            gc,
            a,
            p,
            tri,
            qg,
            kg,
            kd: kdec,
            gl,
            w,
            u0,
        }
    }

    /// The residuals times beta, `u0 - w S`, for the state `s` the chunk starts from.
    fn residual(&self, s: &[f64], [kd, vd]: [usize; 2]) -> Vec<f64> {
        let ws = product(&self.w, false, s, false, [self.len, kd, vd]);
        self.u0.iter().zip(&ws).map(|(u, x)| u - x).collect()
    }

    /// Takes `s` past the chunk given its residuals `u`.
    fn advance(&self, s: &mut [f64], u: &[f64], [kd, vd]: [usize; 2]) {
        let add = product(&self.kd, true, u, false, [kd, self.len, vd]);
        for (i, (x, a)) in s.iter_mut().zip(&add).enumerate() {
            *x = self.gl[i / vd] * *x + a;
        }
    }

    fn output(&self, s: &[f64], u: &[f64], scale: f64, [kd, vd]: [usize; 2]) -> Vec<f64> {
        let inter = product(&self.qg, false, s, false, [self.len, kd, vd]);
        let intra = product(&self.p, false, u, false, [self.len, self.len, vd]);
        inter
            .iter()
            .zip(&intra)
            .map(|(a, b)| scale * (a + b))
            .collect()
    }
}

fn chunks(e: &Extent, n: usize) -> impl DoubleEndedIterator<Item = (usize, usize)> {
    let (start, end) = (e.spans[n], e.spans[n + 1]);
    (start..end)
        .step_by(CHUNK)
        .map(move |first| (first, CHUNK.min(end - first)))
}

impl Host {
    /// The forward of [`Host::forward`] in chunks of [`CHUNK`] tokens.
    pub(super) fn forward_chunked(
        &self,
        e: &Extent,
        h0: Option<&[f64]>,
        scale: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let dims = [e.k, e.v];
        let mut o = vec![0.0; e.tokens * e.heads * e.v];
        let mut ht = h0.map_or_else(|| vec![0.0; e.state_len()], <[f64]>::to_vec);
        for n in 0..e.seqs() {
            for h in 0..e.heads {
                let s = &mut ht[(n * e.heads + h) * e.k * e.v..][..e.k * e.v];
                for (first, len) in chunks(e, n) {
                    let c = Chunk::new(self, e, (first, len), h);
                    let u = c.residual(s, dims);
                    let out = c.output(s, &u, scale, dims);
                    for t in 0..len {
                        o[((first + t) * e.heads + h) * e.v..][..e.v]
                            .copy_from_slice(&out[t * e.v..][..e.v]);
                    }
                    c.advance(s, &u, dims);
                }
            }
        }
        (o, ht)
    }

    /// The backward of [`Host::backward`] in chunks of [`CHUNK`] tokens.
    pub(super) fn backward_chunked(
        &self,
        e: &Extent,
        h0: Option<&[f64]>,
        scale: f64,
        dout: &[f64],
        dht: Option<&[f64]>,
    ) -> HostGrads {
        let (kd, vd) = (e.k, e.v);
        let qlen = e.tokens * e.heads * kd;
        let mut grads = HostGrads {
            dq: vec![0.0; qlen],
            dk: vec![0.0; qlen],
            dv: vec![0.0; e.tokens * e.heads * vd],
            dg: vec![0.0; qlen],
            dbeta: vec![0.0; e.tokens * e.heads],
            dh0: dht.map_or_else(|| vec![0.0; e.state_len()], <[f64]>::to_vec),
        };
        let kv = kd * vd;
        for n in 0..e.seqs() {
            for h in 0..e.heads {
                let at = (n * e.heads + h) * kv;
                let mut s = h0.map_or_else(|| vec![0.0; kv], |h0| h0[at..][..kv].to_vec());
                let mut kept = Vec::new();
                for (first, len) in chunks(e, n) {
                    let c = Chunk::new(self, e, (first, len), h);
                    let u = c.residual(&s, [kd, vd]);
                    kept.push((first, s.clone(), u.clone()));
                    c.advance(&mut s, &u, [kd, vd]);
                }
                let mut ds = grads.dh0[at..][..kv].to_vec();
                for (first, s, u) in kept.into_iter().rev() {
                    let len = CHUNK.min(e.spans[n + 1] - first);
                    let c = Chunk::new(self, e, (first, len), h);
                    let dov: Vec<f64> = (first..first + len)
                        .flat_map(|t| dout[(t * e.heads + h) * vd..][..vd].iter().copied())
                        .collect();
                    let g = c.backward(&s, &u, &dov, &mut ds, scale, [kd, vd]);
                    for t in 0..len {
                        let tok = (first + t) * e.heads + h;
                        let dst = [&mut grads.dq, &mut grads.dk, &mut grads.dg];
                        for (dst, src) in dst.into_iter().zip([&g.dq, &g.dk, &g.dg]) {
                            dst[tok * kd..][..kd].copy_from_slice(&src[t * kd..][..kd]);
                        }
                        grads.dv[tok * vd..][..vd].copy_from_slice(&g.dv[t * vd..][..vd]);
                        grads.dbeta[tok] = g.dbeta[t];
                    }
                }
                grads.dh0[at..][..kv].copy_from_slice(&ds);
            }
        }
        grads
    }
}

/// Gradients of one chunk's inputs, `[len, k]`, `[len, v]` or `[len]`.
struct ChunkGrads {
    dq: Vec<f64>,
    dk: Vec<f64>,
    dv: Vec<f64>,
    dg: Vec<f64>,
    dbeta: Vec<f64>,
}

impl Chunk {
    /// Takes the gradient `ds` of the state after the chunk to the state `s` before it,
    /// given the chunk's residuals `u` and output gradient `dout`.
    fn backward(
        &self,
        s: &[f64],
        u: &[f64],
        dout: &[f64],
        ds: &mut [f64],
        scale: f64,
        [kd, vd]: [usize; 2],
    ) -> ChunkGrads {
        let len = self.len;
        let mut du = product(&self.p, true, dout, false, [len, len, vd]);
        let back = product(&self.kd, false, ds, false, [len, kd, vd]);
        du.iter_mut()
            .zip(&back)
            .for_each(|(x, b)| *x = scale * *x + b);
        let dqg = product(dout, false, s, true, [len, vd, kd]);
        let dkd = product(u, false, ds, true, [len, vd, kd]);
        let dw = product(&du, false, s, true, [len, vd, kd]);
        let dgl: Vec<f64> = (0..kd)
            .map(|r| (0..vd).map(|c| ds[r * vd + c] * s[r * vd + c]).sum())
            .collect();
        let dx: Vec<f64> = product(&self.tri, true, &dw, false, [len, len, kd])
            .iter()
            .map(|x| -x)
            .collect();
        let dy = product(&self.tri, true, &du, false, [len, len, vd]);
        let mut dm = product(&dx, false, &self.w, true, [len, kd, len]);
        let dmv = product(&dy, false, &self.u0, true, [len, vd, len]);
        let mut dp = product(dout, false, u, true, [len, vd, len]);
        for t in 0..len {
            for i in 0..len {
                let at = t * len + i;
                dm[at] = if i < t { -(dm[at] + dmv[at]) } else { 0.0 };
                dp[at] = if i <= t { scale * dp[at] } else { 0.0 };
            }
        }
        let qg_back = product(&self.qg, true, dout, false, [kd, len, vd]);
        let w_back = product(&self.w, true, &du, false, [kd, len, vd]);
        for i in 0..kd * vd {
            ds[i] = self.gl[i / vd] * ds[i] + scale * qg_back[i] - w_back[i];
        }
        let beta = &self.beta;
        let dv: Vec<f64> = (0..len * vd).map(|i| beta[i / vd] * dy[i]).collect();
        let dbeta: Vec<f64> = (0..len)
            .map(|t| {
                let row = |a: &[f64], b: &[f64], d: usize| -> f64 {
                    a[t * d..][..d]
                        .iter()
                        .zip(&b[t * d..][..d])
                        .map(|(x, y)| x * y)
                        .sum()
                };
                row(&dy, &self.v, vd) + row(&dx, &self.kg, kd) + row(&dm, &self.a, len)
            })
            .collect();
        let gc = &self.gc;
        let last = len - 1;
        let (mut dq, mut dk, mut dg) = (
            vec![0.0; len * kd],
            vec![0.0; len * kd],
            vec![0.0; len * kd],
        );
        for t in 0..len {
            for r in 0..kd {
                let at = t * kd + r;
                let mut q_acc = scale * dqg[at] * gc[at].exp();
                let mut plus = beta[t] * dx[at] * gc[at].exp();
                let mut minus = dkd[at] * (gc[last * kd + r] - gc[at]).exp();
                for i in 0..len {
                    let (k_i, q_i) = (self.k[i * kd + r], self.q[i * kd + r]);
                    if i <= t {
                        let decay = (gc[at] - gc[i * kd + r]).exp();
                        q_acc += dp[t * len + i] * k_i * decay;
                        plus += beta[t] * dm[t * len + i] * k_i * decay;
                    }
                    if i >= t {
                        let decay = (gc[i * kd + r] - gc[at]).exp();
                        minus += (dp[i * len + t] * q_i + beta[i] * dm[i * len + t] * k_i) * decay;
                    }
                }
                dq[at] = q_acc;
                dk[at] = plus + minus;
                dg[at] = self.q[at] * q_acc + self.k[at] * (plus - minus);
            }
        }
        for r in 0..kd {
            dg[last * kd + r] += (0..len)
                .map(|t| self.kd[t * kd + r] * dkd[t * kd + r])
                .sum::<f64>()
                + self.gl[r] * dgl[r];
            for t in (0..last).rev() {
                dg[t * kd + r] += dg[(t + 1) * kd + r];
            }
        }
        ChunkGrads {
            dq,
            dk,
            dv,
            dg,
            dbeta,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::check::values;

    #[test]
    fn chunks_match_the_recurrence() {
        let cases: [(&[usize], [usize; 3], bool); 5] = [
            (&[0, 1], [1, 5, 3], true),
            (&[0, 64], [2, 8, 6], false),
            (&[0, 65, 65, 128], [1, 6, 7], true),
            (&[0, 3, 200], [2, 9, 4], true),
            (&[0, 130, 193], [1, 4, 5], false),
        ];
        for (seed, (spans, [heads, k, v], with_state)) in cases.into_iter().enumerate() {
            let seed = 10 * seed as u64;
            let e = Extent {
                tokens: spans[spans.len() - 1],
                heads,
                k,
                v,
                spans: spans.to_vec(),
            };
            let rows = e.tokens * heads;
            let kr = 1.0 / (k as f64).sqrt();
            let x = Host {
                q: values(rows * k, seed + 1, -1.0, 1.0),
                k: values(rows * k, seed + 2, -kr, kr),
                v: values(rows * v, seed + 3, -1.0, 1.0),
                g: values(rows * k, seed + 4, -0.6, -0.01),
                beta: values(rows, seed + 5, 0.2, 1.8),
            };
            let h0 = with_state.then(|| values(e.state_len(), seed + 6, -1.0, 1.0));
            let dht = with_state.then(|| values(e.state_len(), seed + 7, -1.0, 1.0));
            let dout = values(rows * v, seed + 8, -1.0, 1.0);
            let close = |a: &[f64], b: &[f64], what: &str| {
                assert_eq!(a.len(), b.len());
                for (i, (x, y)) in a.iter().zip(b).enumerate() {
                    assert!(
                        (x - y).abs() <= 1e-9 * (1.0 + x.abs()),
                        "{what} {i}: {x} {y}"
                    );
                }
            };
            let (o, ht) = x.forward(&e, h0.as_deref(), 0.3);
            let (oc, htc) = x.forward_chunked(&e, h0.as_deref(), 0.3);
            close(&o, &oc, "o");
            close(&ht, &htc, "final state");
            let want = x.backward(&e, h0.as_deref(), 0.3, &dout, dht.as_deref());
            let got = x.backward_chunked(&e, h0.as_deref(), 0.3, &dout, dht.as_deref());
            close(&want.dq, &got.dq, "dq");
            close(&want.dk, &got.dk, "dk");
            close(&want.dv, &got.dv, "dv");
            close(&want.dg, &got.dg, "dg");
            close(&want.dbeta, &got.dbeta, "dbeta");
            close(&want.dh0, &got.dh0, "dh0");
        }
    }
}
