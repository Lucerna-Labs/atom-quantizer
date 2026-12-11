//! Pure `#![no_std]` double-precision transcendentals, `4x4` Hermitian density-operator
//! linear algebra, Jacobi eigendecomposition, unitary matrix exponential, exact Kraus CPTP
//! channels, and exact Petz transpose recovery maps.

#![allow(clippy::needless_range_loop)]

pub const PI: f64 = core::f64::consts::PI;
pub const TAU: f64 = core::f64::consts::TAU;
pub const LN2: f64 = core::f64::consts::LN_2;
pub const INV_LN2: f64 = core::f64::consts::LOG2_E;
pub const EPS_RANK: f64 = 1.0e-12;

#[inline]
pub fn fabs(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & !(1u64 << 63))
}

#[inline]
pub fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[inline]
pub fn floor_f64(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let t = x as i64 as f64;
    if x < 0.0 && t != x {
        t - 1.0
    } else {
        t
    }
}

#[inline]
pub fn rint_f64(x: f64) -> f64 {
    if x >= 0.0 {
        floor_f64(x + 0.5)
    } else {
        -floor_f64(-x + 0.5)
    }
}

#[inline]
pub fn wrap_tau(mut x: f64) -> f64 {
    let k = (x / TAU) as i64;
    x -= (k as f64) * TAU;
    if x < 0.0 {
        x += TAU;
    }
    if x >= TAU {
        x -= TAU;
    }
    x
}

#[inline]
pub fn sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let bits = x.to_bits();
    let mut g = f64::from_bits((bits >> 1) + (0x3FF0_0000_0000_0000u64 >> 1));
    if !g.is_finite() || g <= 0.0 {
        g = 1.0;
    }
    for _ in 0..7 {
        g = 0.5 * (g + x / g);
    }
    g
}

#[inline]
pub fn exp_f64(x: f64) -> f64 {
    if x <= -708.0 {
        return 0.0;
    }
    if x >= 709.0 {
        return f64::from_bits(0x7FE0_0000_0000_0000);
    }
    let kf = x * INV_LN2;
    let k = if kf >= 0.0 { (kf + 0.5) as i64 } else { (kf - 0.5) as i64 };
    let r = x - (k as f64) * LN2;
    let mut term = 1.0;
    let mut sum = 1.0;
    for n in 1..=18 {
        term *= r / (n as f64);
        sum += term;
    }
    let kc = k.clamp(-1022, 1023);
    let scale = f64::from_bits(((kc + 1023) as u64) << 52);
    sum * scale
}

#[inline]
pub fn ln_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return -1000.0;
    }
    let bits = x.to_bits();
    let mut k = ((bits >> 52) & 0x7FF) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | (1023u64 << 52));
    if m >= core::f64::consts::SQRT_2 {
        m *= 0.5;
        k += 1;
    }
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let mut p = y;
    let mut sum = 0.0;
    let mut denom = 1.0;
    for _ in 0..14 {
        sum += p / denom;
        p *= y2;
        denom += 2.0;
    }
    2.0 * sum + (k as f64) * LN2
}

#[inline]
pub fn log2_f64(x: f64) -> f64 {
    ln_f64(x) * INV_LN2
}

#[inline]
pub fn pow_f64(base: f64, exp: f64) -> f64 {
    if base <= 0.0 {
        0.0
    } else {
        exp_f64(exp * ln_f64(base))
    }
}

#[inline]
pub fn tanh_f64(x: f64) -> f64 {
    let ax = fabs(x);
    if ax > 20.0 {
        return if x >= 0.0 { 1.0 } else { -1.0 };
    }
    let e2 = exp_f64(2.0 * ax);
    let v = (e2 - 1.0) / (e2 + 1.0);
    if x < 0.0 { -v } else { v }
}

#[inline]
pub fn sin_cos_f64(mut x: f64) -> (f64, f64) {
    let k = (x / TAU + if x >= 0.0 { 0.5 } else { -0.5 }) as i64;
    x -= (k as f64) * TAU;
    if x > PI {
        x -= TAU;
    } else if x < -PI {
        x += TAU;
    }
    let mut sign_s = 1.0;
    let mut sign_c = 1.0;
    if x < 0.0 {
        x = -x;
        sign_s = -1.0;
    }
    if x > PI * 0.5 {
        x = PI - x;
        sign_c = -1.0;
    }
    let swap = x > PI * 0.25;
    if swap {
        x = PI * 0.5 - x;
    }
    let x2 = x * x;
    let mut s = x;
    let mut ts = x;
    let mut c = 1.0;
    let mut tc = 1.0;
    for n in 1..=9 {
        let f1 = (2 * n - 1) as f64;
        let f2 = (2 * n) as f64;
        let f3 = (2 * n + 1) as f64;
        tc = -tc * x2 / (f1 * f2);
        ts = -ts * x2 / (f2 * f3);
        c += tc;
        s += ts;
    }
    if swap {
        (c * sign_s, s * sign_c)
    } else {
        (s * sign_s, c * sign_c)
    }
}

#[inline]
pub fn insertion_sort(slice: &mut [f64]) {
    for i in 1..slice.len() {
        let key = slice[i];
        let mut j = i;
        while j > 0 && slice[j - 1] > key {
            slice[j] = slice[j - 1];
            j -= 1;
        }
        slice[j] = key;
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };

    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn add(self, o: Self) -> Self {
        Self { re: self.re + o.re, im: self.im + o.im }
    }

    #[inline]
    pub fn sub(self, o: Self) -> Self {
        Self { re: self.re - o.re, im: self.im - o.im }
    }

    #[inline]
    pub fn mul(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self { re: self.re * s, im: self.im * s }
    }

    #[inline]
    pub fn conj(self) -> Self {
        Self { re: self.re, im: -self.im }
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub fn abs(self) -> f64 {
        sqrt_f64(self.norm_sq())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CMat2 {
    pub m: [[C64; 2]; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct CMat4 {
    pub m: [[C64; 4]; 4],
}

impl CMat4 {
    pub const fn zero() -> Self {
        Self { m: [[C64::ZERO; 4]; 4] }
    }

    pub const fn identity() -> Self {
        let mut r = Self::zero();
        r.m[0][0] = C64::ONE;
        r.m[1][1] = C64::ONE;
        r.m[2][2] = C64::ONE;
        r.m[3][3] = C64::ONE;
        r
    }

    pub const fn maximally_mixed() -> Self {
        let mut r = Self::zero();
        let q = C64::new(0.25, 0.0);
        r.m[0][0] = q;
        r.m[1][1] = q;
        r.m[2][2] = q;
        r.m[3][3] = q;
        r
    }

    pub fn from_diag(d: [f64; 4]) -> Self {
        let mut r = Self::zero();
        for i in 0..4 {
            r.m[i][i] = C64::new(d[i], 0.0);
        }
        r
    }

    pub fn add(&self, o: &Self) -> Self {
        let mut r = Self::zero();
        for i in 0..4 {
            for j in 0..4 {
                r.m[i][j] = self.m[i][j].add(o.m[i][j]);
            }
        }
        r
    }

    pub fn sub(&self, o: &Self) -> Self {
        let mut r = Self::zero();
        for i in 0..4 {
            for j in 0..4 {
                r.m[i][j] = self.m[i][j].sub(o.m[i][j]);
            }
        }
        r
    }

    pub fn scale(&self, s: f64) -> Self {
        let mut r = Self::zero();
        for i in 0..4 {
            for j in 0..4 {
                r.m[i][j] = self.m[i][j].scale(s);
            }
        }
        r
    }

    pub fn mul(&self, o: &Self) -> Self {
        let mut r = Self::zero();
        for i in 0..4 {
            for j in 0..4 {
                let mut acc = C64::ZERO;
                for k in 0..4 {
                    acc = acc.add(self.m[i][k].mul(o.m[k][j]));
                }
                r.m[i][j] = acc;
            }
        }
        r
    }

    pub fn dagger(&self) -> Self {
        let mut r = Self::zero();
        for i in 0..4 {
            for j in 0..4 {
                r.m[i][j] = self.m[j][i].conj();
            }
        }
        r
    }

    pub fn conjugate_by(&self, x: &Self) -> Self {
        self.mul(x).mul(&self.dagger())
    }

    pub fn trace(&self) -> C64 {
        self.m[0][0].add(self.m[1][1]).add(self.m[2][2]).add(self.m[3][3])
    }

    pub fn hermitize(&self) -> Self {
        let mut r = Self::zero();
        for i in 0..4 {
            r.m[i][i] = C64::new(self.m[i][i].re, 0.0);
            for j in (i + 1)..4 {
                let avg = self.m[i][j].add(self.m[j][i].conj()).scale(0.5);
                r.m[i][j] = avg;
                r.m[j][i] = avg.conj();
            }
        }
        r
    }

    pub fn max_hermiticity_err(&self) -> f64 {
        let mut err = 0.0;
        for i in 0..4 {
            for j in 0..4 {
                let d = self.m[i][j].sub(self.m[j][i].conj()).abs();
                if d > err {
                    err = d;
                }
            }
        }
        err
    }

    pub fn dephase_diagonal(&self) -> Self {
        let mut r = Self::zero();
        for i in 0..4 {
            r.m[i][i] = C64::new(self.m[i][i].re.max(0.0), 0.0);
        }
        r.normalize_density()
    }

    pub fn normalize_density(&self) -> Self {
        let h = self.hermitize();
        let tr = h.trace().re;
        if tr.is_finite() && tr > 1.0e-18 {
            h.scale(1.0 / tr).hermitize()
        } else {
            Self::maximally_mixed()
        }
    }

    pub fn diagonal_probs(&self) -> [f64; 4] {
        let mut p = [0.0; 4];
        let mut s = 0.0;
        for i in 0..4 {
            p[i] = self.m[i][i].re.max(0.0);
            s += p[i];
        }
        if s > 1.0e-18 {
            for i in 0..4 {
                p[i] /= s;
            }
        } else {
            p = [0.25; 4];
        }
        p
    }

    pub fn l1_coherence(&self) -> f64 {
        let mut acc = 0.0;
        for i in 0..4 {
            for j in 0..4 {
                if i != j {
                    acc += self.m[i][j].abs();
                }
            }
        }
        acc
    }

    pub fn frobenius_diff(&self, o: &Self) -> f64 {
        let mut acc = 0.0;
        for i in 0..4 {
            for j in 0..4 {
                acc += self.m[i][j].sub(o.m[i][j]).norm_sq();
            }
        }
        sqrt_f64(acc)
    }

    pub fn all_finite(&self) -> bool {
        for i in 0..4 {
            for j in 0..4 {
                if !self.m[i][j].re.is_finite() || !self.m[i][j].im.is_finite() {
                    return false;
                }
            }
        }
        true
    }
}

pub fn kron2(a: &CMat2, b: &CMat2) -> CMat4 {
    let mut r = CMat4::zero();
    for i in 0..2 {
        for j in 0..2 {
            for p in 0..2 {
                for q in 0..2 {
                    r.m[2 * i + p][2 * j + q] = a.m[i][j].mul(b.m[p][q]);
                }
            }
        }
    }
    r
}

pub fn jacobi_hermitian_4x4(mat: &CMat4) -> ([f64; 4], CMat4) {
    let mut a = mat.hermitize();
    let mut v = CMat4::identity();
    for _ in 0..32 {
        let mut max_off = 0.0;
        let mut p_idx = 0;
        let mut q_idx = 1;
        for i in 0..4 {
            for j in (i + 1)..4 {
                let mag = a.m[i][j].abs();
                if mag > max_off {
                    max_off = mag;
                    p_idx = i;
                    q_idx = j;
                }
            }
        }
        if max_off < 1.0e-15 {
            break;
        }
        let apq = a.m[p_idx][q_idx];
        let phase = C64::new(apq.re / max_off, -apq.im / max_off);
        let phase_conj = phase.conj();

        let app = a.m[p_idx][p_idx].re;
        let aqq = a.m[q_idx][q_idx].re;
        let diff = aqq - app;
        let tau = diff / (2.0 * max_off);
        let t = if tau >= 0.0 {
            1.0 / (tau + sqrt_f64(1.0 + tau * tau))
        } else {
            -1.0 / (-tau + sqrt_f64(1.0 + tau * tau))
        };
        let c = 1.0 / sqrt_f64(1.0 + t * t);
        let s = t * c;

        let mut u = CMat4::identity();
        u.m[p_idx][p_idx] = C64::new(c, 0.0);
        u.m[q_idx][q_idx] = C64::new(c, 0.0);
        u.m[p_idx][q_idx] = phase_conj.scale(s);
        u.m[q_idx][p_idx] = phase.scale(-s);

        a = u.dagger().mul(&a).mul(&u).hermitize();
        v = v.mul(&u);
    }

    let mut evals = [a.m[0][0].re, a.m[1][1].re, a.m[2][2].re, a.m[3][3].re];
    let mut order = [0usize, 1, 2, 3];
    for i in 0..4 {
        for j in (i + 1)..4 {
            if evals[order[j]] > evals[order[i]] {
                order.swap(i, j);
            }
        }
    }
    let mut sorted_e = [0.0; 4];
    let mut sorted_v = CMat4::zero();
    for col in 0..4 {
        sorted_e[col] = evals[order[col]];
        for row in 0..4 {
            sorted_v.m[row][col] = v.m[row][order[col]];
        }
    }
    evals = sorted_e;
    (evals, sorted_v)
}

pub fn mat_exp_neg_i_h(h: &CMat4) -> CMat4 {
    let (evals, v) = jacobi_hermitian_4x4(h);
    let mut d = CMat4::zero();
    for i in 0..4 {
        let (s, c) = sin_cos_f64(-evals[i]);
        d.m[i][i] = C64::new(c, s);
    }
    v.mul(&d).mul(&v.dagger())
}

pub fn mat_sqrt_psd(rho: &CMat4) -> CMat4 {
    let (evals, v) = jacobi_hermitian_4x4(rho);
    let mut d = [0.0; 4];
    for i in 0..4 {
        d[i] = sqrt_f64(evals[i].max(0.0));
    }
    v.mul(&CMat4::from_diag(d)).mul(&v.dagger()).hermitize()
}

pub fn mat_inv_sqrt_psd(rho: &CMat4, floor: f64) -> CMat4 {
    let (evals, v) = jacobi_hermitian_4x4(rho);
    let mut d = [0.0; 4];
    for i in 0..4 {
        let ev = evals[i];
        d[i] = if ev > floor { 1.0 / sqrt_f64(ev) } else { 0.0 };
    }
    v.mul(&CMat4::from_diag(d)).mul(&v.dagger()).hermitize()
}

pub fn shannon_entropy_4(p: &[f64; 4]) -> f64 {
    let mut h = 0.0;
    for &x in p {
        if x > 1.0e-15 {
            h -= x * log2_f64(x);
        }
    }
    h.max(0.0)
}

pub fn von_neumann_entropy_4(rho: &CMat4) -> f64 {
    let (evals, _) = jacobi_hermitian_4x4(rho);
    let mut s = 0.0;
    for &ev in &evals {
        if ev > 1.0e-15 {
            s -= ev * log2_f64(ev);
        }
    }
    s.max(0.0)
}

pub fn relative_entropy_of_coherence(rho: &CMat4) -> f64 {
    let d = rho.diagonal_probs();
    (shannon_entropy_4(&d) - von_neumann_entropy_4(rho)).max(0.0)
}

fn partial_trace_a(rho: &CMat4) -> CMat2 {
    let mut r = CMat2 { m: [[C64::ZERO; 2]; 2] };
    for i in 0..2 {
        for j in 0..2 {
            r.m[i][j] = rho.m[2 * i][2 * j].add(rho.m[2 * i + 1][2 * j + 1]);
        }
    }
    r
}

fn partial_trace_b(rho: &CMat4) -> CMat2 {
    let mut r = CMat2 { m: [[C64::ZERO; 2]; 2] };
    for i in 0..2 {
        for j in 0..2 {
            r.m[i][j] = rho.m[i][j].add(rho.m[i + 2][j + 2]);
        }
    }
    r
}

fn von_neumann_entropy_2(rho: &CMat2) -> f64 {
    let a = rho.m[0][0].re;
    let d = rho.m[1][1].re;
    let b2 = rho.m[0][1].norm_sq();
    let tr = a + d;
    let disc = sqrt_f64(((a - d) * (a - d) + 4.0 * b2).max(0.0));
    let l1 = 0.5 * (tr + disc);
    let l2 = 0.5 * (tr - disc);
    let mut s = 0.0;
    if l1 > 1.0e-15 {
        s -= l1 * log2_f64(l1);
    }
    if l2 > 1.0e-15 {
        s -= l2 * log2_f64(l2);
    }
    s.max(0.0)
}

pub fn bipartite_mutual_info(rho: &CMat4) -> f64 {
    let sa = von_neumann_entropy_2(&partial_trace_a(rho));
    let sb = von_neumann_entropy_2(&partial_trace_b(rho));
    let sab = von_neumann_entropy_4(rho);
    (sa + sb - sab).max(0.0)
}

pub fn coherent_info_a_to_b(rho: &CMat4) -> f64 {
    let sb = von_neumann_entropy_2(&partial_trace_b(rho));
    let sab = von_neumann_entropy_4(rho);
    sb - sab
}

pub fn uhlmann_fidelity_4(rho: &CMat4, sigma: &CMat4) -> f64 {
    let sr = mat_sqrt_psd(rho);
    let inner = sr.mul(sigma).mul(&sr).hermitize();
    let (evals, _) = jacobi_hermitian_4x4(&inner);
    let mut root_sum = 0.0;
    for &ev in &evals {
        root_sum += sqrt_f64(ev.max(0.0));
    }
    clamp(root_sum * root_sum, 0.0, 1.0)
}

#[derive(Clone, Copy, Debug)]
pub struct KrausSet4 {
    pub ops: [CMat4; 8],
    pub len: usize,
}

impl KrausSet4 {
    pub const fn empty() -> Self {
        Self { ops: [CMat4::zero(); 8], len: 0 }
    }

    pub fn apply(&self, rho: &CMat4) -> CMat4 {
        let mut acc = CMat4::zero();
        for k in 0..self.len {
            acc = acc.add(&self.ops[k].conjugate_by(rho));
        }
        acc.hermitize()
    }

    pub fn completeness_err(&self) -> f64 {
        let mut acc = CMat4::zero();
        for k in 0..self.len {
            acc = acc.add(&self.ops[k].dagger().mul(&self.ops[k]));
        }
        acc.frobenius_diff(&CMat4::identity())
    }

    pub fn petz_recovery_kraus(&self, sigma: &CMat4) -> Self {
        let e_sig = self.apply(sigma).normalize_density();
        let s_half = mat_sqrt_psd(sigma);
        let inv_e_half = mat_inv_sqrt_psd(&e_sig, EPS_RANK);
        let mut out = Self::empty();
        out.len = self.len;
        for k in 0..self.len {
            out.ops[k] = s_half.mul(&self.ops[k].dagger()).mul(&inv_e_half);
        }
        out
    }
}
