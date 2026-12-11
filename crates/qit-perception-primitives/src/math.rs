//! Pure `#![no_std]` floating-point helpers, `4x4` complex Hermitian linear algebra,
//! cyclic Jacobi eigensolver, entropic functionals, and Petz transpose recovery.

#![allow(clippy::needless_range_loop)]

pub const PI: f64 = core::f64::consts::PI;
pub const FRAC_PI_2: f64 = core::f64::consts::FRAC_PI_2;
pub const FRAC_PI_4: f64 = core::f64::consts::FRAC_PI_4;
pub const TAU: f64 = 2.0 * PI;
pub const LN_2: f64 = core::f64::consts::LN_2;
pub const SQRT1_2: f64 = core::f64::consts::FRAC_1_SQRT_2;
pub const SQRT_2: f64 = core::f64::consts::SQRT_2;
pub const EPS_RANK: f64 = 1.0e-12;

// High-precision Cody-Waite split of PI/2.
const PI2_HI: f64 = 1.57079632673412561417e+00;
const PI2_MID: f64 = 6.07710050630396597660e-11;
const PI2_LO: f64 = 2.02226624879595063154e-21;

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
    if !x.is_finite() || fabs(x) >= 4503599627370496.0 {
        return x;
    }
    let i = x as i64;
    let d = i as f64;
    if d > x {
        (i - 1) as f64
    } else {
        d
    }
}

#[inline]
pub fn wrap_tau(x: f64) -> f64 {
    if !x.is_finite() {
        return 0.0;
    }
    let r = x - TAU * floor_f64(x / TAU);
    if r < 0.0 {
        r + TAU
    } else if r >= TAU {
        r - TAU
    } else {
        r
    }
}

fn frexp_pos(mut x: f64) -> (f64, i32) {
    let mut e_adj = 0i32;
    if x < 2.2250738585072014e-308 {
        x *= 18014398509481984.0;
        e_adj = -54;
    }
    let b = x.to_bits();
    let e = (((b >> 52) & 0x7ff) as i32) - 1022 + e_adj;
    let m = f64::from_bits((b & 0x000f_ffff_ffff_ffff) | (1022u64 << 52));
    (m, e)
}

#[inline]
fn pow2_i32(e: i32) -> f64 {
    if e < -1022 {
        0.0
    } else if e > 1023 {
        f64::from_bits(0x7fe0_0000_0000_0000)
    } else {
        f64::from_bits(((e + 1023) as u64) << 52)
    }
}

pub fn sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    let (mut m, mut e) = frexp_pos(x);
    if (e & 1) != 0 {
        m *= 2.0;
        e -= 1;
    }
    let mut y = 0.41731 + 0.59016 * m;
    for _ in 0..7 {
        y = 0.5 * (y + m / y);
    }
    y * pow2_i32(e / 2)
}

pub fn exp_f64(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_nan() || x < 0.0 {
            0.0
        } else {
            exp_f64(700.0)
        };
    }
    if x < -700.0 {
        return 0.0;
    }
    if x > 700.0 {
        return exp_f64(700.0);
    }
    let kf = floor_f64(x / LN_2 + 0.5);
    let k = kf as i32;
    let r = x - kf * LN_2;
    let mut term = 1.0;
    let mut sum = 1.0;
    for n in 1..=18 {
        term *= r / (n as f64);
        sum += term;
    }
    sum * pow2_i32(k)
}

pub fn ln_f64(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return -1.0e300;
    }
    let (mut m, mut e) = frexp_pos(x);
    if m < SQRT1_2 {
        m *= 2.0;
        e -= 1;
    }
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let mut power = u;
    let mut sum = 0.0;
    for k in 0..14 {
        sum += power / ((2 * k + 1) as f64);
        power *= u2;
    }
    2.0 * sum + (e as f64) * LN_2
}

#[inline]
pub fn log2_f64(x: f64) -> f64 {
    ln_f64(x) / LN_2
}

fn kernel_sin(r: f64) -> f64 {
    let r2 = r * r;
    let mut term = r;
    let mut sum = r;
    for k in 1..=10 {
        let d = ((2 * k) * (2 * k + 1)) as f64;
        term *= -r2 / d;
        sum += term;
    }
    sum
}

fn kernel_cos(r: f64) -> f64 {
    let r2 = r * r;
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..=10 {
        let d = ((2 * k - 1) * (2 * k)) as f64;
        term *= -r2 / d;
        sum += term;
    }
    sum
}

pub fn sin_cos_f64(x: f64) -> (f64, f64) {
    if !x.is_finite() {
        return (0.0, 1.0);
    }
    let k_f = floor_f64(x / FRAC_PI_2 + 0.5);
    let q = (k_f as i64).rem_euclid(4);
    let r = ((x - k_f * PI2_HI) - k_f * PI2_MID) - k_f * PI2_LO;
    let s = kernel_sin(r);
    let c = kernel_cos(r);
    match q {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

pub fn sin_f64(x: f64) -> f64 {
    sin_cos_f64(x).0
}

pub fn cos_f64(x: f64) -> f64 {
    sin_cos_f64(x).1
}

/// Pure `#![no_std]` `atan(x)` on `[0, 1]` using rational identity reduction into `[0, tan(pi/12)]`
/// followed by alternating odd Taylor series accurate to `< 1e-15`.
fn atan_unit(mut x: f64) -> f64 {
    // Reduce into [0, sqrt(3) - 2] = [0, 0.267949] via atan(x) = pi/6 + atan((sqrt(3)*x - 1)/(sqrt(3) + x)).
    const TAN_PI_12: f64 = 0.2679491924311227; // tan(15 deg) = 2 - sqrt(3)
    const SQRT_3: f64 = 1.7320508075688772;
    const FRAC_PI_6: f64 = PI / 6.0;
    let mut offset = 0.0;
    if x > TAN_PI_12 {
        x = (SQRT_3 * x - 1.0) / (SQRT_3 + x);
        offset = FRAC_PI_6;
    }
    let x2 = x * x;
    let mut power = x;
    let mut sum = 0.0;
    for k in 0..14 {
        let sign = if k & 1 == 0 { 1.0 } else { -1.0 };
        sum += sign * power / ((2 * k + 1) as f64);
        power *= x2;
    }
    offset + sum
}

pub fn atan2_f64(y: f64, x: f64) -> f64 {
    if !x.is_finite() || !y.is_finite() {
        return 0.0;
    }
    if x == 0.0 && y == 0.0 {
        return 0.0;
    }
    let ax = fabs(x);
    let ay = fabs(y);
    let base = if ax >= ay {
        atan_unit(ay / ax)
    } else {
        FRAC_PI_2 - atan_unit(ax / ay)
    };
    if x >= 0.0 {
        if y >= 0.0 { base } else { -base }
    } else if y >= 0.0 {
        PI - base
    } else {
        base - PI
    }
}

/// Complex number (`f64`).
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
    pub fn from_polar(r: f64, theta: f64) -> Self {
        let (s, c) = sin_cos_f64(theta);
        Self { re: r * c, im: r * s }
    }

    #[inline]
    pub const fn conj(self) -> Self {
        Self { re: self.re, im: -self.im }
    }

    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        Self { re: self.re + rhs.re, im: self.im + rhs.im }
    }

    #[inline]
    pub fn sub(self, rhs: Self) -> Self {
        Self { re: self.re - rhs.re, im: self.im - rhs.im }
    }

    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }

    #[inline]
    pub fn mul_f64(self, k: f64) -> Self {
        Self { re: self.re * k, im: self.im * k }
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

/// `2x2` complex matrix for subsystem reductions and Kronecker lifts.
#[derive(Clone, Copy, Debug)]
pub struct Mat2C {
    pub m: [[C64; 2]; 2],
}

impl Mat2C {
    pub fn hermitian_eigenvalues(&self) -> [f64; 2] {
        let a = self.m[0][0].re;
        let d = self.m[1][1].re;
        let b_sq = self.m[0][1].norm_sq();
        let half_tr = 0.5 * (a + d);
        let half_diff = 0.5 * (a - d);
        let rad = sqrt_f64(half_diff * half_diff + b_sq);
        [half_tr + rad, half_tr - rad]
    }
}

/// `4x4` complex matrix for bipartite two-subsystem density operators.
#[derive(Clone, Copy, Debug)]
pub struct Mat4C {
    pub m: [[C64; 4]; 4],
}

impl Mat4C {
    pub const fn zero() -> Self {
        Self { m: [[C64::ZERO; 4]; 4] }
    }

    pub const fn identity() -> Self {
        let mut r = Self::zero();
        let mut i = 0;
        while i < 4 {
            r.m[i][i] = C64::ONE;
            i += 1;
        }
        r
    }

    pub const fn maximally_mixed() -> Self {
        let mut r = Self::zero();
        let q = C64::new(0.25, 0.0);
        let mut i = 0;
        while i < 4 {
            r.m[i][i] = q;
            i += 1;
        }
        r
    }

    pub fn add(&self, rhs: &Self) -> Self {
        let mut out = Self::zero();
        for i in 0..4 {
            for j in 0..4 {
                out.m[i][j] = self.m[i][j].add(rhs.m[i][j]);
            }
        }
        out
    }

    pub fn sub(&self, rhs: &Self) -> Self {
        let mut out = Self::zero();
        for i in 0..4 {
            for j in 0..4 {
                out.m[i][j] = self.m[i][j].sub(rhs.m[i][j]);
            }
        }
        out
    }

    pub fn mul_f64(&self, k: f64) -> Self {
        let mut out = Self::zero();
        for i in 0..4 {
            for j in 0..4 {
                out.m[i][j] = self.m[i][j].mul_f64(k);
            }
        }
        out
    }

    pub fn mul(&self, rhs: &Self) -> Self {
        let mut out = Self::zero();
        for i in 0..4 {
            for j in 0..4 {
                let mut acc = C64::ZERO;
                for k in 0..4 {
                    acc = acc.add(self.m[i][k].mul(rhs.m[k][j]));
                }
                out.m[i][j] = acc;
            }
        }
        out
    }

    pub fn dagger(&self) -> Self {
        let mut out = Self::zero();
        for i in 0..4 {
            for j in 0..4 {
                out.m[i][j] = self.m[j][i].conj();
            }
        }
        out
    }

    #[inline]
    pub fn conjugate_by(&self, rho: &Self) -> Self {
        self.mul(rho).mul(&self.dagger())
    }

    pub fn trace(&self) -> C64 {
        let mut acc = C64::ZERO;
        for i in 0..4 {
            acc = acc.add(self.m[i][i]);
        }
        acc
    }

    pub fn hermitize(&self) -> Self {
        let mut out = Self::zero();
        for i in 0..4 {
            out.m[i][i] = C64::new(self.m[i][i].re, 0.0);
            for j in (i + 1)..4 {
                let avg = self.m[i][j].add(self.m[j][i].conj()).mul_f64(0.5);
                out.m[i][j] = avg;
                out.m[j][i] = avg.conj();
            }
        }
        out
    }

    pub fn normalize_density(&self) -> Self {
        let h = self.hermitize();
        let tr = h.trace().re;
        if tr > 1.0e-15 && tr.is_finite() {
            h.mul_f64(1.0 / tr)
        } else {
            Self::maximally_mixed()
        }
    }

    pub fn max_hermiticity_err(&self) -> f64 {
        let mut max_e = 0.0_f64;
        for i in 0..4 {
            max_e = max_e.max(fabs(self.m[i][i].im));
            for j in (i + 1)..4 {
                let d = self.m[i][j].sub(self.m[j][i].conj()).abs();
                if d > max_e {
                    max_e = d;
                }
            }
        }
        max_e
    }

    pub fn diagonal_probs(&self) -> [f64; 4] {
        let mut d = [
            self.m[0][0].re.max(0.0),
            self.m[1][1].re.max(0.0),
            self.m[2][2].re.max(0.0),
            self.m[3][3].re.max(0.0),
        ];
        let s = d[0] + d[1] + d[2] + d[3];
        if s > 1.0e-15 {
            for x in &mut d {
                *x /= s;
            }
        } else {
            d = [0.25; 4];
        }
        d
    }

    pub fn dephase_diagonal(&self) -> Self {
        let mut out = Self::zero();
        for i in 0..4 {
            out.m[i][i] = C64::new(self.m[i][i].re.max(0.0), 0.0);
        }
        let tr = out.trace().re;
        if tr > 1.0e-15 {
            out.mul_f64(1.0 / tr)
        } else {
            Self::maximally_mixed()
        }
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

/// Cyclic complex Jacobi diagonalization of a `4x4` Hermitian matrix.
/// Returns sorted descending eigenvalues `lambda` and unitary columns `V`.
pub fn jacobi_hermitian_4x4(h: &Mat4C) -> ([f64; 4], Mat4C) {
    let mut a = h.hermitize();
    let mut v = Mat4C::identity();

    for _sweep in 0..28 {
        let mut max_off = 0.0;
        for p in 0..4 {
            for q in (p + 1)..4 {
                let abs_pq = a.m[p][q].abs();
                if abs_pq > max_off {
                    max_off = abs_pq;
                }
            }
        }
        if max_off < 1.0e-15 {
            break;
        }
        for p in 0..4 {
            for q in (p + 1)..4 {
                let apq = a.m[p][q];
                let r = apq.abs();
                if r <= 1.0e-15 {
                    continue;
                }
                let phase = C64::new(apq.re / r, apq.im / r);
                let phase_conj = phase.conj();

                let app = a.m[p][p].re;
                let aqq = a.m[q][q].re;
                let tau = (aqq - app) / (2.0 * r);
                let t_mag = 1.0 / (fabs(tau) + sqrt_f64(1.0 + tau * tau));
                let t = if tau >= 0.0 { t_mag } else { -t_mag };
                let c = 1.0 / sqrt_f64(1.0 + t * t);
                let s = t * c;

                let s_phase = phase.mul_f64(s);
                let s_phase_conj = phase_conj.mul_f64(s);

                let mut col_p = [C64::ZERO; 4];
                let mut col_q = [C64::ZERO; 4];
                for k in 0..4 {
                    col_p[k] = a.m[k][p].mul_f64(c).sub(a.m[k][q].mul(s_phase_conj));
                    col_q[k] = a.m[k][p].mul(s_phase).add(a.m[k][q].mul_f64(c));
                }
                for k in 0..4 {
                    a.m[k][p] = col_p[k];
                    a.m[k][q] = col_q[k];
                }

                let mut row_p = [C64::ZERO; 4];
                let mut row_q = [C64::ZERO; 4];
                for k in 0..4 {
                    row_p[k] = a.m[p][k].mul_f64(c).sub(a.m[q][k].mul(s_phase));
                    row_q[k] = a.m[p][k].mul(s_phase_conj).add(a.m[q][k].mul_f64(c));
                }
                for k in 0..4 {
                    a.m[p][k] = row_p[k];
                    a.m[q][k] = row_q[k];
                }

                a.m[p][q] = C64::ZERO;
                a.m[q][p] = C64::ZERO;
                a.m[p][p] = C64::new(a.m[p][p].re, 0.0);
                a.m[q][q] = C64::new(a.m[q][q].re, 0.0);

                for k in 0..4 {
                    let vp = v.m[k][p];
                    let vq = v.m[k][q];
                    v.m[k][p] = vp.mul_f64(c).sub(vq.mul(s_phase_conj));
                    v.m[k][q] = vp.mul(s_phase).add(vq.mul_f64(c));
                }
            }
        }
    }

    let mut evals = [a.m[0][0].re, a.m[1][1].re, a.m[2][2].re, a.m[3][3].re];
    for i in 0..4 {
        let mut best = i;
        for j in (i + 1)..4 {
            if evals[j] > evals[best] {
                best = j;
            }
        }
        if best != i {
            evals.swap(i, best);
            for r in 0..4 {
                let tmp = v.m[r][i];
                v.m[r][i] = v.m[r][best];
                v.m[r][best] = tmp;
            }
        }
    }
    (evals, v)
}

pub fn mat_sqrt_psd(h: &Mat4C) -> Mat4C {
    let (evals, v) = jacobi_hermitian_4x4(h);
    let mut d = Mat4C::zero();
    for i in 0..4 {
        let l = if evals[i] > 1.0e-13 { evals[i] } else { 0.0 };
        d.m[i][i] = C64::new(sqrt_f64(l), 0.0);
    }
    v.mul(&d).mul(&v.dagger()).hermitize()
}

pub fn mat_inv_sqrt_psd(h: &Mat4C, eps: f64) -> Mat4C {
    let (evals, v) = jacobi_hermitian_4x4(h);
    let mut d = Mat4C::zero();
    for i in 0..4 {
        let val = if evals[i] > eps {
            1.0 / sqrt_f64(evals[i])
        } else {
            0.0
        };
        d.m[i][i] = C64::new(val, 0.0);
    }
    v.mul(&d).mul(&v.dagger()).hermitize()
}

pub fn mat_exp_neg_i_h(h: &Mat4C) -> Mat4C {
    let (evals, v) = jacobi_hermitian_4x4(h);
    let mut d = Mat4C::zero();
    for i in 0..4 {
        d.m[i][i] = C64::from_polar(1.0, -evals[i]);
    }
    v.mul(&d).mul(&v.dagger())
}

pub fn partial_trace_b(rho: &Mat4C) -> Mat2C {
    let mut out = Mat2C { m: [[C64::ZERO; 2]; 2] };
    for a1 in 0..2 {
        for a2 in 0..2 {
            out.m[a1][a2] = rho.m[a1 * 2][a2 * 2].add(rho.m[a1 * 2 + 1][a2 * 2 + 1]);
        }
    }
    out
}

pub fn partial_trace_a(rho: &Mat4C) -> Mat2C {
    let mut out = Mat2C { m: [[C64::ZERO; 2]; 2] };
    for b1 in 0..2 {
        for b2 in 0..2 {
            out.m[b1][b2] = rho.m[b1][b2].add(rho.m[2 + b1][2 + b2]);
        }
    }
    out
}

pub fn von_neumann_entropy_2(rho: &Mat2C) -> f64 {
    let evals = rho.hermitian_eigenvalues();
    let mut s = 0.0;
    for &l in &evals {
        if l > 1.0e-15 {
            s -= l * log2_f64(l);
        }
    }
    s.max(0.0)
}

pub fn von_neumann_entropy_4(rho: &Mat4C) -> f64 {
    let (evals, _) = jacobi_hermitian_4x4(rho);
    let mut s = 0.0;
    for &l in &evals {
        if l > 1.0e-15 {
            s -= l * log2_f64(l);
        }
    }
    s.max(0.0)
}

pub fn bipartite_mutual_info(rho_ab: &Mat4C) -> f64 {
    let sa = von_neumann_entropy_2(&partial_trace_b(rho_ab));
    let sb = von_neumann_entropy_2(&partial_trace_a(rho_ab));
    let sab = von_neumann_entropy_4(rho_ab);
    sa + sb - sab
}

pub fn coherent_info_a_to_b(rho_ab: &Mat4C) -> f64 {
    let sb = von_neumann_entropy_2(&partial_trace_a(rho_ab));
    let sab = von_neumann_entropy_4(rho_ab);
    sb - sab
}

pub fn uhlmann_fidelity_4(rho: &Mat4C, tau: &Mat4C) -> f64 {
    let sr = mat_sqrt_psd(rho);
    let m = sr.mul(tau).mul(&sr).hermitize();
    let (evals, _) = jacobi_hermitian_4x4(&m);
    let mut tr_sqrt = 0.0;
    for &l in &evals {
        if l > 1.0e-13 {
            tr_sqrt += sqrt_f64(l);
        }
    }
    clamp(tr_sqrt * tr_sqrt, 0.0, 1.0)
}

pub fn kron2(a: &Mat2C, b: &Mat2C) -> Mat4C {
    let mut out = Mat4C::zero();
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                for l in 0..2 {
                    out.m[i * 2 + k][j * 2 + l] = a.m[i][j].mul(b.m[k][l]);
                }
            }
        }
    }
    out
}

#[derive(Clone, Copy, Debug)]
pub struct KrausSet4 {
    pub ops: [Mat4C; 8],
    pub len: usize,
}

impl KrausSet4 {
    pub const fn empty() -> Self {
        Self { ops: [Mat4C::zero(); 8], len: 0 }
    }

    pub fn apply(&self, rho: &Mat4C) -> Mat4C {
        let mut acc = Mat4C::zero();
        for k in 0..self.len {
            let term = self.ops[k].conjugate_by(rho);
            acc = acc.add(&term);
        }
        acc.hermitize()
    }

    pub fn completeness_err(&self) -> f64 {
        if self.len == 0 {
            return 0.0;
        }
        let mut acc = Mat4C::zero();
        for k in 0..self.len {
            let term = self.ops[k].dagger().mul(&self.ops[k]);
            acc = acc.add(&term);
        }
        let diff = acc.sub(&Mat4C::identity());
        let mut max_e = 0.0;
        for i in 0..4 {
            for j in 0..4 {
                let d = diff.m[i][j].abs();
                if d > max_e {
                    max_e = d;
                }
            }
        }
        max_e
    }

    pub fn petz_recovery_kraus(&self, sigma_ref: &Mat4C) -> Self {
        let mut out = Self::empty();
        out.len = self.len;
        let s_half = mat_sqrt_psd(sigma_ref);
        let sigma_out = self.apply(sigma_ref).hermitize();
        let inv_half = mat_inv_sqrt_psd(&sigma_out, 1.0e-9);
        for k in 0..self.len {
            out.ops[k] = s_half.mul(&self.ops[k].dagger()).mul(&inv_half);
        }
        out
    }
}
