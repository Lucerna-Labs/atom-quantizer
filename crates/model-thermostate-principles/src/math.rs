//! Deterministic `#![no_std]` elementary math and `2x2` complex linear algebra.

#![allow(clippy::needless_range_loop)]

pub const PI: f64 = 3.141_592_653_589_793_238_46;
pub const TAU: f64 = 6.283_185_307_179_586_476_93;

#[inline]
pub fn fabs(x: f64) -> f64 {
    if x < 0.0 {
        -x
    } else {
        x
    }
}

#[inline]
pub fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    if !x.is_finite() {
        return lo;
    }
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[inline]
pub fn sqrt64(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    let bits = x.to_bits();
    let guess_bits = (bits >> 1) + 0x1ff8_0000_0000_0000;
    let mut y = f64::from_bits(guess_bits);
    let mut k = 0;
    while k < 6 {
        y = 0.5 * (y + x / y);
        k += 1;
    }
    y
}

#[inline]
pub fn wrap_tau(mut a: f64) -> f64 {
    if !a.is_finite() {
        return 0.0;
    }
    let turns = (a / TAU) as i64;
    a -= (turns as f64) * TAU;
    while a < 0.0 {
        a += TAU;
    }
    while a >= TAU {
        a -= TAU;
    }
    a
}

#[inline]
pub fn sincos64(x: f64) -> (f64, f64) {
    let mut z = wrap_tau(x);
    if z > PI {
        z -= TAU;
    }
    let neg_cos = if z > 0.5 * PI {
        z = PI - z;
        true
    } else if z < -0.5 * PI {
        z = -PI - z;
        true
    } else {
        false
    };
    let z2 = z * z;
    let s = z
        * (1.0
            - z2 * (1.0 / 6.0
                - z2 * (1.0 / 120.0
                    - z2 * (1.0 / 5040.0
                        - z2 * (1.0 / 362_880.0
                            - z2 * (1.0 / 39_916_800.0 - z2 / 6_227_020_800.0))))));
    let mut c = 1.0
        - z2 * (0.5
            - z2 * (1.0 / 24.0
                - z2 * (1.0 / 720.0
                    - z2 * (1.0 / 40_320.0
                        - z2 * (1.0 / 3_628_800.0 - z2 / 479_001_600.0)))));
    if neg_cos {
        c = -c;
    }
    (s, c)
}

#[inline]
pub fn sin64(x: f64) -> f64 {
    sincos64(x).0
}

#[inline]
pub fn cos64(x: f64) -> f64 {
    sincos64(x).1
}

#[inline]
pub fn exp64(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_sign_negative() { 0.0 } else { 1.0e150 };
    }
    let xc = clamp(x, -700.0, 700.0);
    const LN2: f64 = 0.693_147_180_559_945_309_42;
    const INV_LN2: f64 = 1.442_695_040_888_963_407_36;
    let kf = xc * INV_LN2;
    let k = if kf >= 0.0 {
        (kf + 0.5) as i64
    } else {
        (kf - 0.5) as i64
    };
    let r = xc - (k as f64) * LN2;
    // Degree-11 Horner Taylor on |r| <= ln(2)/2
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0
                    + r * (1.0 / 24.0
                        + r * (1.0 / 120.0
                            + r * (1.0 / 720.0
                                + r * (1.0 / 5040.0
                                    + r * (1.0 / 40_320.0
                                        + r * (1.0 / 362_880.0
                                            + r * (1.0 / 3_628_800.0
                                                + r / 39_916_800.0))))))))));
    // Exact power-of-two scaling via IEEE-754 exponent bits
    let exp_bits = ((k + 1023) as u64) << 52;
    p * f64::from_bits(exp_bits)
}

#[inline]
pub fn ln64(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return -700.0;
    }
    const LN2: f64 = 0.693_147_180_559_945_309_42;
    let bits = x.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
    if m > 1.414_213_562_373_095_1 {
        m *= 0.5;
        e += 1;
    }
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let poly = 2.0
        * y
        * (1.0
            + y2 * (1.0 / 3.0
                + y2 * (1.0 / 5.0
                    + y2 * (1.0 / 7.0
                        + y2 * (1.0 / 9.0
                            + y2 * (1.0 / 11.0
                                + y2 * (1.0 / 13.0 + y2 * (1.0 / 15.0 + y2 / 17.0))))))));
    (e as f64) * LN2 + poly
}

#[inline]
pub fn tanh64(x: f64) -> f64 {
    if x > 20.0 {
        return 1.0;
    }
    if x < -20.0 {
        return -1.0;
    }
    let e2 = exp64(2.0 * x);
    (e2 - 1.0) / (e2 + 1.0)
}

#[derive(Clone, Copy, Debug, Default)]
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
        Self {
            re: self.re + o.re,
            im: self.im + o.im,
        }
    }

    #[inline]
    pub fn sub(self, o: Self) -> Self {
        Self {
            re: self.re - o.re,
            im: self.im - o.im,
        }
    }

    #[inline]
    pub fn mul(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }

    #[inline]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub fn abs(self) -> f64 {
        sqrt64(self.norm_sq())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CMat2 {
    pub m: [[C64; 2]; 2],
}

impl CMat2 {
    pub const IDENTITY: Self = Self {
        m: [[C64::ONE, C64::ZERO], [C64::ZERO, C64::ONE]],
    };

    pub const ZERO: Self = Self {
        m: [[C64::ZERO, C64::ZERO], [C64::ZERO, C64::ZERO]],
    };

    pub const MAX_MIXED: Self = Self {
        m: [
            [C64::new(0.5, 0.0), C64::ZERO],
            [C64::ZERO, C64::new(0.5, 0.0)],
        ],
    };

    #[inline]
    pub fn mul(&self, rhs: &Self) -> Self {
        let mut out = Self::ZERO;
        for i in 0..2 {
            for j in 0..2 {
                out.m[i][j] = self.m[i][0]
                    .mul(rhs.m[0][j])
                    .add(self.m[i][1].mul(rhs.m[1][j]));
            }
        }
        out
    }

    #[inline]
    pub fn dagger(&self) -> Self {
        Self {
            m: [
                [self.m[0][0].conj(), self.m[1][0].conj()],
                [self.m[0][1].conj(), self.m[1][1].conj()],
            ],
        }
    }

    #[inline]
    pub fn add(&self, rhs: &Self) -> Self {
        Self {
            m: [
                [
                    self.m[0][0].add(rhs.m[0][0]),
                    self.m[0][1].add(rhs.m[0][1]),
                ],
                [
                    self.m[1][0].add(rhs.m[1][0]),
                    self.m[1][1].add(rhs.m[1][1]),
                ],
            ],
        }
    }

    #[inline]
    pub fn trace_re(&self) -> f64 {
        self.m[0][0].re + self.m[1][1].re
    }

    #[inline]
    pub fn herm_err(&self) -> f64 {
        let e0 = fabs(self.m[0][0].im);
        let e1 = fabs(self.m[1][1].im);
        let e2 = fabs(self.m[0][1].re - self.m[1][0].re);
        let e3 = fabs(self.m[0][1].im + self.m[1][0].im);
        e0.max(e1).max(e2).max(e3)
    }

    #[inline]
    pub fn min_eig(&self) -> f64 {
        let tr = self.m[0][0].re + self.m[1][1].re;
        let diff = self.m[0][0].re - self.m[1][1].re;
        let disc = sqrt64(diff * diff + 4.0 * self.m[0][1].norm_sq());
        0.5 * (tr - disc)
    }

    #[inline]
    pub fn coherence_l1(&self) -> f64 {
        2.0 * self.m[0][1].abs()
    }

    #[inline]
    pub fn su2_from_bloch(nx: f64, ny: f64, nz: f64, theta: f64) -> Self {
        let n_norm = sqrt64(nx * nx + ny * ny + nz * nz);
        if n_norm < 1.0e-15 {
            return Self::IDENTITY;
        }
        let ux = nx / n_norm;
        let uy = ny / n_norm;
        let uz = nz / n_norm;
        let (s, c) = sincos64(theta);
        // exp(-i * theta * (u . sigma)) = cos(theta) I - i sin(theta) (ux X + uy Y + uz Z)
        Self {
            m: [
                [C64::new(c, -s * uz), C64::new(-s * uy, -s * ux)],
                [C64::new(s * uy, -s * ux), C64::new(c, s * uz)],
            ],
        }
    }

    #[inline]
    pub fn enforce_hermitian_trace1(&mut self) -> (f64, f64, f64) {
        let tr_raw = self.trace_re();
        let tr_err = fabs(tr_raw - 1.0);
        let p00 = self.m[0][0].re.max(0.0);
        let p11 = self.m[1][1].re.max(0.0);
        let sum = (p00 + p11).max(1.0e-18);
        let d0 = p00 / sum;
        let d1 = p11 / sum;
        let mut c_re = 0.5 * (self.m[0][1].re + self.m[1][0].re) / sum;
        let mut c_im = 0.5 * (self.m[0][1].im - self.m[1][0].im) / sum;
        let max_off = sqrt64((d0 * d1).max(0.0));
        let off = sqrt64(c_re * c_re + c_im * c_im);
        if off > max_off && off > 1.0e-18 {
            let s = max_off / off;
            c_re *= s;
            c_im *= s;
        }
        self.m[0][0] = C64::new(d0, 0.0);
        self.m[1][1] = C64::new(d1, 0.0);
        self.m[0][1] = C64::new(c_re, c_im);
        self.m[1][0] = C64::new(c_re, -c_im);
        (tr_err, self.herm_err(), self.min_eig())
    }
}
