//! Two-body propagation via universal anomaly (Curtis 2014, ch. 3).
//!
//! Mirrors the JAX implementation in `adam_core.dynamics.{stumpff,chi,lagrange,propagation}`.
//! All kernels are generic over `T: Scalar` so the same bodies evaluate both f64
//! values and `Dual<6>` Jacobians for covariance propagation.

use adam_core_rs_autodiff::{Dual, Scalar};
use rayon::prelude::*;

pub type StumpffCoeffs<T> = [T; 6];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChiConvergenceStatus {
    Converged,
    ZeroDerivative,
    MaxIterations,
}

/// Diagnostics for one universal-anomaly solve.
///
/// On the strongly hyperbolic safeguarded path, `iterations` counts root-solve
/// evaluations after bracketing; it excludes bracket expansion and up to three
/// generic Newton polishes used to install `Dual` derivatives. The requested
/// `tol` is a relative step bound, `tol * (1 + |chi|)`, on this path. A solve
/// may also converge at the f64 residual-noise floor or when its sign-changing
/// bracket reaches representable width. In rare near-rectilinear/impact
/// geometries, cancellation in the f64 formulation can make that floor much
/// larger than input sensitivity; `Converged` then means the implemented
/// equation cannot make representable progress, not a universal state-error
/// guarantee. Legacy conics retain their historical iteration and
/// absolute-tolerance semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChiConvergence {
    pub iterations: usize,
    pub status: ChiConvergenceStatus,
}

/// First six Stumpff functions c0..c5 evaluated at `psi` (= alpha * chi^2).
/// Danby (1992), Equations 6.9.14–6.9.16.
///
/// Numerical note: the closed-form `(1 - c0)/psi` expressions for c2..c5
/// suffer catastrophic cancellation when `|psi|` is small — both numerator
/// and denominator vanish at the same rate, and under `Dual<6>` the
/// tangent components can blow up to NaN through this degeneracy (seen
/// in practice at specific chi values like dt=2516 d for a 49-AU
/// semi-major axis orbit). For `|psi| < 1.0` we fall back to a 6-term
/// Taylor expansion in `psi`, which is numerically stable and trivially
/// Dual-compatible (polynomial in psi).
pub fn calc_stumpff<T: Scalar>(psi: T) -> StumpffCoeffs<T> {
    let psi_re = psi.re();
    // Taylor threshold: `|psi| < 1e-4`. Below this the closed-form
    // `(1 − cos(sqrt(psi)))/psi` loses 4+ sig figs to cancellation and
    // can emit NaN through the `Dual<6>` tangent arithmetic. Above 1e-4
    // the closed form is stable; below it the 5-6 term Taylor is
    // accurate to ~1e-24 and cheap. Catches the narrow dt band where
    // calc_chi's Newton iteration converges to a tiny |psi| value.
    if psi_re.abs() < 1e-4 {
        // Taylor series in psi. Each c_k = sum_{m>=0} (-psi)^m / (2m + k)!
        //   c0 = 1 − psi/2 + psi²/24 − psi³/720 + psi⁴/40320 − psi⁵/3628800 + ...
        //   c1 = 1 − psi/6 + psi²/120 − psi³/5040 + psi⁴/362880 − ...
        //   c2 = 1/2 − psi/24 + psi²/720 − psi³/40320 + ...
        //   c3 = 1/6 − psi/120 + psi²/5040 − psi³/362880 + ...
        //   c4 = 1/24 − psi/720 + psi²/40320 − psi³/3628800 + ...
        //   c5 = 1/120 − psi/5040 + psi²/362880 − ...
        // Horner-style accumulation for each. 6 terms gives ~1e-15
        // relative accuracy at |psi|=1, far tighter than the closed-form
        // stability crossover (~1e-8).
        let two = T::from_f64(2.0);
        let six = T::from_f64(6.0);
        let twenty_four = T::from_f64(24.0);
        let one_twenty = T::from_f64(120.0);
        let seven_twenty = T::from_f64(720.0);
        let five_forty = T::from_f64(5040.0);
        let forty_k = T::from_f64(40320.0);
        let three_sixty_k = T::from_f64(362880.0);
        let three_six_two_eight_k = T::from_f64(3628800.0);
        let one = T::from_f64(1.0);
        let one_half = T::from_f64(0.5);
        let one_sixth = T::from_f64(1.0 / 6.0);
        let one_twentyfour = T::from_f64(1.0 / 24.0);
        let one_oneeighty = T::from_f64(1.0 / 120.0);
        // Polynomials in psi — each truncation below 1e-16 relative error
        // at |psi| = 1; higher-order safe for Dual arithmetic.
        let psi2 = psi * psi;
        let psi3 = psi2 * psi;
        let psi4 = psi2 * psi2;
        let psi5 = psi4 * psi;
        let c0 = one - psi / two + psi2 / twenty_four - psi3 / seven_twenty + psi4 / forty_k
            - psi5 / three_six_two_eight_k;
        let c1 = one - psi / six + psi2 / one_twenty - psi3 / five_forty + psi4 / three_sixty_k;
        let c2 = one_half - psi / twenty_four + psi2 / seven_twenty - psi3 / forty_k
            + psi4 / three_six_two_eight_k;
        let c3 = one_sixth - psi / one_twenty + psi2 / five_forty - psi3 / three_sixty_k;
        let c4 =
            one_twentyfour - psi / seven_twenty + psi2 / forty_k - psi3 / three_six_two_eight_k;
        let c5 = one_oneeighty - psi / five_forty + psi2 / three_sixty_k;
        return [c0, c1, c2, c3, c4, c5];
    }
    if psi_re > 0.0 {
        let sqrt_psi = psi.sqrt();
        let c0 = sqrt_psi.cos();
        let c1 = sqrt_psi.sin() / sqrt_psi;
        let c2 = (T::from_f64(1.0) - c0) / psi;
        let c3 = (T::from_f64(1.0) - c1) / psi;
        let c4 = (T::from_f64(0.5) - c2) / psi;
        let c5 = (T::from_f64(1.0 / 6.0) - c3) / psi;
        [c0, c1, c2, c3, c4, c5]
    } else {
        let sqrt_npsi = (-psi).sqrt();
        let c0 = sqrt_npsi.cosh();
        let c1 = sqrt_npsi.sinh() / sqrt_npsi;
        let c2 = (T::from_f64(1.0) - c0) / psi;
        let c3 = (T::from_f64(1.0) - c1) / psi;
        let c4 = (T::from_f64(0.5) - c2) / psi;
        let c5 = (T::from_f64(1.0 / 6.0) - c3) / psi;
        [c0, c1, c2, c3, c4, c5]
    }
}

/// Newton-Raphson solver for the universal anomaly chi and its six Stumpff
/// companions. Curtis (2014), Equations 3.48, 3.50, 3.65, 3.66.
///
/// Convergence is tested on the value part of `ratio`; `Dual` tangents ride
/// through the final update so the result carries correct derivatives.
///
/// HISTORICAL NOTE: an earlier revision (2026-04-22) replaced plain Newton
/// with Laguerre's method (n=5) to tame "chaotic" Newton iterations seen
/// on a narrow elliptic regime where the f64 path needed ~60 thrash
/// iterations before settling, and `Dual<N>` tangents amplified through
/// the thrash to NaN. Laguerre with its `max(|denom|)` selection rule
/// fixed that case but introduced a NEW failure: for the universal-Kepler
/// equation in the far-from-root regime, the discriminant is dominated
/// by the curvature term `f·f''` rather than `f'²`. The "max |denom|"
/// rule then picks the branch in which the step is in the WRONG
/// direction (away from the root), causing the iteration to stall.
/// Concretely: the e≈1.2 hyperbolic Oumuamua orbit propagated forward
/// then back by 10000 d would diverge to ~1e+20 AU under Laguerre while
/// JAX's plain Newton converged to bit-parity in ~120 iterations.
///
/// The fix here is to mirror JAX exactly — plain Newton — so we are
/// always at parity with the legacy reference even on chaotic basins.
/// `Dual<N>` tangent values match JAX's `jacfwd` element-for-element on
/// those cases, including their imperfect (but finite) values.
pub fn calc_chi<T: Scalar>(
    r: [T; 3],
    v: [T; 3],
    dt: T,
    mu: T,
    max_iter: usize,
    tol: f64,
) -> (T, StumpffCoeffs<T>) {
    let consts = OrbitConstants::new(r, v, mu);
    let chi_init = consts.default_chi_init(dt);
    calc_chi_with_init(&consts, dt, chi_init, max_iter, tol)
}

/// Per-orbit constants reused by the chi solver and Lagrange coefficient
/// computation. Computed ONCE per orbit; passed by reference into
/// `calc_chi_with_init` and `lagrange_from_chi` so callers iterating one
/// orbit across many dt values (typical OD finite-difference Jacobian)
/// don't repeat the setup cost.
#[derive(Clone, Copy)]
pub struct OrbitConstants<T: Scalar> {
    pub r_mag: T,
    pub rv: T,
    pub sqrt_mu: T,
    pub alpha: T,
    pub r: [T; 3],
    pub v: [T; 3],
}

impl<T: Scalar> OrbitConstants<T> {
    pub fn new(r: [T; 3], v: [T; 3], mu: T) -> Self {
        let r_mag = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
        let v_mag = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let rv = (r[0] * v[0] + r[1] * v[1] + r[2] * v[2]) / r_mag;
        let sqrt_mu = mu.sqrt();
        let alpha = -(v_mag * v_mag) / mu + T::from_f64(2.0) / r_mag;
        Self {
            r_mag,
            rv,
            sqrt_mu,
            alpha,
            r,
            v,
        }
    }

    /// Historical initial chi guess: `sqrt(μ) · |α| · dt`.
    ///
    /// Strongly hyperbolic solves are safeguarded downstream, so this value
    /// is only a performance hint and can no longer send the solver into an
    /// overflowing Stumpff evaluation.
    pub fn default_chi_init(&self, dt: T) -> T {
        self.sqrt_mu * self.alpha.abs() * dt
    }

    /// Continue a converged universal anomaly to a nearby epoch.
    ///
    /// For strongly hyperbolic rows, implicit differentiation of the
    /// universal Kepler equation gives `dχ/dt = sqrt(μ) / r(t)`. This exact
    /// first-order step avoids the same overflow as the historical seed.
    /// Other conics retain their historical warm start bit-for-bit; their
    /// solver is unchanged and broad parity fixtures depend on that path.
    pub fn chi_warm_start(&self, prev_chi: T, dt_delta: T, prev_radius: T) -> T {
        if self.alpha.re() * self.r_mag.re() < -1.0e-3 {
            prev_chi + self.sqrt_mu * dt_delta / prev_radius
        } else {
            prev_chi + self.sqrt_mu * self.alpha.abs() * dt_delta
        }
    }
}

fn calc_stumpff_c2_c3<T: Scalar>(psi: T) -> (T, T) {
    let psi_re = psi.re();
    if psi_re.abs() < 1e-4 {
        let psi2 = psi * psi;
        let psi3 = psi2 * psi;
        let psi4 = psi2 * psi2;
        let c2 = T::from_f64(0.5) - psi / T::from_f64(24.0) + psi2 / T::from_f64(720.0)
            - psi3 / T::from_f64(40320.0)
            + psi4 / T::from_f64(3628800.0);
        let c3 = T::from_f64(1.0 / 6.0) - psi / T::from_f64(120.0) + psi2 / T::from_f64(5040.0)
            - psi3 / T::from_f64(362880.0);
        return (c2, c3);
    }
    if psi_re > 0.0 {
        let sqrt_psi = psi.sqrt();
        let c0 = sqrt_psi.cos();
        let c1 = sqrt_psi.sin() / sqrt_psi;
        ((T::from_f64(1.0) - c0) / psi, (T::from_f64(1.0) - c1) / psi)
    } else {
        let sqrt_npsi = (-psi).sqrt();
        let c0 = sqrt_npsi.cosh();
        let c1 = sqrt_npsi.sinh() / sqrt_npsi;
        ((T::from_f64(1.0) - c0) / psi, (T::from_f64(1.0) - c1) / psi)
    }
}

#[inline]
fn universal_kepler_c2_c3<T: Scalar>(consts: &OrbitConstants<T>, dt: T, chi: T) -> (T, T, T, T) {
    let chi2 = chi * chi;
    let chi3 = chi2 * chi;
    let psi = consts.alpha * chi2;
    let (c2, c3) = calc_stumpff_c2_c3::<T>(psi);
    let one = T::from_f64(1.0);
    let f = consts.r_mag * consts.rv / consts.sqrt_mu * chi2 * c2
        + (one - consts.alpha * consts.r_mag) * chi3 * c3
        + consts.r_mag * chi
        - consts.sqrt_mu * dt;
    let fp = consts.r_mag * consts.rv / consts.sqrt_mu * chi * (one - consts.alpha * chi2 * c3)
        + (one - consts.alpha * consts.r_mag) * chi2 * c2
        + consts.r_mag;
    (f, fp, c2, c3)
}

#[inline]
fn universal_kepler_f64(
    r_mag: f64,
    rv: f64,
    sqrt_mu: f64,
    alpha: f64,
    dt: f64,
    chi: f64,
) -> (f64, f64, f64) {
    let chi2 = chi * chi;
    let chi3 = chi2 * chi;
    let psi = alpha * chi2;
    let (c2, c3) = calc_stumpff_c2_c3::<f64>(psi);
    let t1 = r_mag * rv / sqrt_mu * chi2 * c2;
    let t2 = (1.0 - alpha * r_mag) * chi3 * c3;
    let t3 = r_mag * chi;
    let target = sqrt_mu * dt;
    let f = t1 + t2 + t3 - target;
    let fp = r_mag * rv / sqrt_mu * chi * (1.0 - alpha * chi2 * c3)
        + (1.0 - alpha * r_mag) * chi2 * c2
        + r_mag;
    let scale = t1.abs() + t2.abs() + t3.abs() + target.abs();
    (f, fp, scale)
}

/// Locate the unique strongly-hyperbolic universal-anomaly root in f64.
///
/// The universal Kepler function is monotone (`F'(chi) = r > 0`) and its
/// root has the sign of `dt`.  A doubling search therefore provides a strict
/// bracket. Newton steps are accepted only while they remain in the bracket;
/// while the residual is still more than eight times the target, if two
/// accepted steps fail to halve that bracket, the next step is bisection. This
/// progress rule preserves fast local Newton convergence while preventing its
/// O(anomaly) exponential-side crawl.
/// Locating the root in f64 is intentional: bisection branch history has no
/// meaningful derivative. Generic callers install the implicit derivative
/// with a Newton polish after this function returns.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn solve_hyperbolic_chi_f64(
    r_mag: f64,
    rv: f64,
    sqrt_mu: f64,
    alpha: f64,
    dt: f64,
    chi_hint: f64,
    max_iter: usize,
    tol: f64,
) -> (f64, ChiConvergence) {
    if dt == 0.0 {
        return (
            0.0,
            ChiConvergence {
                iterations: 0,
                status: ChiConvergenceStatus::Converged,
            },
        );
    }
    if !(r_mag.is_finite()
        && r_mag > 0.0
        && rv.is_finite()
        && sqrt_mu.is_finite()
        && sqrt_mu > 0.0
        && alpha.is_finite()
        && alpha < 0.0
        && dt.is_finite())
    {
        return (
            f64::NAN,
            ChiConvergence {
                iterations: 0,
                status: ChiConvergenceStatus::MaxIterations,
            },
        );
    }

    let dt_sign = dt.signum();
    let target = sqrt_mu * dt;
    // A finite, non-zero dt can underflow when scaled by sqrt(mu). The
    // representable universal-Kepler equation is then exactly the identity.
    if target == 0.0 {
        return (
            0.0,
            ChiConvergence {
                iterations: 0,
                status: ChiConvergenceStatus::Converged,
            },
        );
    }
    let beta = (-alpha).sqrt();
    // Start from the smallest positive, dimensionally valid estimate.  The
    // ballistic estimate is the exact Newton step from chi=0; a safe caller
    // hint and Vallado's long-arc logarithmic estimate can only reduce the
    // amount of bracket expansion.  None of these guesses owns convergence.
    let mut seed_mag = (target / r_mag).abs();
    let hint_arg = beta * chi_hint.abs();
    if chi_hint.is_finite()
        && chi_hint * dt_sign > 0.0
        && hint_arg <= 50.0
        && chi_hint.abs() < seed_mag
    {
        seed_mag = chi_hint.abs();
    }
    let semimajor_scale = (-1.0 / alpha).sqrt();
    let numerator = -2.0 * sqrt_mu * sqrt_mu * alpha * dt;
    let denominator = r_mag * rv + dt_sign * sqrt_mu * semimajor_scale * (1.0 - r_mag * alpha);
    let argument = numerator / denominator;
    if argument.is_finite() && argument > 1.0 {
        let vallado_mag = semimajor_scale * argument.ln();
        if vallado_mag.is_finite() && vallado_mag > 0.0 && vallado_mag < seed_mag {
            seed_mag = vallado_mag;
        }
    }
    if !(seed_mag.is_finite() && seed_mag > 0.0) {
        seed_mag = chi_hint.abs();
    }
    if !(seed_mag.is_finite() && seed_mag > 0.0) {
        return (
            f64::NAN,
            ChiConvergence {
                iterations: 0,
                status: ChiConvergenceStatus::MaxIterations,
            },
        );
    }

    // cosh overflows near 710.  A root for representable dt lies far inside
    // this 600-wide dimensionless hyperbolic-anomaly bound; reaching it is a
    // loud solver failure rather than permission to evaluate an infinity.
    let cap = 600.0 / beta;
    let mut outer_mag = seed_mag.min(cap);
    let mut outer = dt_sign * outer_mag;
    let mut bracketed = false;
    for _ in 0..256 {
        let (f_outer, _, _) = universal_kepler_f64(r_mag, rv, sqrt_mu, alpha, dt, outer);
        if !f_outer.is_finite() {
            break;
        }
        if f_outer * dt_sign >= 0.0 {
            bracketed = true;
            break;
        }
        if outer_mag >= cap {
            break;
        }
        outer_mag = (2.0 * outer_mag).min(cap);
        outer = dt_sign * outer_mag;
    }
    if !bracketed {
        return (
            outer,
            ChiConvergence {
                iterations: 0,
                status: ChiConvergenceStatus::MaxIterations,
            },
        );
    }

    let (mut lo, mut hi) = if dt_sign > 0.0 {
        (0.0, outer)
    } else {
        (outer, 0.0)
    };
    // A continuation hint may cross dt=0 or become unusable across a long
    // gap. Fall back first to the historical cold hint when it is safely
    // inside the finite bracket, then to the finite bracket midpoint.
    let cold_hint = sqrt_mu * alpha.abs() * dt;
    let mut chi = if chi_hint.is_finite()
        && chi_hint * dt_sign > 0.0
        && hint_arg <= 50.0
        && chi_hint >= lo
        && chi_hint <= hi
    {
        chi_hint
    } else if cold_hint.is_finite()
        && cold_hint * dt_sign > 0.0
        && cold_hint >= lo
        && cold_hint <= hi
    {
        cold_hint
    } else {
        0.5 * (lo + hi)
    };
    let mut progress_width = hi - lo;
    let mut newton_steps_without_halving = 0_usize;
    for iteration in 0..=max_iter {
        let (f, fp, scale) = universal_kepler_f64(r_mag, rv, sqrt_mu, alpha, dt, chi);
        let iterations = iteration.saturating_add(1);
        if !f.is_finite() {
            return (
                chi,
                ChiConvergence {
                    iterations,
                    status: ChiConvergenceStatus::MaxIterations,
                },
            );
        }
        let step_scale = tol * (1.0 + chi.abs());
        // Summed universal-Kepler terms can cancel by many orders of
        // magnitude.  Below this evaluation-noise floor, another Newton or
        // bisection step only bounces between adjacent floats.
        let residual_floor = 64.0 * f64::EPSILON * scale;
        if f.abs() <= residual_floor || (fp.is_finite() && fp > 0.0 && (f / fp).abs() <= step_scale)
        {
            return (
                chi,
                ChiConvergence {
                    iterations,
                    status: ChiConvergenceStatus::Converged,
                },
            );
        }

        if f > 0.0 {
            hi = chi;
        } else {
            lo = chi;
        }
        let bracket_width = hi - lo;
        if bracket_width <= 0.5 * progress_width {
            progress_width = bracket_width;
            newton_steps_without_halving = 0;
        }
        // In the exponential crawl, |F| is many times the finite target while
        // Newton advances by only O(1) in beta*chi. Use that residual ratio
        // directly: warm hints are accepted through beta*|chi|=50, so an
        // anomaly threshold would leave the lower part of that window able to
        // crawl. Near the root, |F| is small enough that local Newton
        // convergence is not penalized merely because the global bracket is
        // wide.
        let on_exponential_tail = f.abs() > 8.0 * target.abs();
        // A sign-changing bracket this narrow has isolated the root to the
        // representable precision of chi even when cancellation prevents F
        // itself from reaching the residual floor.
        if bracket_width <= 4.0 * f64::EPSILON * (1.0 + chi.abs()) {
            return (
                chi,
                ChiConvergence {
                    iterations,
                    status: ChiConvergenceStatus::Converged,
                },
            );
        }
        let midpoint = 0.5 * (lo + hi);
        let mut next = midpoint;
        if fp.is_finite() && fp > 0.0 {
            let newton_step = f / fp;
            let newton = chi - newton_step;
            if newton.is_finite()
                && newton > lo
                && newton < hi
                && (!on_exponential_tail || newton_steps_without_halving < 2)
            {
                next = newton;
                if on_exponential_tail {
                    newton_steps_without_halving += 1;
                } else {
                    newton_steps_without_halving = 0;
                }
            } else {
                newton_steps_without_halving = 0;
            }
        } else {
            newton_steps_without_halving = 0;
        }
        chi = next;
    }

    (
        chi,
        ChiConvergence {
            iterations: max_iter.saturating_add(1),
            status: ChiConvergenceStatus::MaxIterations,
        },
    )
}

/// Newton-Raphson chi solver with a caller-supplied initial guess. The
/// orbit-only constants are passed in via `consts` so they are NOT
/// recomputed per call — the win for OD inner loops where one orbit is
/// propagated to many dts.
pub fn calc_chi_with_init<T: Scalar>(
    consts: &OrbitConstants<T>,
    dt: T,
    chi_init: T,
    max_iter: usize,
    tol: f64,
) -> (T, StumpffCoeffs<T>) {
    if consts.alpha.re() * consts.r_mag.re() < -1.0e-3 {
        let (chi, _c2, _c3, _convergence) =
            calc_chi_c2_c3_with_init_diagnostics(consts, dt, chi_init, max_iter, tol);
        let stumpff = calc_stumpff(consts.alpha * chi * chi);
        return (chi, stumpff);
    }

    let r_mag = consts.r_mag;
    let rv = consts.rv;
    let sqrt_mu = consts.sqrt_mu;
    let alpha = consts.alpha;
    let mut chi = chi_init;

    let mut stumpff = [T::from_f64(0.0); 6];
    let one = T::from_f64(1.0);

    for _ in 0..=max_iter {
        let chi2 = chi * chi;
        let chi3 = chi2 * chi;
        let psi = alpha * chi2;
        stumpff = calc_stumpff::<T>(psi);
        let c2 = stumpff[2];
        let c3 = stumpff[3];

        let f_val =
            r_mag * rv / sqrt_mu * chi2 * c2 + (one - alpha * r_mag) * chi3 * c3 + r_mag * chi
                - sqrt_mu * dt;
        let f_prime = r_mag * rv / sqrt_mu * chi * (one - alpha * chi2 * c3)
            + (one - alpha * r_mag) * chi2 * c2
            + r_mag;

        if f_prime.re() == 0.0 {
            break;
        }
        let ratio = f_val / f_prime;
        chi -= ratio;
        if ratio.re().abs() <= tol {
            break;
        }
    }

    (chi, stumpff)
}

#[cold]
#[inline(never)]
fn calc_hyperbolic_chi_c2_c3_with_init_diagnostics<T: Scalar>(
    consts: &OrbitConstants<T>,
    dt: T,
    chi_init: T,
    max_iter: usize,
    tol: f64,
) -> (T, T, T, ChiConvergence) {
    let (chi_value, mut convergence) = solve_hyperbolic_chi_f64(
        consts.r_mag.re(),
        consts.rv.re(),
        consts.sqrt_mu.re(),
        consts.alpha.re(),
        dt.re(),
        chi_init.re(),
        max_iter,
        tol,
    );
    let mut chi = T::from_f64(chi_value);
    if convergence.status == ChiConvergenceStatus::Converged {
        // Bisection choices are intentionally made in f64. Newton polishing
        // in T installs the implicit-function derivatives of the converged
        // root for Dual covariance propagation. Value-only f64 callers may
        // repeat one final evaluation; keeping this generic preserves the
        // exact covariance path without runtime fallback or specialization.
        for _ in 0..3 {
            let (f, fp, _, _) = universal_kepler_c2_c3(consts, dt, chi);
            if !(fp.re().is_finite() && fp.re() > 0.0) {
                convergence.status = ChiConvergenceStatus::ZeroDerivative;
                break;
            }
            let step = f / fp;
            if !(step.re().is_finite() && step.re().abs() <= 0.5 * (1.0 + chi_value.abs())) {
                convergence.status = ChiConvergenceStatus::MaxIterations;
                break;
            }
            chi -= step;
            if step.re().abs()
                <= tol * (1.0 + chi.re().abs()) + 8.0 * f64::EPSILON * (1.0 + chi.re().abs())
            {
                break;
            }
        }
    }
    let (_, _, c2, c3) = universal_kepler_c2_c3(consts, dt, chi);
    (chi, c2, c3, convergence)
}

#[inline(always)]
fn calc_chi_c2_c3_with_init_diagnostics<T: Scalar>(
    consts: &OrbitConstants<T>,
    dt: T,
    chi_init: T,
    max_iter: usize,
    tol: f64,
) -> (T, T, T, ChiConvergence) {
    if consts.alpha.re() * consts.r_mag.re() < -1.0e-3 {
        return calc_hyperbolic_chi_c2_c3_with_init_diagnostics(
            consts, dt, chi_init, max_iter, tol,
        );
    }

    let r_mag = consts.r_mag;
    let rv = consts.rv;
    let sqrt_mu = consts.sqrt_mu;
    let alpha = consts.alpha;
    let mut chi = chi_init;
    let one = T::from_f64(1.0);
    let mut c2 = T::from_f64(0.0);
    let mut c3 = T::from_f64(0.0);

    for iteration in 0..=max_iter {
        let chi2 = chi * chi;
        let chi3 = chi2 * chi;
        let psi = alpha * chi2;
        (c2, c3) = calc_stumpff_c2_c3::<T>(psi);

        let f_val =
            r_mag * rv / sqrt_mu * chi2 * c2 + (one - alpha * r_mag) * chi3 * c3 + r_mag * chi
                - sqrt_mu * dt;
        let f_prime = r_mag * rv / sqrt_mu * chi * (one - alpha * chi2 * c3)
            + (one - alpha * r_mag) * chi2 * c2
            + r_mag;

        if f_prime.re() == 0.0 {
            return (
                chi,
                c2,
                c3,
                ChiConvergence {
                    iterations: iteration,
                    status: ChiConvergenceStatus::ZeroDerivative,
                },
            );
        }
        let ratio = f_val / f_prime;
        chi -= ratio;
        let iterations = iteration.saturating_add(1);
        if ratio.re().abs() <= tol {
            return (
                chi,
                c2,
                c3,
                ChiConvergence {
                    iterations,
                    status: ChiConvergenceStatus::Converged,
                },
            );
        }
    }

    (
        chi,
        c2,
        c3,
        ChiConvergence {
            iterations: max_iter.saturating_add(1),
            status: ChiConvergenceStatus::MaxIterations,
        },
    )
}

/// Lagrange f, g, f_dot, g_dot coefficients for propagating (r, v) by `dt`.
/// Curtis (2014), Equations 3.69a-d.
pub fn calc_lagrange_coefficients<T: Scalar>(
    r: [T; 3],
    v: [T; 3],
    dt: T,
    mu: T,
    max_iter: usize,
    tol: f64,
) -> ([T; 4], StumpffCoeffs<T>, T) {
    let sqrt_mu = mu.sqrt();
    let (chi, stumpff) = calc_chi::<T>(r, v, dt, mu, max_iter, tol);
    let c2 = stumpff[2];
    let c3 = stumpff[3];
    let chi2 = chi * chi;
    let chi3 = chi2 * chi;

    let r_mag = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
    let v_mag = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let alpha = -(v_mag * v_mag) / mu + T::from_f64(2.0) / r_mag;

    let one = T::from_f64(1.0);
    let f = one - chi2 / r_mag * c2;
    let g = dt - chi3 / sqrt_mu * c3;

    let r_new = [
        f * r[0] + g * v[0],
        f * r[1] + g * v[1],
        f * r[2] + g * v[2],
    ];
    let r_new_mag = (r_new[0] * r_new[0] + r_new[1] * r_new[1] + r_new[2] * r_new[2]).sqrt();

    let f_dot = sqrt_mu / (r_mag * r_new_mag) * (alpha * chi3 * c3 - chi);
    let g_dot = one - chi2 / r_new_mag * c2;

    ([f, g, f_dot, g_dot], stumpff, chi)
}

pub fn apply_lagrange_coefficients<T: Scalar>(
    r: [T; 3],
    v: [T; 3],
    coeffs: [T; 4],
) -> ([T; 3], [T; 3]) {
    let (f, g, f_dot, g_dot) = (coeffs[0], coeffs[1], coeffs[2], coeffs[3]);
    (
        [
            f * r[0] + g * v[0],
            f * r[1] + g * v[1],
            f * r[2] + g * v[2],
        ],
        [
            f_dot * r[0] + g_dot * v[0],
            f_dot * r[1] + g_dot * v[1],
            f_dot * r[2] + g_dot * v[2],
        ],
    )
}

/// Propagate a single state using precomputed orbit constants and a caller-
/// supplied initial chi guess.
///
/// This is the hot-path form for callers that repeatedly propagate the same
/// orbit (light-time iteration, sorted arcs). It avoids recomputing orbit-only
/// constants inside every universal-Kepler solve.
pub fn propagate_2body_from_consts<T: Scalar>(
    consts: &OrbitConstants<T>,
    dt: T,
    chi_init: T,
    max_iter: usize,
    tol: f64,
) -> ([T; 6], T) {
    let (state, chi, _convergence) =
        propagate_2body_from_consts_with_diagnostics(consts, dt, chi_init, max_iter, tol);
    (state, chi)
}

#[inline(always)]
pub fn propagate_2body_from_consts_with_diagnostics<T: Scalar>(
    consts: &OrbitConstants<T>,
    dt: T,
    chi_init: T,
    max_iter: usize,
    tol: f64,
) -> ([T; 6], T, ChiConvergence) {
    let (chi, c2, c3, convergence) =
        calc_chi_c2_c3_with_init_diagnostics::<T>(consts, dt, chi_init, max_iter, tol);
    let chi2 = chi * chi;
    let chi3 = chi2 * chi;
    let one = T::from_f64(1.0);

    let f = one - chi2 / consts.r_mag * c2;
    let g = dt - chi3 / consts.sqrt_mu * c3;

    let r_new = [
        f * consts.r[0] + g * consts.v[0],
        f * consts.r[1] + g * consts.v[1],
        f * consts.r[2] + g * consts.v[2],
    ];
    let r_new_mag = (r_new[0] * r_new[0] + r_new[1] * r_new[1] + r_new[2] * r_new[2]).sqrt();

    let f_dot = consts.sqrt_mu / (consts.r_mag * r_new_mag) * (consts.alpha * chi3 * c3 - chi);
    let g_dot = one - chi2 / r_new_mag * c2;

    (
        [
            r_new[0],
            r_new[1],
            r_new[2],
            f_dot * consts.r[0] + g_dot * consts.v[0],
            f_dot * consts.r[1] + g_dot * consts.v[1],
            f_dot * consts.r[2] + g_dot * consts.v[2],
        ],
        chi,
        convergence,
    )
}

/// Propagate a single 6-element Cartesian state by `dt` under a point-mass
/// Kepler orbit with gravitational parameter `mu`.
pub fn propagate_2body_row<T: Scalar>(
    orbit: [T; 6],
    dt: T,
    mu: T,
    max_iter: usize,
    tol: f64,
) -> [T; 6] {
    let (propagated, _convergence) =
        propagate_2body_row_with_diagnostics::<T>(orbit, dt, mu, max_iter, tol);
    propagated
}

#[inline(always)]
pub fn propagate_2body_row_with_diagnostics<T: Scalar>(
    orbit: [T; 6],
    dt: T,
    mu: T,
    max_iter: usize,
    tol: f64,
) -> ([T; 6], ChiConvergence) {
    let r = [orbit[0], orbit[1], orbit[2]];
    let v = [orbit[3], orbit[4], orbit[5]];
    let consts = OrbitConstants::new(r, v, mu);
    let chi_init = consts.default_chi_init(dt);
    let (propagated, _chi, convergence) =
        propagate_2body_from_consts_with_diagnostics::<T>(&consts, dt, chi_init, max_iter, tol);
    (propagated, convergence)
}

/// Propagate a single orbit to many dt values.
///
/// The chi solver is warm-started from the previous dt's converged chi,
/// which (for sorted dts) drops Newton iterations from ~120 to ~5 per
/// step in typical OD inner-loop usage where one orbit is differenced
/// against many observation epochs.
///
/// Output preserves the original input order regardless of internal
/// processing order. Caller does NOT need to pre-sort `dts`.
pub fn propagate_2body_along_arc(
    orbit: [f64; 6],
    dts: &[f64],
    mu: f64,
    max_iter: usize,
    tol: f64,
) -> Vec<[f64; 6]> {
    let (states, _convergence) =
        propagate_2body_along_arc_with_diagnostics(orbit, dts, mu, max_iter, tol);
    states
}

pub fn propagate_2body_along_arc_with_diagnostics(
    orbit: [f64; 6],
    dts: &[f64],
    mu: f64,
    max_iter: usize,
    tol: f64,
) -> (Vec<[f64; 6]>, Vec<ChiConvergence>) {
    let n = dts.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let r = [orbit[0], orbit[1], orbit[2]];
    let v = [orbit[3], orbit[4], orbit[5]];
    let consts = OrbitConstants::new(r, v, mu);

    // Sort indices by signed dt (ascending) so adjacent calls share
    // monotonically-changing chi and warm-start is most accurate.
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&i, &j| dts[i].partial_cmp(&dts[j]).unwrap());

    let mut out = vec![[0.0_f64; 6]; n];
    let mut convergence = vec![
        ChiConvergence {
            iterations: 0,
            status: ChiConvergenceStatus::MaxIterations,
        };
        n
    ];
    let mut prev_dt = 0.0_f64;
    let mut prev_chi = 0.0_f64;
    let mut prev_radius = consts.r_mag;
    let mut have_prev = false;

    for &i in &idx {
        let dt = dts[i];
        let chi_init = if have_prev {
            consts.chi_warm_start(prev_chi, dt - prev_dt, prev_radius)
        } else {
            consts.default_chi_init(dt)
        };
        let (state, chi, row_convergence) =
            propagate_2body_from_consts_with_diagnostics(&consts, dt, chi_init, max_iter, tol);

        out[i] = state;
        convergence[i] = row_convergence;
        prev_dt = dt;
        prev_chi = chi;
        prev_radius = (state[0] * state[0] + state[1] * state[1] + state[2] * state[2]).sqrt();
        have_prev = true;
    }
    (out, convergence)
}

/// Batched arc propagation: N orbits, each propagated to K dts, with
/// rayon parallelism ACROSS orbits and serial warm-started chi
/// solving WITHIN each orbit.
///
/// Inputs:
///   * `orbits_flat`: shape `(N, 6)` row-major Cartesian states
///   * `dts_flat`: shape `(N, K)` row-major — each orbit's K dt values
///   * `mus`: shape `(N,)` per-orbit gravitational parameters
///
/// Output: `(N, K, 6)` row-major flattened to `Vec<f64>` of length
/// `N * K * 6`. Within each orbit's K rows, output is in the same
/// dt order as the input (arc internally sorts and unsorts).
pub fn propagate_2body_arc_batch_flat6(
    orbits_flat: &[f64],
    dts_flat: &[f64],
    mus: &[f64],
    k: usize,
    max_iter: usize,
    tol: f64,
) -> Vec<f64> {
    assert_eq!(orbits_flat.len() % 6, 0);
    let n = orbits_flat.len() / 6;
    assert_eq!(dts_flat.len(), n * k);
    assert_eq!(mus.len(), n);

    let mut out = vec![0.0_f64; n * k * 6];
    out.par_chunks_mut(k * 6)
        .zip(orbits_flat.par_chunks(6))
        .zip(dts_flat.par_chunks(k))
        .zip(mus.par_iter())
        .for_each(|(((out_chunk, orbit_row), dt_row), mu)| {
            let orbit: [f64; 6] = [
                orbit_row[0],
                orbit_row[1],
                orbit_row[2],
                orbit_row[3],
                orbit_row[4],
                orbit_row[5],
            ];
            let rows = propagate_2body_along_arc(orbit, dt_row, *mu, max_iter, tol);
            for (j, row) in rows.iter().enumerate() {
                out_chunk[j * 6..(j + 1) * 6].copy_from_slice(row);
            }
        });
    out
}

/// Batched row-wise propagation (rayon parallelism over rows).
pub fn propagate_2body_flat6(
    orbits_flat: &[f64],
    dts: &[f64],
    mus: &[f64],
    max_iter: usize,
    tol: f64,
) -> Vec<f64> {
    assert_eq!(
        orbits_flat.len() % 6,
        0,
        "orbits_flat length must be a multiple of 6",
    );
    let n = orbits_flat.len() / 6;
    assert_eq!(dts.len(), n, "dts length must match orbits rows");
    assert_eq!(mus.len(), n, "mus length must match orbits rows");

    let mut out = vec![0.0_f64; orbits_flat.len()];

    // Per-row Newton iteration on the universal-Kepler equation costs ~5 us;
    // Rayon spawn overhead is ~50 us, so a serial loop wins until n is well
    // above ~10. Use a 64-row serial threshold to cover the tiny-n lane.
    if n <= 64 || rayon::current_num_threads() == 1 {
        for i in 0..n {
            let base = i * 6;
            let orbit: [f64; 6] = [
                orbits_flat[base],
                orbits_flat[base + 1],
                orbits_flat[base + 2],
                orbits_flat[base + 3],
                orbits_flat[base + 4],
                orbits_flat[base + 5],
            ];
            let propagated = propagate_2body_row::<f64>(orbit, dts[i], mus[i], max_iter, tol);
            out[base..base + 6].copy_from_slice(&propagated);
        }
        return out;
    }

    out.par_chunks_mut(6)
        .zip(orbits_flat.par_chunks(6))
        .zip(dts.par_iter())
        .zip(mus.par_iter())
        .for_each(|(((out_row, in_row), dt), mu)| {
            let orbit: [f64; 6] = [
                in_row[0], in_row[1], in_row[2], in_row[3], in_row[4], in_row[5],
            ];
            let propagated = propagate_2body_row::<f64>(orbit, *dt, *mu, max_iter, tol);
            out_row.copy_from_slice(&propagated);
        });
    out
}

/// Propagate a single row and also emit the 6x6 Jacobian of the output state
/// with respect to the input Cartesian state (derivatives are zero w.r.t. dt
/// and mu, which are seeded as constants).
fn propagate_with_jacobian_row(
    orbit: [f64; 6],
    dt: f64,
    mu: f64,
    max_iter: usize,
    tol: f64,
) -> ([f64; 6], [[f64; 6]; 6]) {
    let (value, jac, _convergence) =
        propagate_with_jacobian_row_with_diagnostics(orbit, dt, mu, max_iter, tol);
    (value, jac)
}

fn propagate_with_jacobian_row_with_diagnostics(
    orbit: [f64; 6],
    dt: f64,
    mu: f64,
    max_iter: usize,
    tol: f64,
) -> ([f64; 6], [[f64; 6]; 6], ChiConvergence) {
    let rows_d: [Dual<6>; 6] = Dual::seed(orbit);
    let dt_d = Dual::constant(dt);
    let mu_d = Dual::constant(mu);
    let (out_d, convergence) =
        propagate_2body_row_with_diagnostics::<Dual<6>>(rows_d, dt_d, mu_d, max_iter, tol);
    let mut value = [0.0_f64; 6];
    let mut jac = [[0.0_f64; 6]; 6];
    for (i, row) in jac.iter_mut().enumerate() {
        value[i] = out_d[i].re;
        for (j, dst) in row.iter_mut().enumerate() {
            *dst = out_d[i].du[j];
        }
    }
    (value, jac, convergence)
}

/// Propagate a single row with covariance transport.
///
/// Evaluates the state and the 6x6 Jacobian via a single `Dual<6>` pass, then
/// applies `Sigma_out = J @ Sigma_in @ J^T`. NaN covariance payloads pass
/// through as an all-NaN covariance row while the state is still propagated.
pub fn propagate_2body_with_covariance_row(
    orbit: [f64; 6],
    covariance: &[f64; 36],
    dt: f64,
    mu: f64,
    max_iter: usize,
    tol: f64,
) -> ([f64; 6], [f64; 36]) {
    let (value, covariance_out, _convergence) =
        propagate_2body_with_covariance_row_with_diagnostics(
            orbit, covariance, dt, mu, max_iter, tol,
        );
    (value, covariance_out)
}

pub fn propagate_2body_with_covariance_row_with_diagnostics(
    orbit: [f64; 6],
    covariance: &[f64; 36],
    dt: f64,
    mu: f64,
    max_iter: usize,
    tol: f64,
) -> ([f64; 6], [f64; 36], ChiConvergence) {
    if dt == 0.0 {
        return (
            orbit,
            *covariance,
            ChiConvergence {
                iterations: 0,
                status: ChiConvergenceStatus::Converged,
            },
        );
    }
    let (value, jac, convergence) =
        propagate_with_jacobian_row_with_diagnostics(orbit, dt, mu, max_iter, tol);
    let mut covariance_out = [0.0_f64; 36];
    if covariance.iter().any(|value| value.is_nan()) {
        covariance_out.fill(f64::NAN);
        return (value, covariance_out, convergence);
    }

    let mut m = [[0.0_f64; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            let mut acc = 0.0;
            for k in 0..6 {
                acc += jac[i][k] * covariance[k * 6 + j];
            }
            m[i][j] = acc;
        }
    }
    for i in 0..6 {
        for j in 0..6 {
            let mut acc = 0.0;
            for k in 0..6 {
                acc += m[i][k] * jac[j][k];
            }
            covariance_out[i * 6 + j] = acc;
        }
    }
    (value, covariance_out, convergence)
}

/// Batched propagation with covariance transport. For each row, evaluates
/// the state and the 6x6 Jacobian via a single `Dual<6>` pass, then applies
/// `Sigma_out = J @ Sigma_in @ J^T`. NaN covariance rows pass NaN through.
pub fn propagate_2body_with_covariance_flat6(
    orbits_flat: &[f64],
    cov_flat: &[f64],
    dts: &[f64],
    mus: &[f64],
    max_iter: usize,
    tol: f64,
) -> (Vec<f64>, Vec<f64>) {
    assert_eq!(
        orbits_flat.len() % 6,
        0,
        "orbits_flat length must be a multiple of 6",
    );
    let n = orbits_flat.len() / 6;
    assert_eq!(dts.len(), n, "dts length must match orbits rows");
    assert_eq!(mus.len(), n, "mus length must match orbits rows");
    assert_eq!(cov_flat.len(), n * 36, "cov_flat length must be n*36");

    let mut out_states = vec![0.0_f64; orbits_flat.len()];
    let mut out_covs = vec![0.0_f64; cov_flat.len()];

    out_states
        .par_chunks_mut(6)
        .zip(out_covs.par_chunks_mut(36))
        .zip(orbits_flat.par_chunks(6))
        .zip(cov_flat.par_chunks(36))
        .zip(dts.par_iter())
        .zip(mus.par_iter())
        .for_each(|(((((state_out, cov_out), in_row), cov_in), dt), mu)| {
            let orbit: [f64; 6] = [
                in_row[0], in_row[1], in_row[2], in_row[3], in_row[4], in_row[5],
            ];
            let (value, jac) = propagate_with_jacobian_row(orbit, *dt, *mu, max_iter, tol);
            state_out.copy_from_slice(&value);

            let mut any_nan = false;
            for &x in cov_in.iter() {
                if x.is_nan() {
                    any_nan = true;
                    break;
                }
            }
            if any_nan {
                for x in cov_out.iter_mut() {
                    *x = f64::NAN;
                }
                return;
            }

            // Sigma_out = J @ Sigma_in @ J^T
            // Compute M = J @ Sigma_in (6x6), then Sigma_out = M @ J^T.
            let mut m = [[0.0_f64; 6]; 6];
            for i in 0..6 {
                for j in 0..6 {
                    let mut acc = 0.0;
                    for k in 0..6 {
                        acc += jac[i][k] * cov_in[k * 6 + j];
                    }
                    m[i][j] = acc;
                }
            }
            for i in 0..6 {
                for j in 0..6 {
                    let mut acc = 0.0;
                    for k in 0..6 {
                        acc += m[i][k] * jac[j][k];
                    }
                    cov_out[i * 6 + j] = acc;
                }
            }
        });

    (out_states, out_covs)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Heliocentric gravitational parameter in au^3/day^2 (Gaussian k^2).
    const MU_SUN: f64 = 2.95912208284120e-4;

    fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }

    fn norm(v: [f64; 3]) -> f64 {
        (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
    }

    #[test]
    fn propagate_zero_dt_returns_input() {
        let orbit = [1.0, 0.2, 0.1, 0.001, 0.015, 0.0005];
        let out = propagate_2body_row::<f64>(orbit, 0.0, MU_SUN, 100, 1e-14);
        for i in 0..6 {
            assert!(
                (out[i] - orbit[i]).abs() < 1e-12,
                "row {}: {} vs {}",
                i,
                out[i],
                orbit[i]
            );
        }
    }

    #[test]
    fn public_apply_lagrange_coefficients_matches_manual_formula() {
        let r = [1.0, 2.0, 3.0];
        let v = [0.1, 0.2, 0.3];
        let coeffs = [0.9, 2.0, -0.01, 1.1];
        let (r_new, v_new) = apply_lagrange_coefficients::<f64>(r, v, coeffs);
        for i in 0..3 {
            assert!((r_new[i] - [1.1, 2.2, 3.3][i]).abs() < 1e-15);
            assert!((v_new[i] - [0.1, 0.2, 0.3][i]).abs() < 1e-15);
        }
    }

    #[test]
    fn propagate_elliptical_conserves_energy_and_angular_momentum() {
        let orbit = [1.5, 0.2, 0.05, -0.003, 0.017, 0.0008];
        let r0 = [orbit[0], orbit[1], orbit[2]];
        let v0 = [orbit[3], orbit[4], orbit[5]];
        let e0 = 0.5 * (v0[0].powi(2) + v0[1].powi(2) + v0[2].powi(2)) - MU_SUN / norm(r0);
        let h0 = cross(r0, v0);

        for dt in [10.0_f64, 100.0, 1000.0, 10000.0] {
            let out = propagate_2body_row::<f64>(orbit, dt, MU_SUN, 1000, 1e-14);
            let r = [out[0], out[1], out[2]];
            let v = [out[3], out[4], out[5]];
            let e = 0.5 * (v[0].powi(2) + v[1].powi(2) + v[2].powi(2)) - MU_SUN / norm(r);
            let h = cross(r, v);
            assert!(
                (e - e0).abs() / e0.abs() < 1e-10,
                "dt={} energy drift {}",
                dt,
                (e - e0).abs()
            );
            for k in 0..3 {
                assert!(
                    (h[k] - h0[k]).abs() / h0[k].abs().max(1e-10) < 1e-10,
                    "dt={} h[{}] drift {}",
                    dt,
                    k,
                    (h[k] - h0[k]).abs()
                );
            }
        }
    }

    #[test]
    fn strongly_hyperbolic_safeguard_matches_cspice() {
        // Independent CSPICE `prop2b` oracle (N0067). The historical
        // sqrt(mu)*|alpha|*dt seed evaluates psi ~= -9.3e5 and overflows
        // cosh before its first Newton step.
        let orbit = [-2.4, -21.0, 98.6, -0.21, 0.078, -0.371];
        let expected = [
            -1.6649999962370554,
            -21.272999963200053,
            99.89849982720585,
            -0.21000000201587726,
            0.07799997906170667,
            -0.37099990168150887,
        ];
        let (out, convergence) =
            propagate_2body_row_with_diagnostics::<f64>(orbit, -3.5, MU_SUN, 1000, 1e-15);
        assert_eq!(convergence.status, ChiConvergenceStatus::Converged);
        assert!(out.iter().all(|value| value.is_finite()));
        for i in 0..6 {
            assert!(
                (out[i] - expected[i]).abs() < 2.0e-12,
                "row {i}: {} vs {}",
                out[i],
                expected[i]
            );
        }
    }

    #[test]
    fn strongly_hyperbolic_sparse_arc_is_finite_in_both_directions() {
        let orbit = [-2.4, -21.0, 98.6, -0.21, 0.078, -0.371];
        // Sparse observing nights include the 3- and 7-day gaps that made
        // the historical arc warm start overflow.
        let dts = [-3.5, -3.4, -0.4, -0.3, 3.5];
        let (states, convergence) =
            propagate_2body_along_arc_with_diagnostics(orbit, &dts, MU_SUN, 1000, 1e-15);
        assert_eq!(states.len(), dts.len());
        for (row, (state, status)) in states.iter().zip(convergence.iter()).enumerate() {
            assert_eq!(status.status, ChiConvergenceStatus::Converged, "row {row}");
            assert!(status.iterations <= 8, "row {row}: {status:?}");
            assert!(
                state.iter().all(|value| value.is_finite()),
                "row {row}: {state:?}"
            );
        }
    }

    #[test]
    fn strongly_hyperbolic_perihelion_arc_makes_bounded_progress() {
        // Ordinary q=0.02 au, e=1.0011 comet at perihelion. After the
        // near-zero row, derivative continuation toward +1900 d proposes a
        // dimensionless anomaly hundreds of units beyond the root. Plain
        // in-bracket Newton crawled and exhausted caller budgets below 400.
        let q = 0.02_f64;
        let e = 1.0011_f64;
        let speed = (MU_SUN * (1.0 + e) / q).sqrt();
        let orbit = [q, 0.0, 0.0, 0.0, speed, 0.0];
        let dts = [-1000.0, 0.0, f64::EPSILON, 1900.0];

        for max_iter in [50, 100, 1000] {
            let (states, convergence) =
                propagate_2body_along_arc_with_diagnostics(orbit, &dts, MU_SUN, max_iter, 1.0e-14);
            for (row, (state, diagnostics)) in states.iter().zip(convergence.iter()).enumerate() {
                assert_eq!(
                    diagnostics.status,
                    ChiConvergenceStatus::Converged,
                    "budget {max_iter}, row {row}: {diagnostics:?}"
                );
                assert!(
                    diagnostics.iterations <= 24,
                    "budget {max_iter}, row {row}: {diagnostics:?}"
                );
                assert!(
                    state.iter().all(|value| value.is_finite()),
                    "budget {max_iter}, row {row}: {state:?}"
                );
            }
        }
    }

    #[test]
    fn strongly_hyperbolic_warm_hint_window_converges_at_low_budgets() {
        // Independent CSPICE `prop2b` oracle (N0067) for a deterministic
        // small-perihelion arc from the review's warm-hint-window generator.
        // The first row's continuation hint puts beta*|chi| ~= 34.4 for the
        // second row. With progress enforced only above 32, Newton then
        // crawled below that threshold and exhausted 20- and 30-step budgets.
        let orbit = [
            -0.0001951644047708959,
            0.004460831684162049,
            -0.0038062005486500633,
            -0.282164379507382,
            0.08991394103741264,
            0.11641734316110189,
        ];
        let dts = [0.004678765215941115, 10.479219785027261];
        let expected = [
            [
                -1.5053267643414686e-3,
                4.8086538510322165e-3,
                -3.2040815212202706e-3,
                -2.764664396106384e-1,
                5.86527843263347e-2,
                1.4008501819988017e-1,
            ],
            [
                -1.057953009160989e-1,
                -3.7061845188682197e-1,
                4.009242993214096e-1,
                -4.303667150219837e-3,
                -2.6807979518533476e-2,
                2.667547093160639e-2,
            ],
        ];

        for max_iter in [20, 30, 40, 50, 100, 1000] {
            let (states, convergence) =
                propagate_2body_along_arc_with_diagnostics(orbit, &dts, MU_SUN, max_iter, 1.0e-14);
            for (row, ((state, diagnostics), reference)) in states
                .iter()
                .zip(convergence.iter())
                .zip(expected.iter())
                .enumerate()
            {
                assert_eq!(
                    diagnostics.status,
                    ChiConvergenceStatus::Converged,
                    "budget {max_iter}, row {row}: {diagnostics:?}"
                );
                assert!(
                    diagnostics.iterations <= 21,
                    "budget {max_iter}, row {row}: {diagnostics:?}"
                );
                for component in 0..6 {
                    assert!(
                        (state[component] - reference[component]).abs() < 2.0e-12,
                        "budget {max_iter}, row {row}, component {component}: {} vs {}",
                        state[component],
                        reference[component]
                    );
                }
            }
        }
    }

    #[test]
    fn strongly_hyperbolic_two_step_progress_preserves_budget_twenty_success() {
        // This deterministic perihelion fixture is a shipping-0.6.1 budget-20
        // success that the four-step progress window regressed. The first row
        // creates the continuation hint for the second, formerly failing row.
        // Vectors are independent CSPICE N0067 `prop2b` results.
        let orbit = [
            0.028018593914667947,
            0.006628759678104042,
            0.0032761775728826948,
            -0.011844127587016882,
            0.13805672161692084,
            0.03515702593491441,
        ];
        let dts = [0.4317458425491185, 647.8902312904486];
        let expected = [
            [
                0.006101304740927499,
                0.052779532432411264,
                0.014031141970291655,
                -0.0656835004990865,
                0.07865901984223939,
                0.016756969504331715,
            ],
            [
                -8.294126658698778,
                1.8367125146390937,
                0.015717279876231394,
                -0.008944628326106463,
                0.001504925618264819,
                -0.00010649327019525824,
            ],
        ];

        for max_iter in [20, 30, 40, 50, 100, 1000] {
            let (states, convergence) =
                propagate_2body_along_arc_with_diagnostics(orbit, &dts, MU_SUN, max_iter, 1.0e-14);
            for (row, ((state, diagnostics), reference)) in states
                .iter()
                .zip(convergence.iter())
                .zip(expected.iter())
                .enumerate()
            {
                assert_eq!(
                    diagnostics.status,
                    ChiConvergenceStatus::Converged,
                    "budget {max_iter}, row {row}: {diagnostics:?}"
                );
                assert!(
                    diagnostics.iterations <= 20,
                    "budget {max_iter}, row {row}: {diagnostics:?}"
                );
                for component in 0..6 {
                    assert!(
                        (state[component] - reference[component]).abs() < 2.0e-12,
                        "budget {max_iter}, row {row}, component {component}: {} vs {}",
                        state[component],
                        reference[component]
                    );
                }
            }
        }
    }

    #[test]
    fn strongly_hyperbolic_subnormal_dt_is_identity() {
        let orbit = [-2.4, -21.0, 98.6, -0.21, 0.078, -0.371];
        for dt in [f64::from_bits(1), -f64::from_bits(1)] {
            let (chi, _) = calc_chi::<f64>(
                [orbit[0], orbit[1], orbit[2]],
                [orbit[3], orbit[4], orbit[5]],
                dt,
                MU_SUN,
                50,
                1.0e-14,
            );
            assert_eq!(chi, 0.0);

            let (state, convergence) =
                propagate_2body_row_with_diagnostics(orbit, dt, MU_SUN, 50, 1.0e-14);
            assert_eq!(convergence.status, ChiConvergenceStatus::Converged);
            assert_eq!(convergence.iterations, 0);
            assert_eq!(state, orbit);
        }
    }

    #[test]
    fn strongly_hyperbolic_jacobian_matches_finite_difference() {
        let orbit = [-2.4, -21.0, 98.6, -0.21, 0.078, -0.371];
        let dt = -3.5;
        let (value, jac, convergence) =
            propagate_with_jacobian_row_with_diagnostics(orbit, dt, MU_SUN, 1000, 1e-15);
        assert_eq!(convergence.status, ChiConvergenceStatus::Converged);
        assert!(value.iter().all(|value| value.is_finite()));
        assert!(jac.iter().flatten().all(|value| value.is_finite()));

        for column in 0..6 {
            let h = 1.0e-7 * orbit[column].abs().max(1.0);
            let mut plus = orbit;
            let mut minus = orbit;
            plus[column] += h;
            minus[column] -= h;
            let p = propagate_2body_row::<f64>(plus, dt, MU_SUN, 1000, 1e-15);
            let m = propagate_2body_row::<f64>(minus, dt, MU_SUN, 1000, 1e-15);
            for row in 0..6 {
                let finite_difference = (p[row] - m[row]) / (2.0 * h);
                let error = (jac[row][column] - finite_difference).abs();
                assert!(
                    error <= 2.0e-6 * (1.0 + finite_difference.abs()),
                    "jac[{row}][{column}]={} finite_difference={finite_difference} error={error}",
                    jac[row][column]
                );
            }
        }
    }

    #[test]
    fn near_parabolic_hyperbolic_band_remains_finite() {
        // alpha*r0 = -5e-4 stays on the legacy near-parabolic path. This
        // guards the regime boundary in both propagation directions.
        let speed = (MU_SUN * 2.0005).sqrt();
        let orbit = [1.0, 0.0, 0.0, 0.0, speed, 0.0];
        for dt in [-10_000.0, 10_000.0] {
            let (state, convergence) =
                propagate_2body_row_with_diagnostics::<f64>(orbit, dt, MU_SUN, 1000, 1e-14);
            assert_eq!(convergence.status, ChiConvergenceStatus::Converged);
            assert!(state.iter().all(|value| value.is_finite()));
        }
    }

    #[test]
    fn propagate_roundtrip_is_near_identity() {
        let orbit = [2.5, -0.3, 0.1, 0.002, 0.012, -0.001];
        let dt = 5000.0;
        let forward = propagate_2body_row::<f64>(orbit, dt, MU_SUN, 1000, 1e-14);
        let back = propagate_2body_row::<f64>(forward, -dt, MU_SUN, 1000, 1e-14);
        for i in 0..6 {
            assert!(
                (back[i] - orbit[i]).abs() < 1e-8,
                "roundtrip[{}] drift {}",
                i,
                (back[i] - orbit[i]).abs()
            );
        }
    }

    #[test]
    fn propagate_row_diagnostics_report_solver_status() {
        let orbit = [1.5, 0.2, 0.05, -0.003, 0.017, 0.0008];
        let (_value, convergence) =
            propagate_2body_row_with_diagnostics::<f64>(orbit, 100.0, MU_SUN, 1000, 1e-14);
        assert_eq!(convergence.status, ChiConvergenceStatus::Converged);
        assert!(convergence.iterations > 0);

        let (_value, convergence) =
            propagate_2body_row_with_diagnostics::<f64>(orbit, 100.0, MU_SUN, 0, f64::MIN_POSITIVE);
        assert_eq!(convergence.status, ChiConvergenceStatus::MaxIterations);
        assert_eq!(convergence.iterations, 1);
    }

    #[test]
    fn jacobian_is_finite_and_reasonable_scale() {
        let orbit = [1.5, 0.2, 0.05, -0.003, 0.017, 0.0008];
        let (_value, jac) = propagate_with_jacobian_row(orbit, 100.0, MU_SUN, 1000, 1e-14);
        for (i, row) in jac.iter().enumerate() {
            for (j, val) in row.iter().enumerate() {
                assert!(val.is_finite(), "jac[{i}][{j}] not finite");
            }
        }
        // Position sensitivity to initial position should be O(1) for short
        // propagations (rows 0..3 wrt cols 0..3).
        for (i, row) in jac.iter().enumerate().take(3) {
            assert!(row[i].abs() > 0.01, "jac[{i}][{i}] = {}", row[i]);
        }
    }
}
