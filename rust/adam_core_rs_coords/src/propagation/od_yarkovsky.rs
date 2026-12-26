//! 7D Yarkovsky (`A2`) differential correction, 7D `CMC2003` outlier recovery,
//! and physical `H`-scaled `A2` prior uncertainty estimation.
//!
//! Fits the 7-parameter vector `(x, y, z, vx, vy, vz, A2)` in heliocentric
//! ecliptic Cartesian coordinates under the inverse-square transverse
//! acceleration law `g(r) = r^{-2}` (`aln = 1.0, nk = 0.0, nm = 2.0, r0 = 1.0 AU`,
//! `A1 = A3 = 0`):
//!
//! * Uses `Propagator::propagate_stm` + [`whitened_stm_jacobian`] for state
//!   columns `0..6` (1 variational integration) plus a 2-point central finite
//!   difference for `A2` (2 integrations), with an automatic 14-member central
//!   finite-difference fallback for backends that do not expose STMs.
//! * When `S/N(A2) >= 2.5` and the initial 6D fit rejected observations, runs up
//!   to 3 passes of 7D `CMC2003` outlier recovery via
//!   [`cmc2003_expected_residual_chi2_params`] and [`cmc2003_select`] so valid
//!   early/late observations displaced by Yarkovsky drift are re-included, then
//!   recomputes the exact nested 6D optimum on the final recovered mask so
//!   `delta_chi2 = chi2_6d - chi2_7d` is a strictly valid nested likelihood ratio.
//! * Applies physical `H`-scaled acceptance gating ([`A2FitAcceptancePolicy`])
//!   and provides zero-mean `H`-scaled prior sigma ([`physical_a2_prior_sigma_au_day2`])
//!   for 9D non-gravitational uncertainty propagation when `A2` is not yet observable.

use nalgebra::{DMatrix, DVector, SMatrix, SVector};

use super::ephemeris::{generate_ephemeris_barycentric, EphemerisOptions};
use super::od::{
    filter_coordinate_batch, filter_observer_batch, mjd_epoch, observed_covariance_flat,
    spherical_flat, OrbitGeometry,
};
use super::od_refine::{fit_orbit_whitened_barycentric, WhitenedFitConfig};
use super::{PropagationError, PropagationResultValue, Propagator};
use crate::cmc2003::{
    cmc2003_apparitions, cmc2003_expected_residual_chi2_params, cmc2003_select,
    Cmc2003SelectionOptions, CMC2003_APPARITION_GAP_DAYS, CMC2003_CHI2_FRAC, CMC2003_CHI2_RECOVER,
    CMC2003_CHI2_REJECT, CMC2003_MAX_REJECTED_FRACTION, CMC2003_MIN_OBS, CMC2003_PSD_FLOOR_FRAC,
};
use crate::differential_correction::{
    observation_whitening_matrices, whiten_residual_pairs, whitened_stm_jacobian,
    TwoBodyJacobianTerms, TwoBodyModelConfig,
};
use crate::translation::{
    deduplicated_origin_translation_vectors, normalize_coordinates_to, OriginTranslationProvider,
};
use crate::types::time::TimeScaleProvider;
use crate::types::{origin_mu_au3_day2, Frame, OriginArray, OriginId, TimeScale};
use crate::{
    CoordinateBatch, Epoch, NonGravitationalParametersBatch, NonGravitationalParametersRow,
    ObjectId, ObserverBatch, OrbitBatch, OrbitId, TimeArray,
};

const YARKOVSKY_ALPHA: f64 = 1.0;
const YARKOVSKY_NK: f64 = 0.0;
const YARKOVSKY_NM: f64 = 2.0;
const YARKOVSKY_NN: f64 = 5.093;
const YARKOVSKY_R0_AU: f64 = 1.0;
const NEO_A2_PRIOR_MAX_Q_AU: f64 = 1.5;

/// Physical and statistical acceptance policy for promoting a converged 6D
/// orbit fit to a 7D `(x, y, z, vx, vy, vz, A2)` Yarkovsky solution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct A2FitAcceptancePolicy {
    /// Minimum arc span (days) before attempting 7D `A2` fitting.
    pub min_arc_days: f64,
    /// Minimum number of inlier observations required for a 7D fit.
    pub min_obs: usize,
    /// Minimum statistical significance `|A2| / sigma_A2`.
    pub min_snr: f64,
    /// Minimum nested likelihood-ratio improvement `chi2_6d - chi2_7d`.
    pub min_delta_chi2: f64,
    /// Maximum Levenberg-Marquardt iterations per 7D fit pass.
    pub max_iterations: usize,
    /// Minimum `S/N(A2)` required before triggering 7D `CMC2003` outlier recovery.
    pub recovery_min_snr: f64,
    /// Maximum 7D `CMC2003` outlier recovery passes.
    pub max_recovery_passes: usize,
    /// Conservative upper bound `|A2|` (AU/day^2) for a 1 km NEO (scaled by `1 / D_km(H)`).
    pub max_yarkovsky_a2_1km: f64,
    /// High-SNR cometary/active-asteroid cap (AU/day^2) when `S/N >= 5.0`.
    pub max_active_a2_high_snr: f64,
}

impl Default for A2FitAcceptancePolicy {
    fn default() -> Self {
        Self {
            min_arc_days: 365.0,
            min_obs: 10,
            min_snr: 3.0,
            min_delta_chi2: 9.0,
            max_iterations: 10,
            recovery_min_snr: 2.5,
            max_recovery_passes: 3,
            max_yarkovsky_a2_1km: 3.0e-13,
            max_active_a2_high_snr: 1.0e-10,
        }
    }
}

impl A2FitAcceptancePolicy {
    pub fn validate(&self) -> Result<(), String> {
        if !self.min_arc_days.is_finite() || self.min_arc_days < 0.0 {
            return Err("min_arc_days must be finite and non-negative".to_string());
        }
        if self.min_obs < 4 {
            return Err("min_obs must be at least 4 for a 7-parameter fit".to_string());
        }
        if !self.min_snr.is_finite() || self.min_snr < 0.0 {
            return Err("min_snr must be finite and non-negative".to_string());
        }
        if !self.min_delta_chi2.is_finite() || self.min_delta_chi2 < 0.0 {
            return Err("min_delta_chi2 must be finite and non-negative".to_string());
        }
        if self.max_iterations == 0 {
            return Err("max_iterations must be positive".to_string());
        }
        if !self.recovery_min_snr.is_finite() || self.recovery_min_snr < 0.0 {
            return Err("recovery_min_snr must be finite and non-negative".to_string());
        }
        if !self.max_yarkovsky_a2_1km.is_finite() || self.max_yarkovsky_a2_1km <= 0.0 {
            return Err("max_yarkovsky_a2_1km must be finite and positive".to_string());
        }
        if !self.max_active_a2_high_snr.is_finite() || self.max_active_a2_high_snr <= 0.0 {
            return Err("max_active_a2_high_snr must be finite and positive".to_string());
        }
        Ok(())
    }
}

/// Output of [`fit_orbit_7d_a2_barycentric`].
#[derive(Debug, Clone, PartialEq)]
pub struct A2FitOutput {
    pub attempted: bool,
    pub accepted: bool,
    pub reject_reason: Option<&'static str>,
    pub state: [f64; 6],
    pub a2_au_day2: f64,
    pub sigma_a2_au_day2: f64,
    pub snr_a2: f64,
    /// Row-major 7x7 parameter covariance for `[x, y, z, vx, vy, vz, A2]`.
    pub covariance_7x7: [f64; 49],
    pub chi2_6d: f64,
    pub chi2_7d: f64,
    pub delta_chi2: f64,
    pub reduced_chi2_7d: f64,
    pub num_obs: usize,
    pub iterations: usize,
    /// Observations initially rejected by 6D `CMC2003` that were recovered under the 7D model.
    pub n_recovered_7d: usize,
    /// Final outlier mask (`true` = excluded) aligned with the input observation batch.
    pub outlier_mask: Vec<bool>,
}

/// Estimate asteroid diameter in km from absolute magnitude `H_V` assuming
/// geometric albedo `p_V = 0.14` (standard NEO population mean).
#[inline]
pub fn estimate_diameter_km_from_h(h_v: f64) -> f64 {
    (1_329.0 / 0.14_f64.sqrt()) * 10.0_f64.powf(-0.2 * h_v)
}

/// Physical 1-sigma zero-mean Yarkovsky `A2` prior scale (AU/day^2) from `H_V`
/// and perihelion `q_au`, following Farnocchia et al. (2013) / Greenberg et al.
/// (2020): `sigma_A2(H) ~ 3e-14 / D_km(H)` for `q <= 1.5 AU`, clamped to
/// `[1e-16, 5e-12]`. Returns `0.0` for `q_au > 1.5 AU`.
#[inline]
pub fn physical_a2_prior_sigma_au_day2(h_v: Option<f64>, q_au: f64) -> f64 {
    if !q_au.is_finite() || q_au > NEO_A2_PRIOR_MAX_Q_AU {
        return 0.0;
    }
    let h = h_v.filter(|v| v.is_finite()).unwrap_or(20.5);
    let d_km = estimate_diameter_km_from_h(h).clamp(0.005, 100.0);
    (3.0e-14 / d_km).clamp(1.0e-16, 5.0e-12)
}

fn physical_a2_acceptance_cap(h_v: Option<f64>, snr: f64, policy: &A2FitAcceptancePolicy) -> f64 {
    let h = h_v.filter(|v| v.is_finite()).unwrap_or(22.0);
    let d_km = estimate_diameter_km_from_h(h).clamp(0.005, 100.0);
    let yark_cap = (policy.max_yarkovsky_a2_1km / d_km).clamp(1.0e-15, 5.0e-11);
    if snr >= 5.0 {
        yark_cap.max(policy.max_active_a2_high_snr)
    } else {
        yark_cap
    }
}

/// Build one inverse-square Yarkovsky non-gravitational parameter row (`g(r) = r^{-2}`).
pub fn yarkovsky_nongrav_row(a2: f64) -> NonGravitationalParametersRow {
    NonGravitationalParametersRow {
        a1: Some(0.0),
        a2: Some(a2),
        a3: Some(0.0),
        aln: Some(YARKOVSKY_ALPHA),
        nk: Some(YARKOVSKY_NK),
        nm: Some(YARKOVSKY_NM),
        nn: Some(YARKOVSKY_NN),
        r0: Some(YARKOVSKY_R0_AU),
    }
}

/// Build an inverse-square Yarkovsky non-gravitational parameter batch (`g(r) = r^{-2}`).
pub fn yarkovsky_nongrav_batch(a2_values: &[f64]) -> NonGravitationalParametersBatch {
    let m = a2_values.len();
    NonGravitationalParametersBatch {
        source: vec![Some("yarkovsky_a2".to_string()); m],
        a1: vec![Some(0.0); m],
        a2: a2_values.iter().map(|&v| Some(v)).collect(),
        a3: vec![Some(0.0); m],
        aln: vec![Some(YARKOVSKY_ALPHA); m],
        nk: vec![Some(YARKOVSKY_NK); m],
        nm: vec![Some(YARKOVSKY_NM); m],
        nn: vec![Some(YARKOVSKY_NN); m],
        r0: vec![Some(YARKOVSKY_R0_AU); m],
    }
}

fn wrap_ra_diff_deg(ra2: f64, ra1: f64) -> f64 {
    (ra2 - ra1 + 540.0).rem_euclid(360.0) - 180.0
}

fn build_single_orbit_batch(
    orbit_id: &str,
    geometry: &OrbitGeometry,
    state: [f64; 6],
    a2: Option<f64>,
) -> PropagationResultValue<OrbitBatch> {
    let batch = OrbitBatch::new(
        vec![OrbitId(orbit_id.to_string())],
        vec![None::<ObjectId>],
        CoordinateBatch::cartesian(
            vec![state],
            geometry.frame,
            OriginArray::repeat(geometry.origin.clone(), 1),
            Some(TimeArray::new(geometry.scale, vec![geometry.epoch])?),
            None,
        )?,
    )?;
    if let Some(a2_val) = a2 {
        Ok(batch.with_non_gravitational_parameters(yarkovsky_nongrav_batch(&[a2_val]))?)
    } else {
        Ok(batch)
    }
}

fn build_7d_jacobian_terms<T: OriginTranslationProvider>(
    geometry: &OrbitGeometry,
    observed: &CoordinateBatch,
    observers: &ObserverBatch,
    provider: &dyn TimeScaleProvider,
    translation: &T,
) -> PropagationResultValue<(TwoBodyJacobianTerms, Vec<(f64, f64)>)> {
    let sun = OriginId::from_code("SUN");
    if geometry.origin != sun || geometry.frame != Frame::Ecliptic {
        return Err(PropagationError::InvalidRequest(
            "fit_orbit_7d_a2_barycentric requires a heliocentric ecliptic orbit".to_string(),
        ));
    }
    let m = observed.len();
    let observed_flat = spherical_flat(observed, "observed")?;
    let observed_cov = observed_covariance_flat(observed)?;
    let mut lat_deg = Vec::with_capacity(m);
    let mut ra_dec = Vec::with_capacity(m);
    for row in 0..m {
        let ra = observed_flat[row * 6 + 1];
        let dec = observed_flat[row * 6 + 2];
        lat_deg.push(dec);
        ra_dec.push((ra, dec));
    }
    let whiteners = observation_whitening_matrices(&observed_cov, &lat_deg)
        .map_err(|err| PropagationError::InvalidRequest(err.to_string()))?;
    let times =
        observers.coordinates.times.as_ref().ok_or_else(|| {
            PropagationError::InvalidRequest("observers require epochs".to_string())
        })?;
    let times_mjd_tdb = times
        .rescale_with_provider(TimeScale::Tdb, provider)?
        .mjd_values();
    let barycentric = normalize_coordinates_to(
        &observers.coordinates,
        &OriginId::SolarSystemBarycenter,
        Frame::Ecliptic,
        translation,
    )?;
    let observer_states = barycentric
        .values
        .cartesian()
        .ok_or_else(|| {
            PropagationError::InvalidRequest(
                "observer coordinates must be Cartesian for orbit determination".to_string(),
            )
        })?
        .to_vec();
    let sun_states = deduplicated_origin_translation_vectors(
        translation,
        &OriginArray::repeat(sun.clone(), observers.len()),
        &OriginId::SolarSystemBarycenter,
        Frame::Ecliptic,
        times,
    )?;
    let mu_helio = origin_mu_au3_day2(&sun).map_err(|err| {
        PropagationError::InvalidRequest(format!("unknown gravitational parameter: {err}"))
    })?;
    let mu_bary = origin_mu_au3_day2(&OriginId::SolarSystemBarycenter).map_err(|err| {
        PropagationError::InvalidRequest(format!("unknown gravitational parameter: {err}"))
    })?;
    Ok((
        TwoBodyJacobianTerms {
            times_mjd_tdb,
            observer_states,
            sun_states,
            cos_lats: lat_deg.iter().map(|lat| lat.to_radians().cos()).collect(),
            whiteners,
            mu_helio,
            mu_bary,
        },
        ra_dec,
    ))
}

#[allow(clippy::too_many_arguments)]
fn eval_7d_nominal_residuals<P, T>(
    propagator: &P,
    geometry: &OrbitGeometry,
    theta: &[f64; 7],
    ra_dec: &[(f64, f64)],
    terms: &TwoBodyJacobianTerms,
    observers: &ObserverBatch,
    ephem_options: &EphemerisOptions,
    provider: &dyn TimeScaleProvider,
    translation: &T,
) -> PropagationResultValue<Option<(DVector<f64>, f64)>>
where
    P: Propagator,
    T: OriginTranslationProvider,
{
    let n = ra_dec.len();
    let state = [theta[0], theta[1], theta[2], theta[3], theta[4], theta[5]];
    let orbit = build_single_orbit_batch("nom7d", geometry, state, Some(theta[6]))?;
    let res = generate_ephemeris_barycentric(
        propagator,
        &orbit,
        observers,
        ephem_options,
        provider,
        translation,
    )?;
    let sph = res
        .ephemeris
        .coordinates
        .values
        .spherical()
        .ok_or_else(|| {
            PropagationError::RowFailure("ephemeris output is not spherical".to_string())
        })?;
    let mut pairs = Vec::with_capacity(2 * n);
    for (i, &(ra_obs, dec_obs)) in ra_dec.iter().enumerate() {
        if i >= sph.len() || !res.ephemeris.validity.is_valid(i) {
            return Ok(None);
        }
        let (ra0, dec0) = (sph[i][1], sph[i][2]);
        if !ra0.is_finite() || !dec0.is_finite() {
            return Ok(None);
        }
        pairs.push(wrap_ra_diff_deg(ra_obs, ra0) * terms.cos_lats[i]);
        pairs.push(dec_obs - dec0);
    }
    let w_res = whiten_residual_pairs(&terms.whiteners, &pairs);
    let chi2: f64 = w_res.iter().map(|v| v * v).sum();
    Ok(Some((DVector::from_vec(w_res), chi2)))
}

#[allow(clippy::too_many_arguments)]
fn eval_7d_jacobian<P, T>(
    propagator: &P,
    geometry: &OrbitGeometry,
    epoch_tdb: Epoch,
    theta: &[f64; 7],
    terms: &TwoBodyJacobianTerms,
    times_tdb_epochs: &[Epoch],
    observers: &ObserverBatch,
    ephem_options: &EphemerisOptions,
    provider: &dyn TimeScaleProvider,
    translation: &T,
) -> PropagationResultValue<Option<DMatrix<f64>>>
where
    P: Propagator,
    T: OriginTranslationProvider,
{
    let n = terms.len();
    let base_state = [theta[0], theta[1], theta[2], theta[3], theta[4], theta[5]];
    let h_a2 = (theta[6].abs() * 1.0e-2).max(1.0e-14);

    if propagator.supports_stm() {
        if let Ok(stm_rows) = propagator.propagate_stm(
            base_state,
            Some(yarkovsky_nongrav_row(theta[6])),
            epoch_tdb,
            times_tdb_epochs,
        ) {
            if stm_rows.len() == n && stm_rows.iter().all(|r| r.valid) {
                let stm_states: Vec<[f64; 6]> = stm_rows.iter().map(|r| r.state).collect();
                let stm_mats: Vec<[f64; 36]> = stm_rows.iter().map(|r| r.stm).collect();
                if let Ok(jac6_neg) = whitened_stm_jacobian(
                    &stm_states,
                    &stm_mats,
                    terms,
                    &TwoBodyModelConfig::default(),
                ) {
                    if jac6_neg.iter().all(|v| v.is_finite()) {
                        let orbits_a2 = OrbitBatch::new(
                            vec![
                                OrbitId("a2_0_plus".to_string()),
                                OrbitId("a2_1_minus".to_string()),
                            ],
                            vec![None, None],
                            CoordinateBatch::cartesian(
                                vec![base_state, base_state],
                                geometry.frame,
                                OriginArray::repeat(geometry.origin.clone(), 2),
                                Some(TimeArray::new(
                                    geometry.scale,
                                    vec![geometry.epoch, geometry.epoch],
                                )?),
                                None,
                            )?,
                        )?
                        .with_non_gravitational_parameters(yarkovsky_nongrav_batch(&[
                            theta[6] + h_a2,
                            theta[6] - h_a2,
                        ]))?;
                        let res_a2 = generate_ephemeris_barycentric(
                            propagator,
                            &orbits_a2,
                            observers,
                            ephem_options,
                            provider,
                            translation,
                        )?;
                        if res_a2.ephemeris.orbit_id.len() < 2 * n
                            || res_a2.ephemeris.orbit_id[0].0 != "a2_0_plus"
                            || res_a2.ephemeris.orbit_id[n].0 != "a2_1_minus"
                        {
                            return Err(PropagationError::RowFailure(
                                "unexpected orbit_id ordering in 7D A2 ephemeris batch".to_string(),
                            ));
                        }
                        let sph =
                            res_a2
                                .ephemeris
                                .coordinates
                                .values
                                .spherical()
                                .ok_or_else(|| {
                                    PropagationError::RowFailure(
                                        "ephemeris output is not spherical".to_string(),
                                    )
                                })?;
                        let mut j_w = DMatrix::<f64>::zeros(2 * n, 7);
                        let inv_2h = 0.5 / h_a2;
                        for i in 0..n {
                            for col in 0..6 {
                                j_w[(2 * i, col)] = -jac6_neg[(2 * i) * 6 + col];
                                j_w[(2 * i + 1, col)] = -jac6_neg[(2 * i + 1) * 6 + col];
                            }
                            let idx_p = i;
                            let idx_m = n + i;
                            if idx_m >= sph.len()
                                || !res_a2.ephemeris.validity.is_valid(idx_p)
                                || !res_a2.ephemeris.validity.is_valid(idx_m)
                            {
                                return Ok(None);
                            }
                            let (rap, decp) = (sph[idx_p][1], sph[idx_p][2]);
                            let (ram, decm) = (sph[idx_m][1], sph[idx_m][2]);
                            if !rap.is_finite()
                                || !decp.is_finite()
                                || !ram.is_finite()
                                || !decm.is_finite()
                            {
                                return Ok(None);
                            }
                            let d_ra = wrap_ra_diff_deg(rap, ram) * terms.cos_lats[i] * inv_2h;
                            let d_dec = (decp - decm) * inv_2h;
                            let w = terms.whiteners[i];
                            j_w[(2 * i, 6)] = w[0] * d_ra + w[1] * d_dec;
                            j_w[(2 * i + 1, 6)] = w[2] * d_ra + w[3] * d_dec;
                        }
                        return Ok(Some(j_w));
                    }
                }
            }
        }
    }

    // Fallback for non-STM propagators (or backends whose STM does not support non-gravs):
    // 14-member central finite difference.
    let mut steps = [0.0_f64; 7];
    let mut states = Vec::with_capacity(14);
    let mut a2s = Vec::with_capacity(14);
    for k in 0..7 {
        let h = if k < 3 {
            (theta[k].abs() * 1.0e-6).max(1.0e-7)
        } else if k < 6 {
            (theta[k].abs() * 1.0e-6).max(1.0e-9)
        } else {
            h_a2
        };
        steps[k] = h;
        let mut tp = *theta;
        let mut tm = *theta;
        tp[k] += h;
        tm[k] -= h;
        states.push([tp[0], tp[1], tp[2], tp[3], tp[4], tp[5]]);
        a2s.push(tp[6]);
        states.push([tm[0], tm[1], tm[2], tm[3], tm[4], tm[5]]);
        a2s.push(tm[6]);
    }
    let m = states.len();
    let ids: Vec<OrbitId> = (0..m).map(|k| OrbitId(format!("fd{k:02}"))).collect();
    let orbits = OrbitBatch::new(
        ids.clone(),
        vec![None; m],
        CoordinateBatch::cartesian(
            states,
            geometry.frame,
            OriginArray::repeat(geometry.origin.clone(), m),
            Some(TimeArray::new(geometry.scale, vec![geometry.epoch; m])?),
            None,
        )?,
    )?
    .with_non_gravitational_parameters(yarkovsky_nongrav_batch(&a2s))?;
    let res = generate_ephemeris_barycentric(
        propagator,
        &orbits,
        observers,
        ephem_options,
        provider,
        translation,
    )?;
    if res.ephemeris.orbit_id.len() < m * n {
        return Ok(None);
    }
    for (k, expected) in ids.iter().enumerate() {
        if res.ephemeris.orbit_id[k * n] != *expected {
            return Err(PropagationError::RowFailure(
                "unexpected orbit_id ordering in 7D FD ephemeris batch".to_string(),
            ));
        }
    }
    let sph = res
        .ephemeris
        .coordinates
        .values
        .spherical()
        .ok_or_else(|| {
            PropagationError::RowFailure("ephemeris output is not spherical".to_string())
        })?;
    let mut j_w = DMatrix::<f64>::zeros(2 * n, 7);
    for i in 0..n {
        let w = terms.whiteners[i];
        for k in 0..7 {
            let idx_p = (2 * k) * n + i;
            let idx_m = (2 * k + 1) * n + i;
            if idx_m >= sph.len()
                || !res.ephemeris.validity.is_valid(idx_p)
                || !res.ephemeris.validity.is_valid(idx_m)
            {
                return Ok(None);
            }
            let (rap, decp) = (sph[idx_p][1], sph[idx_p][2]);
            let (ram, decm) = (sph[idx_m][1], sph[idx_m][2]);
            if !rap.is_finite() || !decp.is_finite() || !ram.is_finite() || !decm.is_finite() {
                return Ok(None);
            }
            let inv_2h = 0.5 / steps[k];
            let d_ra = wrap_ra_diff_deg(rap, ram) * terms.cos_lats[i] * inv_2h;
            let d_dec = (decp - decm) * inv_2h;
            j_w[(2 * i, k)] = w[0] * d_ra + w[1] * d_dec;
            j_w[(2 * i + 1, k)] = w[2] * d_ra + w[3] * d_dec;
        }
    }
    Ok(Some(j_w))
}

struct Solved7dPass {
    theta: [f64; 7],
    cov_7x7: [f64; 49],
    chi2_init: f64,
    chi2_7d: f64,
    n_inliers: usize,
    iterations: usize,
}

#[allow(clippy::too_many_arguments)]
fn solve_7d_lm_on_mask<P, T>(
    propagator: &P,
    geometry: &OrbitGeometry,
    epoch_tdb: Epoch,
    observed: &CoordinateBatch,
    observers: &ObserverBatch,
    outlier_mask: &[bool],
    seed_theta: [f64; 7],
    policy: &A2FitAcceptancePolicy,
    ephem_options: &EphemerisOptions,
    provider: &dyn TimeScaleProvider,
    translation: &T,
) -> PropagationResultValue<Result<Solved7dPass, &'static str>>
where
    P: Propagator,
    T: OriginTranslationProvider,
{
    let keep: Vec<bool> = outlier_mask.iter().map(|&out| !out).collect();
    let n_keep = keep.iter().filter(|&&k| k).count();
    if n_keep < policy.min_obs {
        return Ok(Err("too_few_inliers"));
    }
    let inlier_obs = filter_coordinate_batch(observed, &keep)?;
    let inlier_observers = filter_observer_batch(observers, &keep)?;
    let (terms, ra_dec) = build_7d_jacobian_terms(
        geometry,
        &inlier_obs,
        &inlier_observers,
        provider,
        translation,
    )?;
    let times_tdb_epochs: Vec<Epoch> = terms.times_mjd_tdb.iter().map(|&t| mjd_epoch(t)).collect();

    let mut theta = seed_theta;
    let Some((mut r_w, chi2_init)) = eval_7d_nominal_residuals(
        propagator,
        geometry,
        &theta,
        &ra_dec,
        &terms,
        &inlier_observers,
        ephem_options,
        provider,
        translation,
    )?
    else {
        return Ok(Err("init_ephem_failed"));
    };
    let Some(mut j_w) = eval_7d_jacobian(
        propagator,
        geometry,
        epoch_tdb,
        &theta,
        &terms,
        &times_tdb_epochs,
        &inlier_observers,
        ephem_options,
        provider,
        translation,
    )?
    else {
        return Ok(Err("init_jac_failed"));
    };

    let mut cur_chi2 = chi2_init;
    let mut lambda = 1.0e-5_f64;
    let mut iters = 0_usize;

    for iter in 0..policy.max_iterations {
        iters = iter + 1;
        let mut col_scales = [1.0_f64; 7];
        for k in 0..7 {
            let mut norm2 = 0.0_f64;
            for r in 0..j_w.nrows() {
                let v = j_w[(r, k)];
                norm2 += v * v;
            }
            col_scales[k] = if norm2 > 1.0e-30 {
                1.0 / norm2.sqrt()
            } else {
                1.0
            };
        }
        let mut js = j_w.clone();
        for k in 0..7 {
            for r in 0..js.nrows() {
                js[(r, k)] *= col_scales[k];
            }
        }
        let h_dyn = js.transpose() * &js;
        let g_dyn = js.transpose() * &r_w;
        let mut h_mat = SMatrix::<f64, 7, 7>::zeros();
        let mut g_vec = SVector::<f64, 7>::zeros();
        for r in 0..7 {
            g_vec[r] = g_dyn[r];
            for c in 0..7 {
                h_mat[(r, c)] = h_dyn[(r, c)];
            }
        }

        let mut step_accepted = false;
        let mut step_small = false;
        for _lm_try in 0..6 {
            let mut h_damped = h_mat;
            for k in 0..7 {
                h_damped[(k, k)] += lambda * h_mat[(k, k)].abs().max(1.0);
            }
            let Some(dz) = h_damped.lu().solve(&g_vec) else {
                lambda = (lambda * 10.0).min(1.0e8);
                continue;
            };
            let mut cand = theta;
            let mut max_rel = 0.0_f64;
            for k in 0..7 {
                let d = dz[k] * col_scales[k];
                if !d.is_finite() {
                    max_rel = f64::NAN;
                    break;
                }
                cand[k] += d;
                let denom = if k == 6 {
                    theta[6].abs().max(1.0e-14)
                } else {
                    theta[k].abs().max(1.0e-6)
                };
                max_rel = max_rel.max(d.abs() / denom);
            }
            if !max_rel.is_finite() || cand[6].abs() > 1.0e-8 {
                lambda = (lambda * 10.0).min(1.0e8);
                continue;
            }
            let Ok(Some((cand_r, cand_chi2))) = eval_7d_nominal_residuals(
                propagator,
                geometry,
                &cand,
                &ra_dec,
                &terms,
                &inlier_observers,
                ephem_options,
                provider,
                translation,
            ) else {
                lambda = (lambda * 10.0).min(1.0e8);
                continue;
            };
            if cand_chi2.is_finite() && cand_chi2 <= cur_chi2 + 1.0e-9 {
                let improv = cur_chi2 - cand_chi2;
                theta = cand;
                r_w = cand_r;
                cur_chi2 = cand_chi2;
                lambda = (lambda * 0.3).max(1.0e-10);
                step_accepted = true;
                if let Ok(Some(new_j)) = eval_7d_jacobian(
                    propagator,
                    geometry,
                    epoch_tdb,
                    &theta,
                    &terms,
                    &times_tdb_epochs,
                    &inlier_observers,
                    ephem_options,
                    provider,
                    translation,
                ) {
                    j_w = new_j;
                }
                if max_rel < 1.0e-6 || improv < 1.0e-7 * cur_chi2.max(1.0) {
                    step_small = true;
                }
                break;
            } else {
                lambda = (lambda * 10.0).min(1.0e8);
            }
        }
        if !step_accepted || step_small {
            break;
        }
    }

    let mut col_scales = [1.0_f64; 7];
    for k in 0..7 {
        let mut norm2 = 0.0_f64;
        for r in 0..j_w.nrows() {
            let v = j_w[(r, k)];
            norm2 += v * v;
        }
        if norm2 <= 1.0e-30 {
            return Ok(Err("singular_jacobian"));
        }
        col_scales[k] = 1.0 / norm2.sqrt();
    }
    let mut js = j_w;
    for k in 0..7 {
        for r in 0..js.nrows() {
            js[(r, k)] *= col_scales[k];
        }
    }
    let h_dyn = js.transpose() * &js;
    let mut h_mat = SMatrix::<f64, 7, 7>::zeros();
    for r in 0..7 {
        for c in 0..7 {
            h_mat[(r, c)] = 0.5 * (h_dyn[(r, c)] + h_dyn[(c, r)]);
        }
    }
    let Some(h_inv) = h_mat.try_inverse() else {
        return Ok(Err("singular_normal_matrix"));
    };
    let mut cov_7x7 = [0.0_f64; 49];
    for r in 0..7 {
        for c in 0..7 {
            let v = 0.5 * (h_inv[(r, c)] + h_inv[(c, r)]) * col_scales[r] * col_scales[c];
            if !v.is_finite() {
                return Ok(Err("non_finite_cov"));
            }
            cov_7x7[r * 7 + c] = v;
        }
    }
    if cov_7x7[6 * 7 + 6] <= 0.0 {
        return Ok(Err("non_positive_a2_var"));
    }
    Ok(Ok(Solved7dPass {
        theta,
        cov_7x7,
        chi2_init,
        chi2_7d: cur_chi2,
        n_inliers: ra_dec.len(),
        iterations: iters,
    }))
}

/// Fit 7D `(x, y, z, vx, vy, vz, A2)` starting from a converged 6D heliocentric
/// ecliptic `orbit` on already-prepared `observed` / `observers` and initial
/// `outlier_mask` (`true` = excluded from 6D fit).
#[allow(clippy::too_many_arguments)]
pub fn fit_orbit_7d_a2_barycentric<P, T>(
    propagator: &P,
    orbit: &OrbitBatch,
    observed: &CoordinateBatch,
    observers: &ObserverBatch,
    outlier_mask: &[bool],
    h_v: Option<f64>,
    policy: &A2FitAcceptancePolicy,
    ephem_options: &EphemerisOptions,
    provider: &dyn TimeScaleProvider,
    translation: &T,
) -> PropagationResultValue<A2FitOutput>
where
    P: Propagator,
    T: OriginTranslationProvider,
{
    policy
        .validate()
        .map_err(PropagationError::InvalidRequest)?;
    if !propagator.supports_non_gravitational_parameters() {
        return Err(PropagationError::InvalidRequest(
            "fit_orbit_7d_a2_barycentric requires a propagator supporting non-gravitational parameters"
                .to_string(),
        ));
    }
    let n = observed.len();
    if observers.len() != n || outlier_mask.len() != n {
        return Err(PropagationError::InvalidRequest(
            "observed, observers, and outlier_mask must have equal length".to_string(),
        ));
    }
    let geometry = OrbitGeometry::from_orbit(orbit)?;
    let epoch_mjd_tdb = TimeArray::new(geometry.scale, vec![geometry.epoch])?
        .rescale_with_provider(TimeScale::Tdb, provider)?
        .mjd_values()[0];
    let epoch_tdb = mjd_epoch(epoch_mjd_tdb);
    let mjd_utc = observed
        .times
        .as_ref()
        .ok_or_else(|| PropagationError::InvalidRequest("observations require epochs".to_string()))?
        .rescale_with_provider(TimeScale::Utc, provider)?
        .mjd_values();

    let mut min_t = f64::INFINITY;
    let mut max_t = f64::NEG_INFINITY;
    let mut n_inliers_init = 0_usize;
    for (i, &out) in outlier_mask.iter().enumerate() {
        if !out {
            min_t = min_t.min(mjd_utc[i]);
            max_t = max_t.max(mjd_utc[i]);
            n_inliers_init += 1;
        }
    }
    let arc_days = if max_t >= min_t { max_t - min_t } else { 0.0 };

    let reject = |attempted: bool, reason: &'static str, chi2_6d: f64| A2FitOutput {
        attempted,
        accepted: false,
        reject_reason: Some(reason),
        state: geometry.state,
        a2_au_day2: 0.0,
        sigma_a2_au_day2: f64::NAN,
        snr_a2: 0.0,
        covariance_7x7: [0.0; 49],
        chi2_6d,
        chi2_7d: chi2_6d,
        delta_chi2: 0.0,
        reduced_chi2_7d: if chi2_6d.is_finite() {
            chi2_6d / (2 * n_inliers_init).saturating_sub(6).max(1) as f64
        } else {
            f64::NAN
        },
        num_obs: n_inliers_init,
        iterations: 0,
        n_recovered_7d: 0,
        outlier_mask: outlier_mask.to_vec(),
    };

    if n_inliers_init < policy.min_obs {
        return Ok(reject(false, "too_few_inliers", f64::NAN));
    }
    if arc_days < policy.min_arc_days {
        return Ok(reject(false, "arc_too_short", f64::NAN));
    }

    let seed0 = [
        geometry.state[0],
        geometry.state[1],
        geometry.state[2],
        geometry.state[3],
        geometry.state[4],
        geometry.state[5],
        0.0_f64,
    ];
    let mut cur_mask = outlier_mask.to_vec();
    let mut solved = match solve_7d_lm_on_mask(
        propagator,
        &geometry,
        epoch_tdb,
        observed,
        observers,
        &cur_mask,
        seed0,
        policy,
        ephem_options,
        provider,
        translation,
    )? {
        Ok(s) => s,
        Err(reason) => return Ok(reject(true, reason, f64::NAN)),
    };
    let mut total_iters = solved.iterations;
    let mut n_recovered_7d = 0_usize;
    let mut chi2_6d_final = solved.chi2_init;

    let n_rejected_init = outlier_mask.iter().filter(|&&out| out).count();
    let init_snr = solved.theta[6].abs() / solved.cov_7x7[6 * 7 + 6].sqrt();
    if policy.max_recovery_passes > 0 && init_snr >= policy.recovery_min_snr && n_rejected_init > 0
    {
        let (all_terms, all_ra_dec) =
            build_7d_jacobian_terms(&geometry, observed, observers, provider, translation)?;
        let all_tdb_epochs: Vec<Epoch> = all_terms
            .times_mjd_tdb
            .iter()
            .map(|&t| mjd_epoch(t))
            .collect();
        let apparitions = cmc2003_apparitions(&mjd_utc, CMC2003_APPARITION_GAP_DAYS);
        let mut selected: Vec<bool> = cur_mask.iter().map(|&out| !out).collect();
        let mut mask_changed_any = false;

        for _pass in 0..policy.max_recovery_passes {
            let Ok(Some((r_all, _))) = eval_7d_nominal_residuals(
                propagator,
                &geometry,
                &solved.theta,
                &all_ra_dec,
                &all_terms,
                observers,
                ephem_options,
                provider,
                translation,
            ) else {
                break;
            };
            let Ok(Some(j_all)) = eval_7d_jacobian(
                propagator,
                &geometry,
                epoch_tdb,
                &solved.theta,
                &all_terms,
                &all_tdb_epochs,
                observers,
                ephem_options,
                provider,
                translation,
            ) else {
                break;
            };
            // Flatten nalgebra column-major (2N, 7) to row-major (2N, 7) for cmc2003.
            let mut jac_row_major = Vec::with_capacity(2 * n * 7);
            for row in 0..(2 * n) {
                for col in 0..7 {
                    jac_row_major.push(j_all[(row, col)]);
                }
            }
            let (chi2_all, _) = cmc2003_expected_residual_chi2_params(
                r_all.as_slice(),
                &jac_row_major,
                Some(&solved.cov_7x7),
                7,
                &selected,
                CMC2003_PSD_FLOOR_FRAC,
            )
            .map_err(PropagationError::InvalidRequest)?;
            let n_sel = selected.iter().filter(|&&k| k).count();
            let sel_res = cmc2003_select(
                &chi2_all,
                &selected,
                &apparitions,
                &Cmc2003SelectionOptions {
                    chi2_reject: CMC2003_CHI2_REJECT,
                    chi2_recover: CMC2003_CHI2_RECOVER,
                    chi2_frac: CMC2003_CHI2_FRAC,
                    max_rejected_fraction: CMC2003_MAX_REJECTED_FRACTION,
                    one_at_a_time: n_sel <= 6 * CMC2003_MIN_OBS,
                    min_obs: CMC2003_MIN_OBS,
                },
            )
            .map_err(PropagationError::InvalidRequest)?;
            if sel_res.n_rejected + sel_res.n_recovered == 0 {
                break;
            }
            n_recovered_7d += sel_res.n_recovered;
            selected = sel_res.selected;
            cur_mask = selected.iter().map(|&k| !k).collect();
            mask_changed_any = true;
            match solve_7d_lm_on_mask(
                propagator,
                &geometry,
                epoch_tdb,
                observed,
                observers,
                &cur_mask,
                solved.theta,
                policy,
                ephem_options,
                provider,
                translation,
            )? {
                Ok(next) => {
                    total_iters += next.iterations;
                    solved = next;
                }
                Err(_) => break,
            }
        }

        // Recompute the exact nested 6D optimum on the final recovered mask so
        // `delta_chi2 = chi2_6d - chi2_7d` compares nested models on identical rows.
        if mask_changed_any {
            let nested_cfg = WhitenedFitConfig {
                validate_covariance: false,
                ..WhitenedFitConfig::default()
            };
            if let Ok(nested_6d) = fit_orbit_whitened_barycentric(
                propagator,
                orbit,
                observed,
                observers,
                &cur_mask,
                &nested_cfg,
                ephem_options,
                provider,
                translation,
            ) {
                if nested_6d.fit_chi2.is_finite() {
                    chi2_6d_final = nested_6d.fit_chi2;
                }
            }
        }
    }

    let sigma_a2 = solved.cov_7x7[6 * 7 + 6].sqrt();
    let snr_a2 = solved.theta[6].abs() / sigma_a2;
    let delta_chi2 = chi2_6d_final - solved.chi2_7d;
    let dof = (2 * solved.n_inliers).saturating_sub(7).max(1) as f64;
    let reduced_chi2_7d = solved.chi2_7d / dof;
    let cap = physical_a2_acceptance_cap(h_v, snr_a2, policy);

    let (accepted, reject_reason) = if snr_a2 < policy.min_snr {
        (false, Some("a2_snr_below_threshold"))
    } else if delta_chi2 < policy.min_delta_chi2 {
        (false, Some("delta_chi2_below_threshold"))
    } else if solved.theta[6].abs() > cap {
        (false, Some("a2_exceeds_physical_bound"))
    } else {
        (true, None)
    };

    Ok(A2FitOutput {
        attempted: true,
        accepted,
        reject_reason,
        state: [
            solved.theta[0],
            solved.theta[1],
            solved.theta[2],
            solved.theta[3],
            solved.theta[4],
            solved.theta[5],
        ],
        a2_au_day2: solved.theta[6],
        sigma_a2_au_day2: sigma_a2,
        snr_a2,
        covariance_7x7: solved.cov_7x7,
        chi2_6d: chi2_6d_final,
        chi2_7d: solved.chi2_7d,
        delta_chi2,
        reduced_chi2_7d,
        num_obs: solved.n_inliers,
        iterations: total_iters,
        n_recovered_7d,
        outlier_mask: cur_mask,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::propagation::{
        CovariancePropagation, EpochPolicy, OrbitRow, PropagationInput, PropagationOptions,
        PropagationRequest, PropagationResult, PropagatorShard, RowOutput, StmRow,
        TwoBodyPropagator, TwoBodyShard,
    };
    use crate::translation::OriginTranslationProvider;
    use crate::{CovarianceBatch, CovarianceUnits, ObservatoryCode, SchemaError};

    struct NoopProvider;

    impl TimeScaleProvider for NoopProvider {
        fn rescale(
            &self,
            times: &TimeArray,
            new_scale: TimeScale,
        ) -> Result<TimeArray, SchemaError> {
            TimeArray::new(new_scale, times.epochs.clone())
        }
    }

    struct ZeroTranslationProvider;

    impl OriginTranslationProvider for ZeroTranslationProvider {
        fn origin_translation_vectors(
            &self,
            _origins: &OriginArray,
            _target_origin: &OriginId,
            _frame: Frame,
            times: &TimeArray,
        ) -> Result<Vec<[f64; 6]>, SchemaError> {
            Ok(vec![[0.0; 6]; times.len()])
        }
    }

    /// Minimal two-body + exact quadratic transverse `A2` synthetic propagator
    /// (`dr_t = 0.5 * a2 * (r^{-2}) * dt^2 * t_hat`, `dv_t = a2 * (r^{-2}) * dt * t_hat`)
    /// so we can validate 7D recovery, 7D `CMC2003` outlier recovery, and
    /// negative controls deterministically with zero external ephemeris assets.
    struct SyntheticYarkovskyPropagator {
        inner: TwoBodyPropagator,
    }

    struct SyntheticYarkovskyShard {
        inner: TwoBodyShard,
    }

    impl PropagatorShard for SyntheticYarkovskyShard {
        fn propagate_one(
            &mut self,
            orbit: OrbitRow<'_>,
            times: &[Epoch],
        ) -> PropagationResultValue<RowOutput> {
            self.inner.propagate_one(orbit, times)
        }
    }

    fn apply_synthetic_a2_shift(state: &mut [f64; 6], a2: f64, dt_days: f64) {
        if a2 == 0.0 || dt_days == 0.0 {
            return;
        }
        let r = (state[0] * state[0] + state[1] * state[1] + state[2] * state[2])
            .sqrt()
            .max(1e-6);
        let v = (state[3] * state[3] + state[4] * state[4] + state[5] * state[5])
            .sqrt()
            .max(1e-9);
        let g = 1.0 / (r * r);
        let dpos = 0.5 * a2 * g * dt_days * dt_days;
        let dvel = a2 * g * dt_days;
        for k in 0..3 {
            let t_hat = state[3 + k] / v;
            state[k] += dpos * t_hat;
            state[3 + k] += dvel * t_hat;
        }
    }

    impl Propagator for SyntheticYarkovskyPropagator {
        type Shard = SyntheticYarkovskyShard;

        fn supports_stm(&self) -> bool {
            true
        }

        fn supports_non_gravitational_parameters(&self) -> bool {
            true
        }

        fn integration_time_scale(&self) -> TimeScale {
            self.inner.integration_time_scale()
        }

        fn supports(&self, mode: CovariancePropagation) -> bool {
            self.inner.supports(mode)
        }

        fn create_shard(&self) -> Self::Shard {
            SyntheticYarkovskyShard {
                inner: self.inner.create_shard(),
            }
        }

        fn propagate(
            &self,
            request: &PropagationRequest<'_>,
            provider: &dyn TimeScaleProvider,
        ) -> PropagationResultValue<PropagationResult> {
            let PropagationInput::Orbits(orbits) = request.input else {
                return self.inner.propagate(request, provider);
            };
            let Some(ng) = orbits.non_gravitational_parameters.as_ref() else {
                return self.inner.propagate(request, provider);
            };
            let mut stripped = orbits.clone();
            stripped.non_gravitational_parameters = None;
            let stripped_req = PropagationRequest {
                input: PropagationInput::Orbits(&stripped),
                times: request.times,
                options: request.options.clone(),
                epoch_order: request.epoch_order.clone(),
            };
            let mut result = self.inner.propagate(&stripped_req, provider)?;
            let orbit_times = orbits
                .coordinates
                .times
                .as_ref()
                .expect("orbit times")
                .mjd_values();
            let target_times = request.times.mjd_values();
            let n_times = target_times.len();
            if let crate::CoordinateValues::Cartesian(vals) = &mut result.orbits.coordinates.values
            {
                for (row_idx, s) in vals.iter_mut().enumerate() {
                    let orbit_idx = row_idx / n_times;
                    let time_idx = row_idx % n_times;
                    let a2 = ng.a2[orbit_idx].unwrap_or(0.0);
                    let dt = target_times[time_idx] - orbit_times[orbit_idx];
                    apply_synthetic_a2_shift(s, a2, dt);
                }
            }
            Ok(result)
        }

        fn propagate_stm(
            &self,
            state: [f64; 6],
            non_gravitational: Option<NonGravitationalParametersRow>,
            epoch: Epoch,
            times: &[Epoch],
        ) -> PropagationResultValue<Vec<StmRow>> {
            let mut rows = self.inner.propagate_stm(state, None, epoch, times)?;
            let a2 = non_gravitational.and_then(|ng| ng.a2).unwrap_or(0.0);
            if a2 != 0.0 {
                let t0 = epoch.mjd();
                for (row, ep) in rows.iter_mut().zip(times) {
                    apply_synthetic_a2_shift(&mut row.state, a2, ep.mjd() - t0);
                }
            }
            Ok(rows)
        }
    }

    fn test_ephem_options() -> EphemerisOptions {
        EphemerisOptions {
            propagation: PropagationOptions {
                chunk_size: None,
                thread_limit: None,
                epoch_policy: EpochPolicy::CrossProduct,
                covariance: CovariancePropagation::None,
            },
            lt_tol: 1e-12,
            max_iter: 1_000,
            tol: 1e-15,
            stellar_aberration: false,
            max_lt_iter: 10,
            output_time_scale: TimeScale::Utc,
            include_aberrated_coordinates: false,
            photometry: Default::default(),
        }
    }

    fn synthetic_neo_dataset(
        true_a2: f64,
    ) -> (
        SyntheticYarkovskyPropagator,
        OrbitBatch,
        CoordinateBatch,
        ObserverBatch,
    ) {
        let prop = SyntheticYarkovskyPropagator {
            inner: TwoBodyPropagator::default(),
        };
        // Earth-like NEO state at MJD 58000 (q ~ 0.9 AU, a ~ 1.15 AU)
        let truth_state = [0.85, 0.45, 0.08, -0.011, 0.0155, 0.0022];
        let epoch = mjd_epoch(58_000.0);
        let truth_orbit = OrbitBatch::new(
            vec![OrbitId("neo".to_string())],
            vec![None],
            CoordinateBatch::cartesian(
                vec![truth_state],
                Frame::Ecliptic,
                OriginArray::repeat(OriginId::from_code("SUN"), 1),
                Some(TimeArray::new(TimeScale::Tdb, vec![epoch]).unwrap()),
                None,
            )
            .unwrap(),
        )
        .unwrap()
        .with_non_gravitational_parameters(yarkovsky_nongrav_batch(&[true_a2]))
        .unwrap();

        // 24 observations spanning 4,000 days (~11 years)
        let n = 24_usize;
        let obs_mjds: Vec<f64> = (0..n).map(|i| 56_000.0 + (i as f64) * 170.0).collect();
        let obs_epochs: Vec<Epoch> = obs_mjds.iter().map(|&t| mjd_epoch(t)).collect();
        let obs_states: Vec<[f64; 6]> = obs_mjds
            .iter()
            .map(|&t| {
                let ang = 2.0 * std::f64::consts::PI * (t - 58_000.0) / 365.25;
                [
                    ang.cos(),
                    ang.sin(),
                    0.0,
                    -0.0172 * ang.sin(),
                    0.0172 * ang.cos(),
                    0.0,
                ]
            })
            .collect();
        let observers = ObserverBatch::new(
            vec![ObservatoryCode("500".to_string()); n],
            CoordinateBatch::cartesian(
                obs_states,
                Frame::Ecliptic,
                OriginArray::repeat(OriginId::from_code("SUN"), n),
                Some(TimeArray::new(TimeScale::Utc, obs_epochs.clone()).unwrap()),
                None,
            )
            .unwrap(),
        )
        .unwrap();

        let ephem = generate_ephemeris_barycentric(
            &prop,
            &truth_orbit,
            &observers,
            &test_ephem_options(),
            &NoopProvider,
            &ZeroTranslationProvider,
        )
        .unwrap();
        let sph_pred = ephem.ephemeris.coordinates.values.spherical().unwrap();
        let sigma_deg = 0.001 / 3600.0;
        let mut sph = Vec::with_capacity(n);
        let mut cov = Vec::with_capacity(36 * n);
        for row in sph_pred {
            sph.push([f64::NAN, row[1], row[2], f64::NAN, f64::NAN, f64::NAN]);
            let cos_d = row[2].to_radians().cos().abs().max(1e-6);
            let s_ra = sigma_deg / cos_d;
            let mut c = [f64::NAN; 36];
            c[7] = s_ra * s_ra;
            c[8] = 0.0;
            c[13] = 0.0;
            c[14] = sigma_deg * sigma_deg;
            cov.extend_from_slice(&c);
        }
        let observed = CoordinateBatch::spherical(
            sph,
            Frame::Equatorial,
            OriginArray::repeat(OriginId::from_code("SUN"), n),
            Some(TimeArray::new(TimeScale::Utc, obs_epochs).unwrap()),
            Some(
                CovarianceBatch::new(
                    n,
                    6,
                    cov,
                    CovarianceUnits::Coordinate(crate::CoordinateRepresentation::Spherical),
                )
                .unwrap(),
            ),
        )
        .unwrap();
        let seed_orbit = OrbitBatch::new(
            vec![OrbitId("neo".to_string())],
            vec![None],
            CoordinateBatch::cartesian(
                vec![truth_state],
                Frame::Ecliptic,
                OriginArray::repeat(OriginId::from_code("SUN"), 1),
                Some(TimeArray::new(TimeScale::Tdb, vec![epoch]).unwrap()),
                None,
            )
            .unwrap(),
        )
        .unwrap();
        (prop, seed_orbit, observed, observers)
    }

    #[test]
    fn recovers_yarkovsky_a2_and_recovers_6d_rejected_outliers() {
        let true_a2 = -3.0e-14;
        let (prop, seed_orbit, observed, observers) = synthetic_neo_dataset(true_a2);
        // Simulate 6D Cmc2003 having rejected the 3 earliest observations due to Yarkovsky drift.
        let mut mask = vec![false; observed.len()];
        mask[0] = true;
        mask[1] = true;
        mask[2] = true;

        let out = fit_orbit_7d_a2_barycentric(
            &prop,
            &seed_orbit,
            &observed,
            &observers,
            &mask,
            Some(20.2),
            &A2FitAcceptancePolicy::default(),
            &test_ephem_options(),
            &NoopProvider,
            &ZeroTranslationProvider,
        )
        .unwrap();
        assert!(out.attempted);
        assert!(
            out.accepted,
            "expected accepted, got {:?}",
            out.reject_reason
        );
        assert!(
            (out.a2_au_day2 - true_a2).abs() < 1e-16,
            "a2={:e} true={:e}",
            out.a2_au_day2,
            true_a2
        );
        assert!(out.snr_a2 > 5.0, "snr={}", out.snr_a2);
        assert!(out.delta_chi2 > 25.0, "delta_chi2={}", out.delta_chi2);
        assert_eq!(out.n_recovered_7d, 3);
        assert!(out.outlier_mask.iter().all(|&o| !o));
    }

    #[test]
    fn rejects_zero_a2_control_and_unphysical_large_mba_a2() {
        let (prop0, seed0, obs0, obsv0) = synthetic_neo_dataset(0.0);
        let mask0 = vec![false; obs0.len()];
        let out0 = fit_orbit_7d_a2_barycentric(
            &prop0,
            &seed0,
            &obs0,
            &obsv0,
            &mask0,
            Some(10.0),
            &A2FitAcceptancePolicy::default(),
            &test_ephem_options(),
            &NoopProvider,
            &ZeroTranslationProvider,
        )
        .unwrap();
        assert!(out0.attempted);
        assert!(!out0.accepted);
        assert_eq!(out0.reject_reason, Some("a2_snr_below_threshold"));

        // Unphysically large A2 for a huge H=8 MBA (D ~ 90 km) must fail physical bound
        // when below the active-asteroid high-SNR threshold (test with explicit cap policy).
        let (prop_big, seed_big, obs_big, obsv_big) = synthetic_neo_dataset(5.0e-13);
        let mask_big = vec![false; obs_big.len()];
        let strict_policy = A2FitAcceptancePolicy {
            max_active_a2_high_snr: 1.0e-14,
            ..A2FitAcceptancePolicy::default()
        };
        let out_big = fit_orbit_7d_a2_barycentric(
            &prop_big,
            &seed_big,
            &obs_big,
            &obsv_big,
            &mask_big,
            Some(8.0),
            &strict_policy,
            &test_ephem_options(),
            &NoopProvider,
            &ZeroTranslationProvider,
        )
        .unwrap();
        assert!(out_big.attempted);
        assert!(!out_big.accepted);
        assert_eq!(out_big.reject_reason, Some("a2_exceeds_physical_bound"));
    }

    #[test]
    fn physical_a2_prior_scales_with_h_and_zeroes_beyond_1p5_au() {
        let s_small = physical_a2_prior_sigma_au_day2(Some(22.0), 1.0);
        let s_large = physical_a2_prior_sigma_au_day2(Some(16.0), 1.0);
        assert!(s_small > s_large * 10.0);
        assert_eq!(physical_a2_prior_sigma_au_day2(Some(20.0), 2.5), 0.0);
    }
}
