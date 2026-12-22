#![allow(clippy::too_many_arguments)]

use adam_core_rs_autodiff::Dual;
use rayon::prelude::*;

pub mod types;
pub use types::{
    convert_mu_km3_s2_to_au3_day2, naif_origin_name, origin_code_mu_au3_day2, origin_mu_au3_day2,
    solar_system_barycenter_mu_au3_day2, ArrowSchemaExport, CoordinateBatch,
    CoordinateRepresentation, CoordinateValues, CovarianceBatch, CovarianceUnits, EphemerisBatch,
    Epoch, Frame as DataFrame, IntoNestedRecordBatch, IntoRecordBatch,
    NonGravitationalParametersBatch, NonGravitationalParametersRow, ObjectId, ObservatoryCode,
    ObserverBatch, OrbitBatch, OrbitId, OrbitVariantBatch, OriginArray, OriginId,
    PhysicalParametersBatch, SchemaError, TimeArray, TimeScale, TimeScaleProvider,
    TryFromNestedRecordBatch, TryFromRecordBatch, Validity, VariantId, J2000_TDB_MJD, KM_PER_AU,
    NANOS_PER_DAY, SECONDS_PER_DAY, TAI_TT_NANOS,
};

pub mod ades_io;
pub use ades_io::{ades_angular_covariance_flat, ades_string_to_observations, ades_to_string};

pub mod bandpasses;
pub use bandpasses::{
    bandpass_data, clear_custom_templates, read_bandpass_parquet_batches, register_custom_template,
    BandpassData,
};

pub mod healpix;

pub mod efcc18;
pub use efcc18::{
    compute_efcc18_corrections, efcc18_catalog_code, efcc18_catalog_column, efcc18_catalog_columns,
    efcc18_debias_positions, is_efcc18_covered, ra_dec_to_healpix, read_efcc18_bias_version,
    Efcc18BiasTable, EFCC18_ARCHIVE_URL, EFCC18_BIAS_DAT_SHA256, EFCC18_BIAS_VERSION,
    EFCC18_CATALOG_CODES, EFCC18_JPL_UNDEBIASED_ASTCATS, EFCC18_NSIDE, EFCC18_N_CATALOGS,
    EFCC18_N_COMPONENTS, EFCC18_N_TILES, MPC_ASTCAT_TO_EFCC18,
};

pub mod observation_uncertainty;
pub use observation_uncertainty::{
    BiasTable, BiasTableRow, CalibratedDetectionAstrometry, Efcc18DebiasModel,
    EmpiricalCovarianceMode, EmpiricalCovarianceModel, NightBatchDeweightingModel,
    ObservationUncertaintyModel, OrbitDeterminationAstrometry, PerDetectionAstrometryCalibrator,
    PerformanceWeightedModel, RawDetectionAstrometry, SigmaFloorModel,
};
mod od_algorithms;
mod od_batch;
mod od_config;

/// Rust-owned Core 0.9 orbit-determination configuration boundary.
pub mod od {
    pub use crate::od_batch::{
        plan_associations, plan_orbit_members, AssociationGroup, OrbitMemberGroup,
    };
    pub use crate::od_config::{
        EvaluationConfig, IodRunConfig, IodStageConfig, ObservationPipeline, ObservationTransform,
        OdConfig, OdConfigError, RefinementRunConfig, ResidualCovarianceOperation,
        ResourceBindings, ResourceProblem, ResourceRequirement, ResourceSlot,
        ResourceValidationError, ValidatedResourceIdentity,
    };
    pub use crate::propagation::apply_configured_observation_pipeline;

    /// Advanced one-group numerical kernels for custom native Rust predictors.
    ///
    /// These functions omit canonical grouping, resource/provider preflight,
    /// provenance, typed continuation, and batch failure-envelope policy. Use
    /// `adam_core::{run_iod, run_od, refine, evaluate_orbits}` for complete
    /// canonical workflows.
    pub mod algorithms {
        pub use crate::od_algorithms::{
            prepare_observations, refine_prepared_orbit, solve_prepared_iod, PreparedObservations,
        };
    }

    /// Immutable predefined complete configurations.
    pub mod profiles {
        pub use crate::od_config::{
            OdProfile, ProfileIdentity, ASTEROID_INSTITUTE_OD_V1, CORE_OD_V1, EFCC18_BIAS_RESOURCE,
            V2_FULL_RESOURCE, V2_SIGMA_FILL_RESOURCE,
        };
    }
}

pub use od_config::{
    EvaluationConfig, IodRunConfig, IodStageConfig, ObservationPipeline, ObservationTransform,
    OdConfig, OdConfigError, OdProfile, ProfileIdentity, RefinementRunConfig,
    ResidualCovarianceOperation, ResourceBindings, ResourceProblem, ResourceRequirement,
    ResourceSlot, ResourceValidationError, ValidatedResourceIdentity, ASTEROID_INSTITUTE_OD_V1,
    CORE_OD_V1, EFCC18_BIAS_RESOURCE, V2_FULL_RESOURCE, V2_SIGMA_FILL_RESOURCE,
};

pub mod veres2017;
pub use veres2017::{
    SigmaFillModel, VeresFloorModel, VeresReplaceModel, VeresSigmaLookup, VeresSigmaRow,
};

pub mod cmc2003;
pub use cmc2003::{
    cmc2003_apparitions, cmc2003_expected_residual_chi2, cmc2003_expected_residual_chi2_params,
    cmc2003_select, Cmc2003Flag, Cmc2003Selection, Cmc2003SelectionOptions,
    CMC2003_APPARITION_GAP_DAYS, CMC2003_CHI2_FRAC, CMC2003_CHI2_RECOVER, CMC2003_CHI2_REJECT,
    CMC2003_MAX_ITERATIONS, CMC2003_MAX_REJECTED_FRACTION, CMC2003_MIN_OBS, CMC2003_PSD_FLOOR_FRAC,
};

pub mod differential_correction;
pub use differential_correction::{
    observation_whitening_matrices, robust_cost, robust_jacobian_scale, robust_weights,
    validate_loss, whiten_residual_pairs, whitened_2body_jacobian, whitened_2body_model_angles,
    LossType, TwoBodyJacobianTerms, TwoBodyModelConfig, WhiteningError, HUBER_F_SCALE_DEFAULT,
};

pub mod mpc_designations;
pub use mpc_designations::MpcDesignationError;

pub mod local_frames;
pub mod oem_io;
pub use oem_io::{oem_parse_kvn, oem_to_kvn, OemCovarianceRecord};

pub mod openspace;
pub use openspace::{openspace_create_initialization, openspace_lua_to_string};

pub mod query;
pub use query::{
    horizons_elements_normalize_json, horizons_ephemeris_normalize_json,
    horizons_vectors_normalize_json, neocc_parse_oef_json, sbdb_normalize_payloads_json,
    scout_normalize_orbits_json,
};

pub mod observations;
pub use observations::{
    AdesObservationBatch, AssociationBatch, ExposureBatch, PhotometryBatch,
    PointSourceDetectionBatch, SourceCatalogBatch, TimeColumn,
};

pub mod obs80;
pub use obs80::{
    optical_obs80_record_batch, parse_optical_obs80_file, parse_optical_obs80_line, Obs80Error,
    OpticalObs80Record,
};

pub mod trajectory;
pub use trajectory::{
    trajectory_mjd, trajectory_object_ids, trajectory_segment_index, validate_trajectory,
    TrajectoryData,
};

pub mod rotation_period;
pub use rotation_period::{
    alias_bucket as rotation_alias_bucket, estimate_rotation_period,
    estimate_rotation_period_best_apparition, estimate_rotation_period_grouped,
    harmonic_adjusted_error_pct as rotation_harmonic_adjusted_error_pct,
    near_day_alias as rotation_near_day_alias, relative_error_pct as rotation_relative_error_pct,
    within_tolerance as rotation_within_tolerance, RotationPeriodConfig, RotationPeriodEstimate,
    RotationPeriodInput, HARMONIC_FACTORS as ROTATION_HARMONIC_FACTORS,
};

pub mod generic;
pub use generic::{
    cartesian_to_cometary6, cartesian_to_geodetic6, cartesian_to_keplerian6,
    cartesian_to_spherical6, cometary_to_cartesian6, keplerian_to_cartesian6,
    rotate_ecliptic_to_equatorial6, rotate_equatorial_to_ecliptic6, spherical_to_cartesian6,
};

pub mod propagate;
pub mod propagation;
pub use propagation::{
    candidate_orbit_batch, cmc2003_fit_barycentric, estimate_diameter_km_from_h, evaluate_orbit,
    fit_orbit_7d_a2_barycentric, fit_orbit_whitened_barycentric, iod_fit,
    iterative_fit_barycentric, max_outliers, physical_a2_prior_sigma_au_day2, symmetric_eigen_6x6,
    yarkovsky_nongrav_batch, yarkovsky_nongrav_row, A2FitAcceptancePolicy, A2FitOutput,
    AstrometrySnapshot, Cmc2003FitConfig, Cmc2003FitOutput, CovarianceValidation,
    IodCandidateFailure, IterativeFitConfig, IterativeFitOutput, JacobianMethod, OrbitGeometry,
    RefinedOutput, RefinementConfig, WhitenedFitConfig, WhitenedFitOutput, DELTA_CHI2_WINDOW,
};
pub use propagation::{
    generate_ephemeris, generate_ephemeris_barycentric, generate_ephemeris_translated,
    CovariancePropagation, EphemerisDiagnostics, EphemerisFailureCode, EphemerisOptions,
    EphemerisPhotometryOptions, EphemerisResult, EphemerisRowDiagnostic, EpochOrder, EpochPolicy,
    OrbitRow, PropagationConvergence, PropagationConvergenceStatus, PropagationDiagnostics,
    PropagationError, PropagationFailureCode, PropagationOptions, PropagationRequest,
    PropagationResult, PropagationResultValue, Propagator, PropagatorShard, RowOutput,
    TwoBodyPropagator, TwoBodyPropagatorConfig, TwoBodyShard,
};
pub mod tisserand;
pub use tisserand::tisserand_parameter_flat;

pub mod classification;
pub use classification::classify_orbits_flat;

pub mod chi2;
pub use chi2::{calculate_chi2_flat, Chi2Error};

pub mod residuals;
pub use residuals::{
    chi2_survival, compute_residuals_chi2_flat, ResidualsChi2Output, ResidualsError,
};

pub mod weighted;
pub use weighted::{
    weighted_covariance_flat, weighted_covariance_flat_with_periodic_dimension, weighted_mean_flat,
};

pub mod variant_sampling;
pub use variant_sampling::{
    collapse_propagated_variants_to_orbits, collapse_variant_ephemeris,
    create_monte_carlo_orbit_variants, create_sampled_orbit_variants,
    create_sampled_orbit_variants_with_nongrav, create_sigma_point_orbit_variants,
    sample_coordinate_covariances_flat, sample_covariance_random_flat,
    sample_covariance_sigma_points_flat, OrbitVariantSamples, OrbitVariantSamplingMethod,
};

pub mod translation;
pub use translation::{
    deduplicated_origin_translation_vectors, normalize_coordinates_to, rotate_coordinates_to_frame,
    translate_coordinates_to_origin, OriginTranslationProvider,
};

pub mod abs_mag;
pub use abs_mag::{fit_absolute_magnitude_grouped, fit_absolute_magnitude_rows, AbsMagFit};

pub mod spherical_resid;
pub use spherical_resid::{
    apply_cosine_latitude_correction_flat, bound_longitude_residuals_flat, bound_longitude_value,
};

pub use propagate::{
    apply_lagrange_coefficients, calc_chi, calc_chi_with_init, calc_lagrange_coefficients,
    calc_stumpff, propagate_2body_along_arc, propagate_2body_along_arc_with_diagnostics,
    propagate_2body_arc_batch_flat6, propagate_2body_flat6, propagate_2body_row,
    propagate_2body_row_with_diagnostics, propagate_2body_with_covariance_flat6,
    propagate_2body_with_covariance_row, propagate_2body_with_covariance_row_with_diagnostics,
    ChiConvergence, ChiConvergenceStatus, OrbitConstants,
};

pub mod ephemeris;
pub use ephemeris::{
    add_light_time_batch_flat, add_light_time_row, apply_stellar_aberration_row,
    generate_ephemeris_2body_flat6, generate_ephemeris_2body_row,
    generate_ephemeris_2body_with_covariance_flat6, C_AU_PER_DAY, DEFAULT_MAX_LT_ITER,
};

#[cfg(target_os = "macos")]
mod c2k_macos;

pub mod photometry;
pub use photometry::{
    calculate_apparent_magnitude_v_and_phase_angle_flat,
    calculate_apparent_magnitude_v_and_phase_angle_into, calculate_apparent_magnitude_v_flat,
    calculate_apparent_magnitude_v_into, calculate_phase_angle_flat, calculate_phase_angle_into,
    predict_magnitudes_bandpass_flat, predict_magnitudes_bandpass_into,
};

/// Rayon chunk size for cheap 6-column coordinate conversions.
///
/// Per-row dispatch dominates kernels such as Cartesian <-> spherical at
/// n~=2000, so each Rayon task gets a block of rows instead of one row.
const COORD_CHUNK_ROWS: usize = 1024;
const COORD_CHUNK_FLAT6: usize = COORD_CHUNK_ROWS * 6;
const COORD_CHUNK_KEPLERIAN13: usize = COORD_CHUNK_ROWS * 13;

/// Avoid Rayon scheduling jitter for small batches where the per-row math is
/// cheaper than work-stealing overhead. The canonical baseline gates
/// (`parity_main --speed-n 2000` and `rust-parity-speed-cold`) currently use
/// n=2000; re-sweep this threshold if that gate size rises above roughly 4k
/// rows.
const COORD_SERIAL_THRESHOLD_ROWS: usize = 4096;

pub mod lambert;
pub use lambert::{izzo_lambert, izzo_lambert_batch_flat, porkchop_grid_flat};

pub mod coordinate_frame;
pub mod moid;
mod moid_distlink;
pub mod orbit_least_squares;
pub mod orbit_propagation;
pub use moid::{calculate_moid, calculate_moid_batch, MoidBatchError, MoidError};
pub use orbit_least_squares::{fit_orbit_2body_least_squares, LeastSquaresConfig, LeastSquaresFit};

// Canonical legacy-named surface aliases. These bare names match the legacy
// public API 1:1 and are the canonical Rust surface; the `_flat6` suffix on the
// underlying helpers documents the flattened-6 row layout (6 f64 per row,
// row-major). New code should prefer the bare names.
pub use self::{
    cartesian_to_cometary_flat6 as cartesian_to_cometary,
    cartesian_to_geodetic_flat6 as cartesian_to_geodetic,
    cartesian_to_keplerian_flat6 as cartesian_to_keplerian,
    cartesian_to_spherical_flat6 as cartesian_to_spherical,
    cometary_to_cartesian_flat6 as cometary_to_cartesian,
    keplerian_to_cartesian_flat6 as keplerian_to_cartesian,
    spherical_to_cartesian_flat6 as spherical_to_cartesian,
};

pub fn cartesian_to_cometary_flat6(flat_coords: &[f64], t0: &[f64], mu: &[f64]) -> Vec<f64> {
    assert_eq!(
        flat_coords.len() % 6,
        0,
        "flat_coords length must be a multiple of 6",
    );
    let n = flat_coords.len() / 6;
    assert_eq!(t0.len(), n, "t0 length must match coords rows");
    assert_eq!(mu.len(), n, "mu length must match coords rows");
    let mut out = vec![0.0_f64; flat_coords.len()];

    #[cfg(target_os = "macos")]
    if n >= c2k_macos::C2K_MACOS_MIN_ROWS {
        c2k_macos::cartesian_to_cometary_flat6_into(flat_coords, t0, mu, &mut out);
        return out;
    }

    out.par_chunks_mut(6).enumerate().for_each(|(i, dst)| {
        let base = i * 6;
        let row = [
            flat_coords[base],
            flat_coords[base + 1],
            flat_coords[base + 2],
            flat_coords[base + 3],
            flat_coords[base + 4],
            flat_coords[base + 5],
        ];
        let converted = cartesian_to_cometary6::<f64>(&row, t0[i], mu[i]);
        dst.copy_from_slice(&converted);
    });
    out
}

pub fn cometary_to_cartesian_flat6(
    flat_coords: &[f64],
    t0: &[f64],
    mu: &[f64],
    max_iter: usize,
    tol: f64,
) -> Vec<f64> {
    assert_eq!(
        flat_coords.len() % 6,
        0,
        "flat_coords length must be a multiple of 6",
    );
    let n = flat_coords.len() / 6;
    assert_eq!(t0.len(), n, "t0 length must match coords rows");
    assert_eq!(mu.len(), n, "mu length must match coords rows");
    let mut out = vec![0.0_f64; flat_coords.len()];
    out.par_chunks_mut(6).enumerate().for_each(|(i, dst)| {
        let base = i * 6;
        let row = [
            flat_coords[base],
            flat_coords[base + 1],
            flat_coords[base + 2],
            flat_coords[base + 3],
            flat_coords[base + 4],
            flat_coords[base + 5],
        ];
        let converted = cometary_to_cartesian6::<f64>(&row, t0[i], mu[i], max_iter, tol);
        dst.copy_from_slice(&converted);
    });
    out
}

pub const TWO_PI: f64 = std::f64::consts::PI * 2.0;
pub const RAD2DEG: f64 = 180.0 / std::f64::consts::PI;

#[inline]
pub fn normalize_lon_rad(lon: f64) -> f64 {
    if lon < 0.0 {
        lon + TWO_PI
    } else {
        lon
    }
}

pub fn calc_period(a: f64, mu: f64) -> f64 {
    if a < 0.0 {
        f64::INFINITY
    } else {
        TWO_PI * (a * a * a / mu).sqrt()
    }
}

pub fn calc_periapsis_distance(a: f64, e: f64) -> f64 {
    a * (1.0 - e)
}

pub fn calc_apoapsis_distance(a: f64, e: f64) -> f64 {
    if e >= 1.0 {
        f64::INFINITY
    } else {
        a * (1.0 + e)
    }
}

pub fn calc_semi_major_axis(q: f64, e: f64) -> f64 {
    q / (1.0 - e)
}

pub fn calc_semi_latus_rectum(a: f64, e: f64) -> f64 {
    a * (1.0 - e * e)
}

pub fn calc_mean_motion(a: f64, mu: f64) -> f64 {
    let abs_a = a.abs();
    (mu / (abs_a * abs_a * abs_a)).sqrt()
}

pub fn calc_mean_motion_batch(a: &[f64], mu: &[f64]) -> Vec<f64> {
    assert_eq!(a.len(), mu.len(), "a and mu must have the same length");
    let mut out = vec![0.0_f64; a.len()];
    // Scalar-multiply instead of `.powi(3)` gives the compiler a clean
    // auto-vectorizable inner loop. Rayon parallelism doesn't help here
    // (the per-element work is ~5 flops, dwarfed by memory traffic —
    // thread-sync overhead dominates). At realistic call-site sizes
    // (1..~100k rows), this path beats JAX's XLA kernel by 1.5-7x; at
    // very large N (~400k+) XLA's SIMD width wins on memory-bandwidth
    // streaming, but that regime is not representative of production
    // gaussIOD/Keplerian.n call patterns.
    for ((o, &ai), &mi) in out.iter_mut().zip(a).zip(mu) {
        *o = calc_mean_motion(ai, mi);
    }
    out
}

const OBLIQUITY_COS: f64 = 0.9174820620691818_f64;
const OBLIQUITY_SIN: f64 = 0.39777715593191365_f64;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Frame {
    Ecliptic,
    Equatorial,
    Itrf93,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Representation {
    Cartesian,
    Spherical,
    Geodetic,
    Keplerian,
    Cometary,
}

/// Apply the representation-in -> cartesian(frame_in) -> cartesian(frame_out) -> representation-out
/// chain with `T: Scalar` so the same body is reused both for f64 value evaluation and
/// Dual<6> Jacobian extraction. `mu_in` applies while converting the input
/// representation to Cartesian; `mu_out` applies after any origin shift while
/// converting Cartesian to the output representation.
fn transform_chain<T: adam_core_rs_autodiff::Scalar>(
    coords: [T; 6],
    rep_in: Representation,
    rep_out: Representation,
    frame_in: Frame,
    frame_out: Frame,
    t0: T,
    mu_in: T,
    mu_out: T,
    a: f64,
    f: f64,
    max_iter: usize,
    tol: f64,
    translation: Option<[T; 6]>,
) -> [T; 6] {
    let cart_in = match rep_in {
        Representation::Cartesian => coords,
        Representation::Spherical => spherical_to_cartesian6::<T>(&coords),
        Representation::Keplerian => keplerian_to_cartesian6::<T>(&coords, mu_in, max_iter, tol),
        Representation::Cometary => cometary_to_cartesian6::<T>(&coords, t0, mu_in, max_iter, tol),
        Representation::Geodetic => {
            // geodetic as input is not a supported rep-in for transforms in this pipeline
            // (matches legacy): mirror parse-level rejection by returning NaN.
            [T::from_f64(f64::NAN); 6]
        }
    };

    // Translation is a constant offset applied in the input frame (origin
    // change, covariance-invariant). The Jacobian wrt input state is the
    // identity, so the downstream J @ Σ @ J^T accumulates nothing for this
    // step — we just add the offset to the state.
    let cart_translated = if let Some(v) = translation {
        [
            cart_in[0] + v[0],
            cart_in[1] + v[1],
            cart_in[2] + v[2],
            cart_in[3] + v[3],
            cart_in[4] + v[4],
            cart_in[5] + v[5],
        ]
    } else {
        cart_in
    };

    let cart_out_frame = if frame_in == frame_out {
        cart_translated
    } else {
        match (frame_in, frame_out) {
            (Frame::Equatorial, Frame::Ecliptic) => {
                rotate_equatorial_to_ecliptic6::<T>(&cart_translated)
            }
            (Frame::Ecliptic, Frame::Equatorial) => {
                rotate_ecliptic_to_equatorial6::<T>(&cart_translated)
            }
            _ => [T::from_f64(f64::NAN); 6],
        }
    };

    match rep_out {
        Representation::Cartesian => cart_out_frame,
        Representation::Spherical => cartesian_to_spherical6::<T>(&cart_out_frame),
        Representation::Geodetic => cartesian_to_geodetic6::<T>(&cart_out_frame, a, f),
        Representation::Keplerian => {
            // Legacy returns (a, e, i, raan, ap, M) — 6 elements.
            cartesian_to_keplerian6::<T>(&cart_out_frame, mu_out)
        }
        Representation::Cometary => cartesian_to_cometary6::<T>(&cart_out_frame, t0, mu_out),
    }
}

/// Compute the 6-element output row AND its 6x6 Jacobian in a single Dual<6> pass.
///
/// The Jacobian rows correspond to output components; columns correspond to input
/// components. `jacobian[i][j] = d out_i / d in_j`.
pub fn transform_row_with_jacobian(
    coords: [f64; 6],
    rep_in: Representation,
    rep_out: Representation,
    frame_in: Frame,
    frame_out: Frame,
    t0: f64,
    mu_in: f64,
    mu_out: f64,
    a: f64,
    f: f64,
    max_iter: usize,
    tol: f64,
    translation: Option<[f64; 6]>,
) -> ([f64; 6], [[f64; 6]; 6]) {
    let seeded: [Dual<6>; 6] = Dual::seed(coords);
    let t0_d = Dual::<6>::constant(t0);
    let mu_in_d = Dual::<6>::constant(mu_in);
    let mu_out_d = Dual::<6>::constant(mu_out);
    let translation_d = translation.map(|v| {
        [
            Dual::<6>::constant(v[0]),
            Dual::<6>::constant(v[1]),
            Dual::<6>::constant(v[2]),
            Dual::<6>::constant(v[3]),
            Dual::<6>::constant(v[4]),
            Dual::<6>::constant(v[5]),
        ]
    });
    let out = transform_chain::<Dual<6>>(
        seeded,
        rep_in,
        rep_out,
        frame_in,
        frame_out,
        t0_d,
        mu_in_d,
        mu_out_d,
        a,
        f,
        max_iter,
        tol,
        translation_d,
    );
    let mut values = [0.0_f64; 6];
    let mut jac = [[0.0_f64; 6]; 6];
    for (i, row) in jac.iter_mut().enumerate() {
        values[i] = out[i].re;
        for (j, dst) in row.iter_mut().enumerate() {
            *dst = out[i].du[j];
        }
    }
    (values, jac)
}

/// Batch variant: compute propagated covariances `J @ Σ @ J^T` per row in parallel.
///
/// `covariance_in` is a flattened `[N * 36]` buffer (row-major 6x6 per entry).
/// Rows with any NaN in their input covariance propagate NaN through the entire
/// output covariance row (no Jacobian evaluation is performed for those rows).
/// State values are still transformed normally. This mirrors the legacy
/// JAX/NumPy `J @ Sigma @ J.T` behavior where a single NaN covariance cell
/// contaminates the whole product, and intentionally differs from the
/// Cartesian rotation kernel's legacy zero-fill/restore mask policy.
/// Returns `(coords_out_flat, cov_out_flat)`.
#[allow(clippy::too_many_arguments)]
pub fn transform_with_covariance_flat6(
    coords_flat: &[f64],
    covariance_flat: &[f64],
    rep_in: Representation,
    rep_out: Representation,
    frame_in: Frame,
    frame_out: Frame,
    t0: &[f64],
    mu_in: &[f64],
    mu_out: &[f64],
    a: f64,
    f: f64,
    max_iter: usize,
    tol: f64,
    translation_flat: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>) {
    assert_eq!(
        coords_flat.len() % 6,
        0,
        "coords_flat length must be a multiple of 6"
    );
    let n = coords_flat.len() / 6;
    assert_eq!(
        covariance_flat.len(),
        n * 36,
        "covariance_flat length must be N * 36 for coords shape (N, 6)"
    );
    assert_eq!(t0.len(), n, "t0 length must match coords rows");
    assert_eq!(mu_in.len(), n, "mu_in length must match coords rows");
    assert_eq!(mu_out.len(), n, "mu_out length must match coords rows");
    if let Some(t) = translation_flat {
        assert_eq!(
            t.len(),
            n * 6,
            "translation_flat length must be N * 6 for coords shape (N, 6)"
        );
    }

    let mut coords_out = vec![0.0_f64; n * 6];
    let mut cov_out = vec![0.0_f64; n * 36];

    coords_out
        .par_chunks_mut(6)
        .zip(cov_out.par_chunks_mut(36))
        .enumerate()
        .for_each(|(i, (coords_dst, cov_dst))| {
            let base = i * 6;
            let row = [
                coords_flat[base],
                coords_flat[base + 1],
                coords_flat[base + 2],
                coords_flat[base + 3],
                coords_flat[base + 4],
                coords_flat[base + 5],
            ];
            let cov_base = i * 36;
            let cov_slice = &covariance_flat[cov_base..cov_base + 36];
            let cov_has_nan = cov_slice.iter().any(|v| v.is_nan());

            let translation_row: Option<[f64; 6]> = translation_flat.map(|t| {
                let tb = i * 6;
                [t[tb], t[tb + 1], t[tb + 2], t[tb + 3], t[tb + 4], t[tb + 5]]
            });

            if cov_has_nan {
                // Preserve the legacy covariance-transform NaN contract:
                // `J @ Sigma @ J.T` with any NaN in Sigma yields an all-NaN
                // covariance row. The state transform itself is independent
                // of Sigma, so compute values through the f64 fast path.
                let values = match rep_in {
                    Representation::Cartesian
                    | Representation::Spherical
                    | Representation::Keplerian
                    | Representation::Cometary
                    | Representation::Geodetic => transform_chain::<f64>(
                        row,
                        rep_in,
                        rep_out,
                        frame_in,
                        frame_out,
                        t0[i],
                        mu_in[i],
                        mu_out[i],
                        a,
                        f,
                        max_iter,
                        tol,
                        translation_row,
                    ),
                };
                coords_dst.copy_from_slice(&values);
                for c in cov_dst.iter_mut() {
                    *c = f64::NAN;
                }
                return;
            }

            let (values, jac) = transform_row_with_jacobian(
                row,
                rep_in,
                rep_out,
                frame_in,
                frame_out,
                t0[i],
                mu_in[i],
                mu_out[i],
                a,
                f,
                max_iter,
                tol,
                translation_row,
            );
            coords_dst.copy_from_slice(&values);

            // cov_out = J * Σ * J^T
            // Compute M = J * Σ (6x6) then cov_out = M * J^T.
            let mut m = [[0.0_f64; 6]; 6];
            for ii in 0..6 {
                for jj in 0..6 {
                    let mut s = 0.0_f64;
                    for kk in 0..6 {
                        s += jac[ii][kk] * cov_slice[kk * 6 + jj];
                    }
                    m[ii][jj] = s;
                }
            }
            for ii in 0..6 {
                for jj in 0..6 {
                    let mut s = 0.0_f64;
                    for kk in 0..6 {
                        s += m[ii][kk] * jac[jj][kk];
                    }
                    cov_dst[ii * 6 + jj] = s;
                }
            }
        });

    (coords_out, cov_out)
}

/// Transform an arbitrary solved-state covariance whose first six dimensions
/// are coordinates and whose remaining dimensions are invariant model
/// parameters (currently A1/A2/A3). The full Jacobian is block diagonal
/// `diag(J_coordinates, I_parameters)`, preserving coordinate/parameter cross
/// covariance. The 6D path delegates to the established kernel verbatim.
#[allow(clippy::too_many_arguments)]
pub fn transform_with_covariance_flat(
    coords_flat: &[f64],
    covariance_flat: &[f64],
    dimension: usize,
    rep_in: Representation,
    rep_out: Representation,
    frame_in: Frame,
    frame_out: Frame,
    t0: &[f64],
    mu_in: &[f64],
    mu_out: &[f64],
    a: f64,
    f: f64,
    max_iter: usize,
    tol: f64,
    translation_flat: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>) {
    assert!(dimension >= 6, "covariance dimension must be at least 6");
    if dimension == 6 {
        return transform_with_covariance_flat6(
            coords_flat,
            covariance_flat,
            rep_in,
            rep_out,
            frame_in,
            frame_out,
            t0,
            mu_in,
            mu_out,
            a,
            f,
            max_iter,
            tol,
            translation_flat,
        );
    }
    let rows = coords_flat.len() / 6;
    assert_eq!(
        covariance_flat.len(),
        rows * dimension * dimension,
        "covariance_flat length must be N * dimension * dimension"
    );
    let mut values_out = vec![0.0; rows * 6];
    let mut covariance_out = vec![0.0; covariance_flat.len()];
    values_out
        .par_chunks_mut(6)
        .zip(covariance_out.par_chunks_mut(dimension * dimension))
        .enumerate()
        .for_each(|(row_index, (values_dst, covariance_dst))| {
            let coordinate_start = row_index * 6;
            let coordinates: [f64; 6] = coords_flat[coordinate_start..coordinate_start + 6]
                .try_into()
                .expect("coordinate row has six elements");
            let translation: Option<[f64; 6]> = translation_flat.map(|values| {
                values[coordinate_start..coordinate_start + 6]
                    .try_into()
                    .expect("translation row has six elements")
            });
            let covariance_start = row_index * dimension * dimension;
            let covariance =
                &covariance_flat[covariance_start..covariance_start + dimension * dimension];
            let coordinate_only = (0..dimension).all(|index| {
                (6..dimension).all(|parameter| {
                    covariance[index * dimension + parameter].is_nan()
                        && covariance[parameter * dimension + index].is_nan()
                })
            });
            let mut coordinate_covariance = [0.0; 36];
            for row in 0..6 {
                coordinate_covariance[row * 6..row * 6 + 6]
                    .copy_from_slice(&covariance[row * dimension..row * dimension + 6]);
            }
            let translation_values = translation.map(|values| values.to_vec());
            let (values, transformed_coordinate_covariance) = transform_with_covariance_flat6(
                &coordinates,
                &coordinate_covariance,
                rep_in,
                rep_out,
                frame_in,
                frame_out,
                &[t0[row_index]],
                &[mu_in[row_index]],
                &[mu_out[row_index]],
                a,
                f,
                max_iter,
                tol,
                translation_values.as_deref(),
            );
            values_dst.copy_from_slice(&values);
            covariance_dst.fill(f64::NAN);
            for row in 0..6 {
                covariance_dst[row * dimension..row * dimension + 6]
                    .copy_from_slice(&transformed_coordinate_covariance[row * 6..row * 6 + 6]);
            }
            if coordinate_only {
                return;
            }
            if covariance.iter().any(|value| value.is_nan()) {
                covariance_dst.fill(f64::NAN);
                return;
            }
            let (_, jacobian) = transform_row_with_jacobian(
                coordinates,
                rep_in,
                rep_out,
                frame_in,
                frame_out,
                t0[row_index],
                mu_in[row_index],
                mu_out[row_index],
                a,
                f,
                max_iter,
                tol,
                translation,
            );
            for output_row in 0..6 {
                for parameter in 6..dimension {
                    covariance_dst[output_row * dimension + parameter] = (0..6)
                        .map(|input| {
                            jacobian[output_row][input] * covariance[input * dimension + parameter]
                        })
                        .sum();
                    covariance_dst[parameter * dimension + output_row] = (0..6)
                        .map(|input| {
                            covariance[parameter * dimension + input] * jacobian[output_row][input]
                        })
                        .sum();
                }
            }
            for row in 6..dimension {
                covariance_dst[row * dimension + 6..row * dimension + dimension]
                    .copy_from_slice(&covariance[row * dimension + 6..row * dimension + dimension]);
            }
        });
    (values_out, covariance_out)
}

/// Value-only sibling of [`transform_with_covariance_flat6`]: run the full
/// representation -> Cartesian -> (origin translation) -> constant-frame
/// rotation -> representation composition and return `(values_flat, ncols)`,
/// where `ncols` is 13 for Keplerian output and 6 otherwise.
///
/// This is the single reusable Rust primitive for the value path so the
/// branching lives in one place: the PyO3 `transform_coordinates_numpy`
/// wrapper and the SPICE-native transform orchestrator both call it. Origin
/// translation is applied as a constant offset in the input frame (pass the
/// resolved per-row vectors via `translation_flat`); pass `None` for no shift.
/// Only constant (identity or ecliptic<->equatorial) frame changes are handled
/// here -- time-varying ITRF93 rotation is done separately by the caller.
///
/// Returns `Err` for unsupported inputs (Geodetic input, or a frame rotation
/// the constant-frame kernel rejects such as ITRF93).
#[allow(clippy::too_many_arguments)]
pub fn transform_values_flat6(
    coords_flat: &[f64],
    rep_in: Representation,
    rep_out: Representation,
    frame_in: Frame,
    frame_out: Frame,
    t0: &[f64],
    mu_in: &[f64],
    mu_out: &[f64],
    a: f64,
    f: f64,
    max_iter: usize,
    tol: f64,
    translation_flat: Option<&[f64]>,
) -> Result<(Vec<f64>, usize), String> {
    assert_eq!(
        coords_flat.len() % 6,
        0,
        "coords_flat length must be a multiple of 6"
    );
    let n = coords_flat.len() / 6;
    assert_eq!(t0.len(), n, "t0 length must match coords rows");
    assert_eq!(mu_in.len(), n, "mu_in length must match coords rows");
    assert_eq!(mu_out.len(), n, "mu_out length must match coords rows");
    if let Some(t) = translation_flat {
        assert_eq!(
            t.len(),
            n * 6,
            "translation_flat length must be N * 6 for coords shape (N, 6)"
        );
    }

    // Representation in -> Cartesian.
    let mut cartesian = match rep_in {
        Representation::Cartesian => coords_flat.to_vec(),
        Representation::Spherical => spherical_to_cartesian_flat6(coords_flat),
        Representation::Keplerian => {
            keplerian_to_cartesian_flat6(coords_flat, mu_in, max_iter, tol)
        }
        Representation::Cometary => {
            cometary_to_cartesian_flat6(coords_flat, t0, mu_in, max_iter, tol)
        }
        Representation::Geodetic => {
            return Err("geodetic input is not a supported transform source".to_string());
        }
    };

    // Origin translation: covariance-invariant constant offset in the input
    // frame, applied before any frame rotation.
    if let Some(t) = translation_flat {
        for (c, tv) in cartesian.iter_mut().zip(t.iter()) {
            *c += *tv;
        }
    }

    // Constant frame rotation (identity or ecliptic<->equatorial).
    let cartesian = if frame_in == frame_out {
        cartesian
    } else {
        rotate_cartesian_frame_flat6(&cartesian, frame_in, frame_out)?
    };

    // Cartesian -> representation out.
    let out = match rep_out {
        Representation::Cartesian => (cartesian, 6),
        Representation::Spherical => (cartesian_to_spherical_flat6(&cartesian), 6),
        Representation::Geodetic => (
            cartesian_to_geodetic_flat6(&cartesian, a, f, max_iter, tol),
            6,
        ),
        Representation::Keplerian => (cartesian_to_keplerian_flat6(&cartesian, t0, mu_out), 13),
        Representation::Cometary => (cartesian_to_cometary_flat6(&cartesian, t0, mu_out), 6),
    };
    Ok(out)
}

pub fn cartesian_to_spherical_batch(rows: &[[f64; 6]]) -> Vec<[f64; 6]> {
    rows.iter().map(cartesian_to_spherical_row).collect()
}

pub fn spherical_to_cartesian_batch(rows: &[[f64; 6]]) -> Vec<[f64; 6]> {
    rows.iter().map(spherical_to_cartesian_row).collect()
}

pub fn cartesian_to_geodetic_batch(
    rows: &[[f64; 6]],
    a: f64,
    f: f64,
    max_iter: usize,
    tol: f64,
) -> Vec<[f64; 6]> {
    rows.iter()
        .map(|row| cartesian_to_geodetic_row(row, a, f, max_iter, tol))
        .collect()
}

pub fn cartesian_to_keplerian_batch(rows: &[[f64; 6]], t0: &[f64], mu: &[f64]) -> Vec<[f64; 13]> {
    assert_eq!(rows.len(), t0.len(), "t0 length must match coords rows");
    assert_eq!(rows.len(), mu.len(), "mu length must match coords rows");
    rows.iter()
        .zip(t0.iter().zip(mu.iter()))
        .map(|(row, (t0_i, mu_i))| cartesian_to_keplerian_row(row, *t0_i, *mu_i))
        .collect()
}

pub fn cartesian_to_spherical_flat6(flat_coords: &[f64]) -> Vec<f64> {
    assert_eq!(
        flat_coords.len() % 6,
        0,
        "flat_coords length must be a multiple of 6",
    );
    let n = flat_coords.len() / 6;
    let mut out = vec![0.0_f64; flat_coords.len()];
    if n <= COORD_SERIAL_THRESHOLD_ROWS {
        for (dst, src) in out.chunks_mut(6).zip(flat_coords.chunks(6)) {
            let row = [src[0], src[1], src[2], src[3], src[4], src[5]];
            let converted = cartesian_to_spherical_row(&row);
            dst.copy_from_slice(&converted);
        }
        return out;
    }

    out.par_chunks_mut(COORD_CHUNK_FLAT6)
        .zip(flat_coords.par_chunks(COORD_CHUNK_FLAT6))
        .for_each(|(dst_chunk, src_chunk)| {
            for (dst, src) in dst_chunk.chunks_mut(6).zip(src_chunk.chunks(6)) {
                let row = [src[0], src[1], src[2], src[3], src[4], src[5]];
                let converted = cartesian_to_spherical_row(&row);
                dst.copy_from_slice(&converted);
            }
        });
    out
}

pub fn spherical_to_cartesian_flat6(flat_coords: &[f64]) -> Vec<f64> {
    assert_eq!(
        flat_coords.len() % 6,
        0,
        "flat_coords length must be a multiple of 6",
    );
    let mut out = vec![0.0_f64; flat_coords.len()];
    out.par_chunks_mut(COORD_CHUNK_FLAT6)
        .zip(flat_coords.par_chunks(COORD_CHUNK_FLAT6))
        .for_each(|(dst_chunk, src_chunk)| {
            for (dst, src) in dst_chunk.chunks_mut(6).zip(src_chunk.chunks(6)) {
                let row = [src[0], src[1], src[2], src[3], src[4], src[5]];
                let converted = spherical_to_cartesian_row(&row);
                dst.copy_from_slice(&converted);
            }
        });
    out
}

pub fn cartesian_to_geodetic_flat6(
    flat_coords: &[f64],
    a: f64,
    f: f64,
    max_iter: usize,
    tol: f64,
) -> Vec<f64> {
    assert_eq!(
        flat_coords.len() % 6,
        0,
        "flat_coords length must be a multiple of 6",
    );
    let n = flat_coords.len() / 6;
    let mut out = vec![0.0_f64; flat_coords.len()];

    // Per-row Bowring iteration costs ~1 us; Rayon spawn overhead is ~50 us,
    // so a serial loop wins until n is well above ~50. Use a 64-row serial
    // threshold to cover the tiny-n lane.
    if n <= 64 || rayon::current_num_threads() == 1 {
        for (dst, src) in out.chunks_mut(6).zip(flat_coords.chunks(6)) {
            let row = [src[0], src[1], src[2], src[3], src[4], src[5]];
            let converted = cartesian_to_geodetic_row(&row, a, f, max_iter, tol);
            dst.copy_from_slice(&converted);
        }
        return out;
    }

    out.par_chunks_mut(6)
        .zip(flat_coords.par_chunks(6))
        .for_each(|(dst, src)| {
            let row = [src[0], src[1], src[2], src[3], src[4], src[5]];
            let converted = cartesian_to_geodetic_row(&row, a, f, max_iter, tol);
            dst.copy_from_slice(&converted);
        });
    out
}

pub fn cartesian_to_keplerian_flat6(flat_coords: &[f64], t0: &[f64], mu: &[f64]) -> Vec<f64> {
    assert_eq!(
        flat_coords.len() % 6,
        0,
        "flat_coords length must be a multiple of 6",
    );
    let n = flat_coords.len() / 6;
    assert_eq!(t0.len(), n, "t0 length must match coords rows");
    assert_eq!(mu.len(), n, "mu length must match coords rows");

    let mut out = vec![0.0_f64; n * 13];

    #[cfg(target_os = "macos")]
    if n >= c2k_macos::C2K_MACOS_MIN_ROWS {
        c2k_macos::cartesian_to_keplerian_flat6_into(flat_coords, t0, mu, &mut out);
        return out;
    }

    if n <= COORD_SERIAL_THRESHOLD_ROWS {
        for i in 0..n {
            let base = i * 6;
            let row = [
                flat_coords[base],
                flat_coords[base + 1],
                flat_coords[base + 2],
                flat_coords[base + 3],
                flat_coords[base + 4],
                flat_coords[base + 5],
            ];
            let converted = cartesian_to_keplerian_row(&row, t0[i], mu[i]);
            out[i * 13..(i + 1) * 13].copy_from_slice(&converted);
        }
        return out;
    }

    out.par_chunks_mut(COORD_CHUNK_KEPLERIAN13)
        .enumerate()
        .for_each(|(ci, dst_chunk)| {
            let base_row = ci * COORD_CHUNK_ROWS;
            for (k, dst) in dst_chunk.chunks_mut(13).enumerate() {
                let i = base_row + k;
                let base = i * 6;
                let row = [
                    flat_coords[base],
                    flat_coords[base + 1],
                    flat_coords[base + 2],
                    flat_coords[base + 3],
                    flat_coords[base + 4],
                    flat_coords[base + 5],
                ];
                let converted = cartesian_to_keplerian_row(&row, t0[i], mu[i]);
                dst.copy_from_slice(&converted);
            }
        });
    out
}

pub fn keplerian_to_cartesian_flat6(
    flat_coords: &[f64],
    mu: &[f64],
    max_iter: usize,
    tol: f64,
) -> Vec<f64> {
    assert_eq!(
        flat_coords.len() % 6,
        0,
        "flat_coords length must be a multiple of 6",
    );
    let n = flat_coords.len() / 6;
    assert_eq!(mu.len(), n, "mu length must match coords rows");

    let mut out = vec![0.0_f64; flat_coords.len()];
    out.par_chunks_mut(6).enumerate().for_each(|(i, dst)| {
        let base = i * 6;
        let row = [
            flat_coords[base],
            flat_coords[base + 1],
            flat_coords[base + 2],
            flat_coords[base + 3],
            flat_coords[base + 4],
            flat_coords[base + 5],
        ];
        let converted = keplerian_to_cartesian_a_row(&row, mu[i], max_iter, tol);
        dst.copy_from_slice(&converted);
    });
    out
}

pub fn rotate_cartesian_frame_flat6(
    flat_coords: &[f64],
    frame_in: Frame,
    frame_out: Frame,
) -> Result<Vec<f64>, &'static str> {
    assert_eq!(
        flat_coords.len() % 6,
        0,
        "flat_coords length must be a multiple of 6",
    );
    if frame_in == frame_out {
        return Ok(flat_coords.to_vec());
    }
    if !matches!(
        (frame_in, frame_out),
        (Frame::Equatorial, Frame::Ecliptic) | (Frame::Ecliptic, Frame::Equatorial)
    ) {
        return Err("unsupported frame transform");
    }

    let mut out = vec![0.0_f64; flat_coords.len()];
    out.par_chunks_mut(6)
        .zip(flat_coords.par_chunks(6))
        .for_each(|(dst, src)| {
            let row = [src[0], src[1], src[2], src[3], src[4], src[5]];
            let converted = match (frame_in, frame_out) {
                (Frame::Equatorial, Frame::Ecliptic) => rotate_equatorial_to_ecliptic_row(&row),
                (Frame::Ecliptic, Frame::Equatorial) => rotate_ecliptic_to_equatorial_row(&row),
                _ => unreachable!("validated supported frame transform before loop"),
            };
            dst.copy_from_slice(&converted);
        });

    Ok(out)
}

/// Apply per-row time-varying 6x6 rotation matrices to a batch of
/// Apply time-indexed 6x6 linear transforms to 6D or 9D covariance rows.
/// The extended path is `diag(M, I3) Σ diag(M, I3)^T`. NaNs are zero-filled
/// for the transform and restored at their original positions, preserving the
/// public covariance-mask compatibility policy.
pub fn apply_linear_covariance_transform_flat(
    flat_cov: &[f64],
    dimension: usize,
    time_index: &[usize],
    matrices_flat: &[f64],
) -> Result<Vec<f64>, &'static str> {
    if !matches!(dimension, 6 | 9) {
        return Err("covariance dimension must be 6 or 9");
    }
    let n = flat_cov.len() / (dimension * dimension);
    if flat_cov.len() != n * dimension * dimension {
        return Err("flat_cov length must be N * dimension * dimension");
    }
    if time_index.len() != n {
        return Err("time_index length must match covariance rows");
    }
    if !matrices_flat.len().is_multiple_of(36) {
        return Err("matrices_flat length must be a multiple of 36");
    }
    let matrix_count = matrices_flat.len() / 36;
    if time_index.iter().any(|&index| index >= matrix_count) {
        return Err("time_index contains value >= number of matrices");
    }

    let mut output = vec![0.0_f64; flat_cov.len()];
    output
        .par_chunks_mut(dimension * dimension)
        .zip(flat_cov.par_chunks(dimension * dimension))
        .zip(time_index.par_iter())
        .for_each(|((target, source), &matrix_index)| {
            let matrix = &matrices_flat[matrix_index * 36..matrix_index * 36 + 36];
            let mut filled = source.to_vec();
            let nan_mask = source
                .iter()
                .map(|value| value.is_nan())
                .collect::<Vec<_>>();
            for (value, is_nan) in filled.iter_mut().zip(&nan_mask) {
                if *is_nan {
                    *value = 0.0;
                }
            }
            let mut left = vec![0.0_f64; 6 * dimension];
            for row in 0..6 {
                for column in 0..dimension {
                    for input in 0..6 {
                        left[row * dimension + column] +=
                            matrix[row * 6 + input] * filled[input * dimension + column];
                    }
                }
            }
            for row in 0..6 {
                for column in 0..6 {
                    for input in 0..6 {
                        target[row * dimension + column] +=
                            left[row * dimension + input] * matrix[column * 6 + input];
                    }
                }
                for parameter in 6..dimension {
                    target[row * dimension + parameter] = left[row * dimension + parameter];
                }
            }
            if dimension == 9 {
                for parameter in 6..9 {
                    for column in 0..6 {
                        target[parameter * dimension + column] =
                            target[column * dimension + parameter];
                    }
                    target[parameter * dimension + 6..parameter * dimension + 9].copy_from_slice(
                        &filled[parameter * dimension + 6..parameter * dimension + 9],
                    );
                }
            }
            for (value, is_nan) in target.iter_mut().zip(nan_mask) {
                if is_nan {
                    *value = f64::NAN;
                }
            }
        });
    Ok(output)
}

/// Rotate 6D or extended 9D Cartesian covariance rows with one 6x6 matrix,
/// restoring the input NaN mask and zeroing near-zero coordinate-block values.
/// Returns the transformed rows and the number of values zeroed.
pub fn rotate_cartesian_covariance_flat(
    flat_cov: &[f64],
    dimension: usize,
    matrix_flat: &[f64],
    coordinate_zero_tolerance: f64,
) -> Result<(Vec<f64>, usize), &'static str> {
    if !coordinate_zero_tolerance.is_finite() || coordinate_zero_tolerance < 0.0 {
        return Err("coordinate_zero_tolerance must be finite and non-negative");
    }
    if matrix_flat.len() != 36 {
        return Err("matrix_flat length must be 36");
    }
    if !matches!(dimension, 6 | 9) {
        return Err("covariance dimension must be 6 or 9");
    }
    if !flat_cov.len().is_multiple_of(dimension * dimension) {
        return Err("flat_cov length must be N * dimension * dimension");
    }
    let rows = flat_cov.len() / (dimension * dimension);
    let indices = vec![0; rows];
    // Match the historical NumPy `nan_to_num(..., nan=0.0)` preparation:
    // NaNs are masked/restored by the shared transform, while infinities are
    // replaced by the finite extrema before multiplication. In particular,
    // this prevents zero matrix entries from turning an unrelated infinity
    // into NaN through IEEE `0 * inf` propagation.
    let finite_covariance = (dimension == 9).then(|| {
        flat_cov
            .iter()
            .map(|value| {
                if *value == f64::INFINITY {
                    f64::MAX
                } else if *value == f64::NEG_INFINITY {
                    f64::MIN
                } else {
                    *value
                }
            })
            .collect::<Vec<_>>()
    });
    let covariance = finite_covariance.as_deref().unwrap_or(flat_cov);
    let mut output =
        apply_linear_covariance_transform_flat(covariance, dimension, &indices, matrix_flat)?;
    let mut near_zero = 0;
    for row in 0..rows {
        let row_start = row * dimension * dimension;
        for coordinate_row in 0..6 {
            for coordinate_column in 0..6 {
                let index = row_start + coordinate_row * dimension + coordinate_column;
                if output[index].abs() < coordinate_zero_tolerance {
                    output[index] = 0.0;
                    near_zero += 1;
                }
            }
        }
    }
    Ok((output, near_zero))
}

pub fn rotate_cartesian_time_varying_flat6(
    flat_coords: &[f64],
    flat_cov: &[f64],
    time_index: &[usize],
    matrices_flat: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
    if !flat_coords.len().is_multiple_of(6) {
        return Err("flat_coords length must be a multiple of 6");
    }
    let n = flat_coords.len() / 6;
    if time_index.len() != n {
        return Err("time_index length must match coords rows");
    }
    if !matrices_flat.len().is_multiple_of(36) {
        return Err("matrices_flat length must be a multiple of 36");
    }
    let u = matrices_flat.len() / 36;
    let has_cov = !flat_cov.is_empty();
    if has_cov && flat_cov.len() != n * 36 {
        return Err("flat_cov length must be N * 36 when provided");
    }

    // Validate the time-index bounds once up front so the hot loop
    // can index unchecked-safely without per-row Result handling.
    if let Some(&bad) = time_index.iter().find(|&&ti| ti >= u) {
        // Surface the offending value via a static message; detailed
        // row info is not retained to keep this kind-of-cheap error.
        let _ = bad;
        return Err("time_index contains value >= number of matrices");
    }

    let mut out_coords = vec![0.0_f64; flat_coords.len()];
    out_coords
        .par_chunks_mut(6)
        .zip(flat_coords.par_chunks(6))
        .zip(time_index.par_iter())
        .for_each(|((dst, src), &ti)| {
            let m = &matrices_flat[ti * 36..ti * 36 + 36];
            for r in 0..6 {
                let row = &m[r * 6..r * 6 + 6];
                dst[r] = row[0] * src[0]
                    + row[1] * src[1]
                    + row[2] * src[2]
                    + row[3] * src[3]
                    + row[4] * src[4]
                    + row[5] * src[5];
            }
        });

    let mut out_cov = if has_cov {
        vec![0.0_f64; flat_cov.len()]
    } else {
        Vec::new()
    };
    if has_cov {
        out_cov
            .par_chunks_mut(36)
            .zip(flat_cov.par_chunks(36))
            .zip(time_index.par_iter())
            .for_each(|((dst, src), &ti)| {
                // Match CartesianCoordinates.rotate's legacy NaN policy exactly:
                // replace NaN with 0 for the rotation, then restore NaN
                // at the same positions in the output. An all-NaN input
                // yields an all-NaN output; a partial-NaN input yields
                // a matrix whose non-NaN cells are the rotated values
                // of the 0-filled input. This is compatibility behavior,
                // not a general partial-covariance uncertainty model.
                let m = &matrices_flat[ti * 36..ti * 36 + 36];
                let mut filled = [0.0_f64; 36];
                let mut nan_mask = [false; 36];
                for i in 0..36 {
                    if src[i].is_nan() {
                        nan_mask[i] = true;
                    } else {
                        filled[i] = src[i];
                    }
                }
                // tmp = M @ Σ_filled (row-major 6x6).
                let mut tmp = [0.0_f64; 36];
                for r in 0..6 {
                    for c in 0..6 {
                        let mut acc = 0.0;
                        for k in 0..6 {
                            acc += m[r * 6 + k] * filled[k * 6 + c];
                        }
                        tmp[r * 6 + c] = acc;
                    }
                }
                // dst = tmp @ M^T, restoring NaN at original positions.
                for r in 0..6 {
                    for c in 0..6 {
                        if nan_mask[r * 6 + c] {
                            dst[r * 6 + c] = f64::NAN;
                            continue;
                        }
                        let mut acc = 0.0;
                        for k in 0..6 {
                            acc += tmp[r * 6 + k] * m[c * 6 + k];
                        }
                        dst[r * 6 + c] = acc;
                    }
                }
            });
    }

    Ok((out_coords, out_cov))
}

pub fn cartesian_to_spherical_row(v: &[f64; 6]) -> [f64; 6] {
    let x = v[0];
    let y = v[1];
    let z = v[2];
    let vx = v[3];
    let vy = v[4];
    let vz = v[5];

    let xy2 = x * x + y * y;
    let rho = (xy2 + z * z).sqrt();
    let lon = normalize_lon_rad(y.atan2(x));

    let lat = if rho == 0.0 { 0.0 } else { (z / rho).asin() };

    let vrho = if rho == 0.0 {
        0.0
    } else {
        (x * vx + y * vy + z * vz) / rho
    };

    let vlon = if xy2 == 0.0 {
        0.0
    } else {
        (vy * x - vx * y) / xy2
    };

    let vlat = if xy2 == 0.0 || rho == 0.0 {
        0.0
    } else {
        (vz - vrho * z / rho) / xy2.sqrt()
    };

    [
        rho,
        lon * RAD2DEG,
        lat * RAD2DEG,
        vrho,
        vlon * RAD2DEG,
        vlat * RAD2DEG,
    ]
}

pub fn rotate_equatorial_to_ecliptic_row(v: &[f64; 6]) -> [f64; 6] {
    let cos_o = OBLIQUITY_COS;
    let sin_o = OBLIQUITY_SIN;
    [
        v[0],
        cos_o * v[1] + sin_o * v[2],
        -sin_o * v[1] + cos_o * v[2],
        v[3],
        cos_o * v[4] + sin_o * v[5],
        -sin_o * v[4] + cos_o * v[5],
    ]
}

pub fn rotate_ecliptic_to_equatorial_row(v: &[f64; 6]) -> [f64; 6] {
    let cos_o = OBLIQUITY_COS;
    let sin_o = OBLIQUITY_SIN;
    [
        v[0],
        cos_o * v[1] - sin_o * v[2],
        sin_o * v[1] + cos_o * v[2],
        v[3],
        cos_o * v[4] - sin_o * v[5],
        sin_o * v[4] + cos_o * v[5],
    ]
}

pub fn spherical_to_cartesian_row(v: &[f64; 6]) -> [f64; 6] {
    let rho = v[0];
    let lon = v[1] / RAD2DEG;
    let lat = v[2] / RAD2DEG;
    let vrho = v[3];
    let vlon = v[4] / RAD2DEG;
    let vlat = v[5] / RAD2DEG;

    let cos_lat = lat.cos();
    let sin_lat = lat.sin();
    let cos_lon = lon.cos();
    let sin_lon = lon.sin();

    let x = rho * cos_lat * cos_lon;
    let y = rho * cos_lat * sin_lon;
    let z = rho * sin_lat;

    let vx =
        cos_lat * cos_lon * vrho - rho * cos_lat * sin_lon * vlon - rho * sin_lat * cos_lon * vlat;
    let vy =
        cos_lat * sin_lon * vrho + rho * cos_lat * cos_lon * vlon - rho * sin_lat * sin_lon * vlat;
    let vz = sin_lat * vrho + rho * cos_lat * vlat;

    [x, y, z, vx, vy, vz]
}

pub fn cartesian_to_geodetic_row(
    v: &[f64; 6],
    a: f64,
    f: f64,
    _max_iter: usize,
    _tol: f64,
) -> [f64; 6] {
    let x = v[0];
    let y = v[1];
    let z = v[2];
    let vx = v[3];
    let vy = v[4];
    let vz = v[5];

    let b = a * (1.0 - f);
    let e2 = (a * a - b * b) / (a * a);
    let xy = (x * x + y * y).sqrt();

    let lat0 = z.atan2(xy * (1.0 - e2));
    let sin_lat0 = lat0.sin();
    let cos_lat0 = lat0.cos();
    let n0 = a / (1.0 - e2 * sin_lat0 * sin_lat0).sqrt();
    let alt0 = xy / cos_lat0 - n0;

    // Keep behavior aligned with the current JAX path, which effectively
    // performs a single Bowring update step.
    let lat = z.atan2(xy * (1.0 - e2 * n0 / (n0 + alt0)));
    let lon = normalize_lon_rad(y.atan2(x));

    let sin_lat = lat.sin();
    let cos_lat = lat.cos();
    let sin_lon = lon.sin();
    let cos_lon = lon.cos();

    let n = a / (1.0 - e2 * sin_lat * sin_lat).sqrt();
    let alt = xy / cos_lat - n;

    let v_east = -sin_lon * vx + cos_lon * vy;
    let v_north = -sin_lat * cos_lon * vx - sin_lat * sin_lon * vy + cos_lat * vz;
    let v_up = cos_lat * cos_lon * vx + cos_lat * sin_lon * vy + sin_lat * vz;

    [
        alt,
        lon * RAD2DEG,
        lat * RAD2DEG,
        v_east * RAD2DEG,
        v_north * RAD2DEG,
        v_up,
    ]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn clamp_unit(x: f64) -> f64 {
    x.clamp(-1.0, 1.0)
}

/// Convert true anomaly to mean anomaly.
///
/// Elliptic and parabolic results retain the historical `[0, 2pi)` wrap;
/// the exact-parabolic formula remains legacy compatibility behavior.
/// Hyperbolic mean anomaly is signed and non-periodic, so inbound states
/// return a negative value.
pub fn calc_mean_anomaly(nu: f64, e: f64) -> f64 {
    let nu_norm = if nu >= TWO_PI { nu % TWO_PI } else { nu };
    generic::calc_mean_anomaly(nu_norm, e)
}

pub fn solve_barker(m: f64) -> f64 {
    let term = 3.0 * m + (9.0 * m * m + 1.0).sqrt();
    2.0 * (term.cbrt() - term.powf(-1.0 / 3.0)).atan()
}

pub fn solve_kepler_true_anomaly(e: f64, m: f64, max_iter: usize, tol: f64) -> f64 {
    let mut ratio = 1e15_f64;
    let mut iter = 0_usize;
    let anomaly = if e < 1.0 {
        let mut ecc_anomaly = m;
        while ratio.abs() > tol && iter <= max_iter {
            let f = ecc_anomaly - e * ecc_anomaly.sin() - m;
            let fp = 1.0 - e * ecc_anomaly.cos();
            ratio = f / fp;
            ecc_anomaly -= ratio;
            iter += 1;
        }
        2.0 * (((1.0 + e).sqrt() * (ecc_anomaly / 2.0).sin())
            .atan2((1.0 - e).sqrt() * (ecc_anomaly / 2.0).cos()))
    } else if e > 1.0 {
        let mut hyp_anomaly = m;
        while ratio.abs() > tol && iter <= max_iter {
            let f = e * hyp_anomaly.sinh() - hyp_anomaly - m;
            let fp = e * hyp_anomaly.cosh() - 1.0;
            ratio = f / fp;
            hyp_anomaly -= ratio;
            iter += 1;
        }
        2.0 * (((e + 1.0).sqrt() * (hyp_anomaly / 2.0).sinh())
            / ((e - 1.0).sqrt() * (hyp_anomaly / 2.0).cosh()))
        .atan()
    } else {
        solve_barker(m)
    };

    let mut nu = anomaly;
    if nu < 0.0 {
        nu += TWO_PI;
    }
    if nu >= TWO_PI {
        nu %= TWO_PI;
    }
    nu
}

pub fn keplerian_to_cartesian_a_row(v: &[f64; 6], mu: f64, max_iter: usize, tol: f64) -> [f64; 6] {
    let float_tol = 1e-15_f64;
    let a = v[0];
    let e = v[1];
    let i = v[2] / RAD2DEG;
    let raan = v[3] / RAD2DEG;
    let ap = v[4] / RAD2DEG;
    let m = v[5] / RAD2DEG;

    let p = if (e > (1.0 - float_tol)) && (e < (1.0 + float_tol)) {
        f64::NAN
    } else {
        a * (1.0 - e * e)
    };
    let nu = solve_kepler_true_anomaly(e, m, max_iter, tol);

    let denom = 1.0 + e * nu.cos();
    let r_pqw = [p * nu.cos() / denom, p * nu.sin() / denom, 0.0];
    let v_pqw = [
        -(mu / p).sqrt() * nu.sin(),
        (mu / p).sqrt() * (e + nu.cos()),
        0.0,
    ];

    let cos_raan = raan.cos();
    let sin_raan = raan.sin();
    let cos_ap = ap.cos();
    let sin_ap = ap.sin();
    let cos_i = i.cos();
    let sin_i = i.sin();

    let p1 = [
        [cos_ap, -sin_ap, 0.0],
        [sin_ap, cos_ap, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let p2 = [[1.0, 0.0, 0.0], [0.0, cos_i, -sin_i], [0.0, sin_i, cos_i]];
    let p3 = [
        [cos_raan, -sin_raan, 0.0],
        [sin_raan, cos_raan, 0.0],
        [0.0, 0.0, 1.0],
    ];

    let rotation = mul3x3(mul3x3(p3, p2), p1);
    let r = mul3x1(rotation, r_pqw);
    let vel = mul3x1(rotation, v_pqw);
    [r[0], r[1], r[2], vel[0], vel[1], vel[2]]
}

fn mul3x3(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

fn mul3x1(a: [[f64; 3]; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[0][0] * b[0] + a[0][1] * b[1] + a[0][2] * b[2],
        a[1][0] * b[0] + a[1][1] * b[1] + a[1][2] * b[2],
        a[2][0] * b[0] + a[2][1] * b[1] + a[2][2] * b[2],
    ]
}

pub fn cartesian_to_keplerian_row(v: &[f64; 6], t0: f64, mu: f64) -> [f64; 13] {
    let float_tol = 1e-15_f64;
    let r = [v[0], v[1], v[2]];
    let vel = [v[3], v[4], v[5]];

    let r_mag = norm(r);
    let v2 = dot(vel, vel);
    let mu_over_r = mu / r_mag;
    let sme = v2 / 2.0 - mu_over_r;

    let h = cross(r, vel);
    let h_mag = norm(h);
    let n_vec = cross([0.0, 0.0, 1.0], h);
    let n_mag = norm(n_vec);

    let rv = dot(r, vel);
    let scale = v2 - mu_over_r;
    let e_vec = [
        (scale * r[0] - rv * vel[0]) / mu,
        (scale * r[1] - rv * vel[1]) / mu,
        (scale * r[2] - rv * vel[2]) / mu,
    ];
    let e = norm(e_vec);

    let p = h_mag * h_mag / mu;
    let i = (clamp_unit(h[2] / h_mag)).acos();

    let mut raan = if n_mag == 0.0 {
        f64::NAN
    } else {
        (clamp_unit(n_vec[0] / n_mag)).acos()
    };
    if n_vec[1] < 0.0 {
        raan = TWO_PI - raan;
    }
    if i < float_tol || (i - TWO_PI).abs() < float_tol {
        raan = 0.0;
    }

    let mut ap = if (n_mag == 0.0) || (e == 0.0) {
        f64::NAN
    } else {
        (clamp_unit(dot(n_vec, e_vec) / (n_mag * e))).acos()
    };
    if e_vec[2] < 0.0 {
        ap = TWO_PI - ap;
    }
    if e.abs() < float_tol {
        ap = 0.0;
    }

    let mut nu = if e == 0.0 {
        f64::NAN
    } else {
        (clamp_unit(dot(e_vec, r) / (e * r_mag))).acos()
    };
    if rv < 0.0 {
        nu = TWO_PI - nu;
    }

    let near_parabolic = (e > (1.0 - float_tol)) && (e < (1.0 + float_tol));
    let a = if near_parabolic {
        f64::NAN
    } else {
        mu / (-2.0 * sme)
    };
    let q = if near_parabolic {
        p / 2.0
    } else {
        a * (1.0 - e)
    };
    let q_apo = if e < 1.0 {
        a * (1.0 + e)
    } else {
        f64::INFINITY
    };
    let m_anom = calc_mean_anomaly(nu, e);

    let n_mean = if near_parabolic {
        (mu / (2.0 * q * q * q)).sqrt()
    } else {
        let abs_a = a.abs();
        (mu / (abs_a * abs_a * abs_a)).sqrt()
    };
    let period = if e < (1.0 - float_tol) {
        TWO_PI / n_mean
    } else {
        f64::INFINITY
    };
    let dtp = if (m_anom > std::f64::consts::PI) && (e < (1.0 - float_tol)) {
        period - m_anom / n_mean
    } else {
        -m_anom / n_mean
    };
    let tp = t0 + dtp;

    [
        a,
        p,
        q,
        q_apo,
        e,
        i * RAD2DEG,
        raan * RAD2DEG,
        ap * RAD2DEG,
        m_anom * RAD2DEG,
        nu * RAD2DEG,
        n_mean * RAD2DEG,
        period,
        tp,
    ]
}

#[cfg(test)]
mod orbital_public_tests {
    use super::*;

    fn approx(a: f64, b: f64, tol: f64) {
        assert!(
            (a - b).abs() <= tol * (1.0 + b.abs()),
            "expected {a} ~= {b} (tol {tol})"
        );
    }

    #[test]
    fn transform_values_flat6_matches_covariance_path_values() {
        let coords = vec![
            1.0, 0.5, -0.3, 0.01, 0.005, -0.003, -2.1, 0.8, 0.02, -0.004, 0.012, 0.0008,
        ];
        let t0 = vec![60000.0, 60000.0];
        let mu = vec![2.95912208284120e-04_f64; 2];
        let translation = vec![
            0.1, -0.2, 0.05, 0.001, -0.002, 0.0003, 0.1, -0.2, 0.05, 0.001, -0.002, 0.0003,
        ];
        // Finite covariance so the covariance path takes the Jacobian branch
        // and returns the same state values as the value-only path.
        let cov = vec![1e-18_f64; 2 * 36];

        // Identity: no rep/frame/origin change returns the input unchanged.
        let (identity, ncols) = transform_values_flat6(
            &coords,
            Representation::Cartesian,
            Representation::Cartesian,
            Frame::Ecliptic,
            Frame::Ecliptic,
            &t0,
            &mu,
            &mu,
            0.0,
            0.0,
            100,
            1e-15,
            None,
        )
        .unwrap();
        assert_eq!(ncols, 6);
        assert_eq!(identity, coords);

        // Value path must match the covariance path's state values for 6-wide
        // outputs, with and without an origin translation.
        for (rep_out, translate) in [
            (Representation::Cartesian, Some(translation.as_slice())),
            (Representation::Spherical, Some(translation.as_slice())),
            (Representation::Spherical, None),
        ] {
            let (values, _) = transform_values_flat6(
                &coords,
                Representation::Cartesian,
                rep_out,
                Frame::Ecliptic,
                Frame::Equatorial,
                &t0,
                &mu,
                &mu,
                0.0,
                0.0,
                100,
                1e-15,
                translate,
            )
            .unwrap();
            let (cov_values, _) = transform_with_covariance_flat6(
                &coords,
                &cov,
                Representation::Cartesian,
                rep_out,
                Frame::Ecliptic,
                Frame::Equatorial,
                &t0,
                &mu,
                &mu,
                0.0,
                0.0,
                100,
                1e-15,
                translate,
            );
            for (a, b) in values.iter().zip(cov_values.iter()) {
                assert!(
                    (a - b).abs() <= 1e-12 * (1.0 + b.abs()),
                    "value mismatch {a} vs {b}"
                );
            }
        }

        // Keplerian output is 13-wide.
        let (_, ncols_kep) = transform_values_flat6(
            &coords,
            Representation::Cartesian,
            Representation::Keplerian,
            Frame::Ecliptic,
            Frame::Ecliptic,
            &t0,
            &mu,
            &mu,
            0.0,
            0.0,
            100,
            1e-15,
            None,
        )
        .unwrap();
        assert_eq!(ncols_kep, 13);

        // Constant-frame kernel rejects time-varying ITRF93 (caller handles it).
        assert!(transform_values_flat6(
            &coords,
            Representation::Cartesian,
            Representation::Cartesian,
            Frame::Ecliptic,
            Frame::Itrf93,
            &t0,
            &mu,
            &mu,
            0.0,
            0.0,
            100,
            1e-15,
            None,
        )
        .is_err());
    }

    #[test]
    fn public_kepler_scalar_helpers_match_python_contract() {
        approx(calc_periapsis_distance(2.0, 0.25), 1.5, 1e-15);
        approx(calc_apoapsis_distance(2.0, 0.25), 2.5, 1e-15);
        assert!(calc_apoapsis_distance(2.0, 1.0).is_infinite());
        approx(calc_semi_major_axis(1.5, 0.25), 2.0, 1e-15);
        approx(calc_semi_latus_rectum(2.0, 0.25), 1.875, 1e-15);

        let mu = 2.95912208284120e-04_f64;
        approx(calc_mean_motion(2.0, mu), (mu / 8.0).sqrt(), 1e-15);
        approx(calc_period(2.0, mu), TWO_PI * (8.0 / mu).sqrt(), 1e-15);
        assert!(calc_period(-2.0, mu).is_infinite());
    }

    #[test]
    fn public_hyperbolic_transforms_preserve_perihelion_side() {
        let mu = 2.95912208284120e-04_f64;
        let tp = 59_000.0;
        let cometary = vec![
            0.2559115812959117,
            1.201133796102373,
            20.0,
            45.0,
            30.0,
            tp,
            0.2559115812959117,
            1.201133796102373,
            20.0,
            45.0,
            30.0,
            tp,
        ];
        let epochs = [tp - 100.0, tp + 100.0];
        let mus = [mu, mu];
        let cart = cometary_to_cartesian_flat6(&cometary, &epochs, &mus, 100, 1e-15);
        let back = cartesian_to_cometary_flat6(&cart, &epochs, &mus);
        for (actual, expected) in back.iter().zip(&cometary) {
            approx(*actual, *expected, 1e-9);
        }

        let keplerian = vec![
            -1.272345007428081,
            1.201133796102373,
            20.0,
            45.0,
            30.0,
            -10.0,
            -1.272345007428081,
            1.201133796102373,
            20.0,
            45.0,
            30.0,
            10.0,
        ];
        let cart = keplerian_to_cartesian_flat6(&keplerian, &mus, 100, 1e-15);
        let back = cartesian_to_keplerian_flat6(&cart, &epochs, &mus);
        approx(back[8], -10.0, 1e-10);
        approx(back[13 + 8], 10.0, 1e-10);
    }

    #[test]
    fn public_anomaly_helpers_preserve_signed_hyperbolic_and_legacy_behavior() {
        let mean = calc_mean_anomaly(0.5, 0.2);
        assert!((0.0..TWO_PI).contains(&mean));
        assert!(calc_mean_anomaly(TWO_PI - 0.5, 0.2) > std::f64::consts::PI);
        // Pin the historical exact-parabolic atan formula for compatibility;
        // this is not an assertion that the formula is the correct convention.
        let legacy_parabolic_d = ((TWO_PI - 0.5) / 2.0).atan();
        approx(
            calc_mean_anomaly(TWO_PI - 0.5, 1.0),
            legacy_parabolic_d + legacy_parabolic_d.powi(3) / 3.0,
            1e-15,
        );
        approx(
            calc_mean_anomaly(TWO_PI - 0.5, 1.2),
            -calc_mean_anomaly(0.5, 1.2),
            1e-15,
        );

        let parabolic_nu = solve_barker(0.1);
        assert!(parabolic_nu.is_finite());

        let elliptical_nu = solve_kepler_true_anomaly(0.2, 0.1, 100, 1e-15);
        assert!((0.0..TWO_PI).contains(&elliptical_nu));

        let hyperbolic_nu = solve_kepler_true_anomaly(1.2, -0.1, 100, 1e-15);
        assert!(hyperbolic_nu.is_finite());
        assert!(hyperbolic_nu > std::f64::consts::PI);
    }
}

#[cfg(test)]
mod cartesian_covariance_rotation_tests {
    use super::rotate_cartesian_covariance_flat;

    #[test]
    fn extended_rotation_preserves_nan_mask_and_nongrav_block() {
        let mut covariance = vec![0.0_f64; 81];
        for index in 0..9 {
            covariance[index * 9 + index] = (index + 1) as f64;
        }
        covariance[1] = f64::NAN;
        covariance[9] = f64::NAN;
        covariance[2 * 9 + 6] = 0.25;
        covariance[6 * 9 + 2] = 0.25;
        let matrix = [
            0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 1.0,
        ];
        let (rotated, near_zero) =
            rotate_cartesian_covariance_flat(&covariance, 9, &matrix, 1.0e-25).unwrap();

        assert!(rotated[1].is_nan());
        assert!(rotated[9].is_nan());
        assert_eq!(rotated[6 * 9 + 6], covariance[6 * 9 + 6]);
        assert_eq!(rotated[7 * 9 + 7], covariance[7 * 9 + 7]);
        assert_eq!(rotated[8 * 9 + 8], covariance[8 * 9 + 8]);
        assert_eq!(rotated[0], 2.0);
        assert_eq!(rotated[10], 1.0);
        assert!(near_zero > 0);
    }

    #[test]
    fn extended_rotation_matches_legacy_nan_and_infinity_normalization() {
        let mut covariance = vec![0.0_f64; 81];
        covariance[0] = f64::INFINITY;
        covariance[1] = f64::NEG_INFINITY;
        covariance[2] = f64::NAN;
        covariance[6 * 9 + 6] = f64::INFINITY;
        let mut identity = [0.0_f64; 36];
        for index in 0..6 {
            identity[index * 6 + index] = 1.0;
        }

        let (rotated, _) =
            rotate_cartesian_covariance_flat(&covariance, 9, &identity, 0.0).unwrap();

        assert_eq!(rotated[0], f64::MAX);
        assert_eq!(rotated[1], f64::MIN);
        assert!(rotated[2].is_nan());
        assert_eq!(rotated[6 * 9 + 6], f64::MAX);
        assert!(!rotated
            .iter()
            .enumerate()
            .any(|(index, value)| { !matches!(index, 2) && value.is_nan() }));
    }

    #[test]
    fn rotation_zeros_only_coordinate_block_near_zero_values() {
        let mut covariance = vec![0.0_f64; 81];
        covariance[0] = 1.0e-30;
        covariance[6 * 9 + 6] = 1.0e-30;
        let mut identity = [0.0_f64; 36];
        for index in 0..6 {
            identity[index * 6 + index] = 1.0;
        }
        let (rotated, _) =
            rotate_cartesian_covariance_flat(&covariance, 9, &identity, 1.0e-25).unwrap();
        assert_eq!(rotated[0], 0.0);
        assert_eq!(rotated[6 * 9 + 6], 1.0e-30);
    }
}
