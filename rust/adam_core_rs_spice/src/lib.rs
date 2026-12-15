//! adam-core SPICE backend built directly on the public `spicekit` crate.
//!
//! This crate owns adam-core's kernel registration and multi-kernel
//! dispatch semantics. Python bindings in `adam_core_py` are intentionally
//! thin wrappers over this Rust API so the same backend can be used by a
//! future standalone `adam-core-rs` consumer without crossing Python.

pub mod spk_product;

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, RwLock, TryLockError};

use adam_core_rs_coords::types::{
    CoordinateBatch, Epoch, Frame, OriginArray, OriginId, SchemaError, SchemaResult, TimeArray,
    TimeScale,
};
use adam_core_rs_coords::{
    calculate_moid_batch, origin_mu_au3_day2, rotate_cartesian_time_varying_flat6,
    transform_values_flat6, transform_with_covariance_flat, Frame as KernelFrame,
    OriginTranslationProvider, Representation,
};
use spicekit::frame::{
    apply_sxform, invert_sxform, j2000_to_eclipj2000, pck_euler_rotation_and_derivative,
    sxform_from_rotation,
};
use spicekit::pool::{KernelPool, PoolError};
use spicekit::{
    bodc2n as spicekit_bodc2n, bodn2c as spicekit_bodn2c, parse_text_kernel, BodyBinding,
    FrameAssociation, LeapSecondsKernel, NaifIdError, TextKernelContent, TextKernelError,
};
use thiserror::Error;

pub use spicekit::spk_writer::{
    SpkWriter, SpkWriterError, Type3Record, Type3Segment, Type9Segment, SPK_SUMMARIES_PER_RECORD,
};
pub use spicekit::{NaifFrame, PckError, PckFile, SpkError, SpkFile};

// `resolve_chunked` is this crate's only kernel-pool Rayon entry point. Keep
// nested-pool detection there so SPK/PCK batch evaluation has one policy.
use rayon::prelude::*;

const ITRF93_FRAME_CODE: i32 = 3000;
/// Below this epoch count the batch kernel evaluators stay serial: the
/// per-call Rayon spawn tax exceeds the Chebyshev evaluation cost for small
/// batches (mirrors the coords-crate kernel policy).
const RAYON_SERIAL_THRESHOLD_EPOCHS: usize = 1024;
/// Epochs per Rayon task above the serial threshold.
const RESOLVE_CHUNK_EPOCHS: usize = 256;
pub const KM_PER_AU: f64 = 149_597_870.700;
pub const SECONDS_PER_DAY: f64 = 86_400.0;
pub const EARTH_NAIF_ID: i32 = 399;
pub const EARTH_EQUATORIAL_RADIUS_AU: f64 = 6_378.136_3 / KM_PER_AU;
pub const EARTH_ROTATION_RAD_PER_DAY: f64 = 2.0 * std::f64::consts::PI / 0.997_269_675_925_926;

#[derive(Debug, Error)]
pub enum SpiceBackendError {
    #[error("io error reading kernel {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: io::Error,
    },
    #[error("cannot open SPK {path}: {source}")]
    SpkOpen {
        path: String,
        #[source]
        source: SpkError,
    },
    #[error("cannot open PCK {path}: {source}")]
    PckOpen {
        path: String,
        #[source]
        source: PckError,
    },
    #[error("cannot furnish {path}: {source}")]
    Furnish {
        path: String,
        #[source]
        source: PoolError,
    },
    #[error("cannot parse text kernel {path}: {source}")]
    TextKernel {
        path: String,
        #[source]
        source: TextKernelError,
    },
    #[error("text kernel {path} contains no supported content (no body bindings, no leapseconds, no Earth->ITRF93 frame association)")]
    UnsupportedTextKernel { path: String },
    #[error("{0}")]
    NotCovered(String),
    #[error("unsupported NAIF frame: {0}")]
    UnsupportedFrame(String),
    #[error("invalid observer site {code}: {message}")]
    InvalidObserverSite { code: String, message: String },
    #[error("cannot parse MPC observatory codes: {0}")]
    ObsCodes(String),
    #[error(transparent)]
    DataModel(#[from] SchemaError),
    #[error(transparent)]
    NaifId(#[from] NaifIdError),
}

impl SpiceBackendError {
    pub fn is_not_covered(&self) -> bool {
        matches!(self, SpiceBackendError::NotCovered(_))
    }
}

/// Failure from fail-fast initialization of the process-global kernel set.
#[doc(hidden)]
#[derive(Debug, Error)]
pub enum GlobalKernelInitializationError {
    #[error(
        "adam-core SPICE backend is busy; kernel mutation is allowed only during initialization"
    )]
    Busy,
    #[error("adam-core SPICE backend lock is poisoned")]
    Poisoned,
    #[error(transparent)]
    Backend(#[from] SpiceBackendError),
}

enum Kernel {
    /// An SPK reader lives in the backend's pool; this registry owns only the
    /// matching component-path identity and lifecycle entry.
    Spk { path: PathBuf },
    /// A binary PCK reader lives in the backend's pool.
    Pck { path: PathBuf },
    Text {
        path: PathBuf,
        content: TextKernelContent,
    },
}

impl Kernel {
    fn path(&self) -> &Path {
        match self {
            Kernel::Spk { path, .. } | Kernel::Pck { path } | Kernel::Text { path, .. } => path,
        }
    }
}

/// Process-local SPICE backend state.
///
/// `kernels` registers every furnished path in load order. SPK and binary
/// PCK readers live in `pool`, which resolves each epoch across the set with
/// CSPICE `furnsh` priority. Text-kernel body bindings are replayed in load
/// order so the most recent binding wins.
pub struct AdamCoreSpiceBackend {
    kernels: Vec<Kernel>,
    pool: KernelPool,
    custom_names: HashMap<String, i32>,
    obscodes: HashMap<String, GroundObserverSite>,
    spkez_state_cache: Mutex<SpkezStateCache>,
    #[cfg(test)]
    probe_spkez_cache_lock_scope: bool,
}

/// Key of the fused perturber-state epoch cache: the Rust mirror of the
/// legacy Python `_SpkezCacheKey` (target/observer NAIF ids, SPICE frame
/// name, integer TDB epoch).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct SpkezStateKey {
    target: i32,
    observer: i32,
    frame: String,
    days: i64,
    nanos: i64,
}

/// Bounded per-epoch state cache for the fused `get_perturber_state`
/// crossing. Semantically transparent (values are deterministic reader
/// outputs); the retention policy is bounded insertion-order eviction,
/// which differs from the legacy Python LRU move-to-end only in *which*
/// entries survive under pressure, never in returned values. It is a
/// semantic result cache: cleared by `clear_spkez_cache()` and before every
/// native benchmark sample.
#[derive(Debug, Default)]
struct SpkezStateCache {
    map: HashMap<SpkezStateKey, [f64; 6]>,
    order: VecDeque<SpkezStateKey>,
}

impl SpkezStateCache {
    fn get(&self, key: &SpkezStateKey) -> Option<[f64; 6]> {
        self.map.get(key).copied()
    }

    fn put(&mut self, key: SpkezStateKey, state: [f64; 6], maxsize: usize) {
        if maxsize == 0 {
            return;
        }
        if self.map.insert(key.clone(), state).is_none() {
            self.order.push_back(key);
            while self.map.len() > maxsize {
                match self.order.pop_front() {
                    Some(oldest) => {
                        self.map.remove(&oldest);
                    }
                    None => break,
                }
            }
        }
    }

    fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
    }
}

/// Process-global SPICE backend.
///
/// Kernel state (loaded SPK/PCK/text readers, custom name bindings) is a
/// single Rust-owned source of truth for the whole process. Python's
/// `spice_backend.py` / `PyAdamCoreSpiceBackend` and every Rust-native
/// consumer (coordinate transforms, ephemeris, observers, OD) share this one
/// backend, so kernel-load bookkeeping can never desync from what is actually
/// loaded (the root cause behind personal-cmy.23). Furnish the process kernel
/// set during initialization before concurrent computation. Scientific callers
/// take shared read guards; canonical OD holds one read guard per non-empty
/// invocation and shares direct immutable access with its workers. Kernel-set
/// mutation requires an exclusive write guard and is unsupported concurrently
/// with scientific work. The backend holds only memory-mapped/parsed readers,
/// which are inherited read-only across a Ray fork, so no per-PID rebuild is
/// required.
static GLOBAL_BACKEND: OnceLock<RwLock<AdamCoreSpiceBackend>> = OnceLock::new();

/// Return the process-global SPICE backend, initializing it empty on first use.
///
/// This intentionally exposes reader/writer ownership: use [`RwLock::read`] for
/// scientific queries and [`RwLock::write`] only during initialization, before
/// concurrent work starts. Blocking on [`RwLock::write`] during in-flight or
/// re-entrant scientific work is unsupported and may deadlock. Runtime kernel
/// mutation attempts must use [`RwLock::try_write`] and fail rather than queue
/// behind readers.
pub fn global_backend() -> &'static RwLock<AdamCoreSpiceBackend> {
    GLOBAL_BACKEND.get_or_init(|| RwLock::new(AdamCoreSpiceBackend::new()))
}

fn all_kernel_paths_registered<P: AsRef<Path>>(
    backend: &AdamCoreSpiceBackend,
    paths: &[P],
) -> bool {
    paths
        .iter()
        .all(|path| backend.is_path_registered(path.as_ref()))
}

/// Initialize exact paths in the process-global backend without blocking an
/// active scientific reader.
///
/// If every exact path is already registered, this is a shared-read no-op.
/// A genuinely missing path proceeds through `try_write`; another initializer
/// may win that transition, so the complete set is checked again under the
/// exclusive guard before parsing or mutation.
#[doc(hidden)]
pub fn try_initialize_global_kernels<P: AsRef<Path>>(
    paths: &[P],
) -> Result<(), GlobalKernelInitializationError> {
    {
        let backend = global_backend()
            .read()
            .map_err(|_| GlobalKernelInitializationError::Poisoned)?;
        if all_kernel_paths_registered(&backend, paths) {
            return Ok(());
        }
    }

    let mut backend = match global_backend().try_write() {
        Ok(backend) => backend,
        Err(TryLockError::WouldBlock) => return Err(GlobalKernelInitializationError::Busy),
        Err(TryLockError::Poisoned(_)) => return Err(GlobalKernelInitializationError::Poisoned),
    };
    if all_kernel_paths_registered(&backend, paths) {
        return Ok(());
    }
    backend.initialize_kernels(paths)?;
    Ok(())
}

/// Earth-fixed observer described by MPC observatory parallax coefficients.
#[derive(Debug, Clone, PartialEq)]
pub struct GroundObserverSite {
    pub code: String,
    pub longitude_deg: f64,
    pub cos_phi: f64,
    pub sin_phi: f64,
}

impl GroundObserverSite {
    pub fn new(
        code: impl Into<String>,
        longitude_deg: f64,
        cos_phi: f64,
        sin_phi: f64,
    ) -> Result<Self, SpiceBackendError> {
        let site = Self {
            code: code.into(),
            longitude_deg,
            cos_phi,
            sin_phi,
        };
        site.validate()?;
        Ok(site)
    }

    pub fn geocenter() -> Self {
        Self {
            code: "500".to_string(),
            longitude_deg: 0.0,
            cos_phi: 0.0,
            sin_phi: 0.0,
        }
    }

    pub fn validate(&self) -> Result<(), SpiceBackendError> {
        if self.code.trim().is_empty() {
            return Err(SpiceBackendError::InvalidObserverSite {
                code: self.code.clone(),
                message: "code must not be empty".to_string(),
            });
        }
        if self.longitude_deg.is_finite() && self.cos_phi.is_finite() && self.sin_phi.is_finite() {
            return Ok(());
        }
        Err(SpiceBackendError::InvalidObserverSite {
            code: self.code.clone(),
            message: "longitude, cos_phi, and sin_phi must be finite".to_string(),
        })
    }

    fn itrf93_state(&self) -> [f64; 6] {
        let (sin_lon, cos_lon) = self.longitude_deg.to_radians().sin_cos();
        let unit = [cos_lon * self.cos_phi, sin_lon * self.cos_phi, self.sin_phi];
        let position = scale3(&unit, EARTH_EQUATORIAL_RADIUS_AU);
        let rotation_direction = [unit[1], -unit[0], 0.0];
        let velocity = scale3(
            &rotation_direction,
            -EARTH_ROTATION_RAD_PER_DAY * EARTH_EQUATORIAL_RADIUS_AU,
        );
        [
            position[0],
            position[1],
            position[2],
            velocity[0],
            velocity[1],
            velocity[2],
        ]
    }
}

impl Default for AdamCoreSpiceBackend {
    fn default() -> Self {
        Self::new()
    }
}

/// Result of the native [`AdamCoreSpiceBackend::transform_coordinates`]
/// orchestrator: transformed state values (`n * ncols`, `ncols` = 13 for
/// Keplerian output else 6) and, when the input carried covariance, the
/// propagated covariance (`n * 36`, row-major 6x6 per row).
#[derive(Debug, Clone)]
pub struct TransformOutput {
    pub values: Vec<f64>,
    pub ncols: usize,
    pub covariance: Option<Vec<f64>>,
}

impl AdamCoreSpiceBackend {
    pub fn new() -> Self {
        Self {
            kernels: Vec::new(),
            pool: KernelPool::new(),
            custom_names: HashMap::new(),
            obscodes: HashMap::new(),
            spkez_state_cache: Mutex::new(SpkezStateCache::default()),
            #[cfg(test)]
            probe_spkez_cache_lock_scope: false,
        }
    }

    /// Clear the fused perturber-state epoch cache (semantic result cache;
    /// cleared by `adam_core.utils.spice.clear_spkez_cache` and before every
    /// native benchmark sample per the cache policy).
    pub fn clear_spkez_state_cache(&self) {
        self.spkez_state_cache
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clear();
    }

    /// Number of entries in the fused perturber-state epoch cache
    /// (diagnostics/tests).
    pub fn spkez_state_cache_len(&self) -> usize {
        self.spkez_state_cache
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .map
            .len()
    }

    /// Fused legacy `get_perturber_state` core: dedup rows by integer TDB
    /// epoch (first-appearance order), probe the bounded forward/reverse
    /// state cache, run one batched SPK query for the misses using split TDB
    /// epoch ET arithmetic (without absolute float-MJD projection), convert
    /// km/km-s -> AU/AU-day with the established divide-by-unit-vector order
    /// (`x / KM_PER_AU`, `v / (KM_PER_AU / SECONDS_PER_DAY)`), fill both
    /// forward and negated reverse cache entries, and gather to input row
    /// order. Returns flat `N * 6` states.
    pub fn perturber_states_cached(
        &self,
        target: i32,
        observer: i32,
        frame: &str,
        days: &[i64],
        nanos: &[i64],
        cache_maxsize: usize,
    ) -> Result<Vec<f64>, SpiceBackendError> {
        let n = days.len();
        let mut slot_of: HashMap<(i64, i64), usize> = HashMap::new();
        let mut unique: Vec<(i64, i64)> = Vec::new();
        let mut inverse: Vec<usize> = Vec::with_capacity(n);
        for row in 0..n {
            let key = (days[row], nanos[row]);
            let slot = *slot_of.entry(key).or_insert_with(|| {
                unique.push(key);
                unique.len() - 1
            });
            inverse.push(slot);
        }

        // Cache mutation is isolated from the immutable kernel registry and
        // pool. Concurrent scientific readers therefore share the outer
        // backend RwLock and serialize only this small semantic cache.
        let mut cache = self
            .spkez_state_cache
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let mut states: Vec<[f64; 6]> = vec![[0.0; 6]; unique.len()];
        let mut missing: Vec<usize> = Vec::new();
        for (slot, &(epoch_days, epoch_nanos)) in unique.iter().enumerate() {
            let forward = SpkezStateKey {
                target,
                observer,
                frame: frame.to_string(),
                days: epoch_days,
                nanos: epoch_nanos,
            };
            if let Some(state) = cache.get(&forward) {
                states[slot] = state;
                continue;
            }
            let reverse = SpkezStateKey {
                target: observer,
                observer: target,
                frame: frame.to_string(),
                days: epoch_days,
                nanos: epoch_nanos,
            };
            if let Some(state) = cache.get(&reverse) {
                let negated = [
                    -state[0], -state[1], -state[2], -state[3], -state[4], -state[5],
                ];
                states[slot] = negated;
                cache.put(forward, negated, cache_maxsize);
                continue;
            }
            missing.push(slot);
        }
        drop(cache);

        if !missing.is_empty() {
            // This immediate, non-blocking test probe guards the lock boundary:
            // no cache guard may cross into SPK resolution, whose large batches
            // enter Rayon below.
            #[cfg(test)]
            if self.probe_spkez_cache_lock_scope {
                match self.spkez_state_cache.try_lock() {
                    Ok(probe) => drop(probe),
                    Err(std::sync::TryLockError::Poisoned(error)) => drop(error.into_inner()),
                    Err(std::sync::TryLockError::WouldBlock) => {
                        panic!("SPKEZ cache mutex is held across SPK batch resolution")
                    }
                }
            }

            let miss_times = TimeArray::from_parts(
                TimeScale::Tdb,
                missing.iter().map(|&slot| unique[slot].0).collect(),
                missing.iter().map(|&slot| unique[slot].1).collect(),
            )?;
            let ets = miss_times.tdb_et_seconds()?;
            let flat = self.spkez_batch(target, observer, frame, &ets)?;
            let mut cache = self
                .spkez_state_cache
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            // Legacy `batched / scale` conversion vector.
            let unit = [
                KM_PER_AU,
                KM_PER_AU,
                KM_PER_AU,
                KM_PER_AU / SECONDS_PER_DAY,
                KM_PER_AU / SECONDS_PER_DAY,
                KM_PER_AU / SECONDS_PER_DAY,
            ];
            for (local, &slot) in missing.iter().enumerate() {
                let mut state = [0.0_f64; 6];
                for column in 0..6 {
                    state[column] = flat[local * 6 + column] / unit[column];
                }
                states[slot] = state;
                let (epoch_days, epoch_nanos) = unique[slot];
                cache.put(
                    SpkezStateKey {
                        target,
                        observer,
                        frame: frame.to_string(),
                        days: epoch_days,
                        nanos: epoch_nanos,
                    },
                    state,
                    cache_maxsize,
                );
                cache.put(
                    SpkezStateKey {
                        target: observer,
                        observer: target,
                        frame: frame.to_string(),
                        days: epoch_days,
                        nanos: epoch_nanos,
                    },
                    [
                        -state[0], -state[1], -state[2], -state[3], -state[4], -state[5],
                    ],
                    cache_maxsize,
                );
            }
        }

        let mut out = Vec::with_capacity(n * 6);
        for &slot in &inverse {
            out.extend_from_slice(&states[slot]);
        }
        Ok(out)
    }

    /// Parse and cache MPC observatory parallax coefficients (the JSON shipped
    /// by the Python `mpc_obscodes` package). Space-based codes with non-finite
    /// geodetics are skipped. Returns the number of ground sites loaded. The
    /// obscodes table lives in the process-global backend so both the
    /// `Observers.from_codes` fast path and the coordinate-transform
    /// orchestrator resolve observatory origins from one shared source.
    pub fn load_mpc_obscodes(&mut self, json: &str) -> Result<usize, SpiceBackendError> {
        self.obscodes = parse_mpc_obscodes(json)?;
        Ok(self.obscodes.len())
    }

    /// Number of MPC observatory ground sites currently loaded.
    pub fn mpc_obscodes_loaded(&self) -> usize {
        self.obscodes.len()
    }

    /// Look up a loaded MPC observatory ground site by code (used by the
    /// transform orchestrator to resolve observatory-code origins).
    pub fn ground_observer_site(&self, code: &str) -> Option<&GroundObserverSite> {
        self.obscodes.get(code)
    }

    /// Single-crossing `Observers.from_codes` state generation: per-row
    /// dictionary-encoded observatory codes (`unique_codes` + `code_indices`
    /// dictionary slots) and `times` -> ground-observer states (flat `N*6`) in
    /// `frame` relative to `origin`. Rows are grouped by code so each distinct
    /// site makes one batched `ground_observer_state` call.
    pub fn observer_states_from_codes(
        &self,
        unique_codes: &[String],
        code_indices: &[usize],
        times: &TimeArray,
        frame: Frame,
        origin: &OriginId,
    ) -> Result<Vec<f64>, SpiceBackendError> {
        if code_indices.len() != times.len() {
            return Err(SchemaError::LengthMismatch {
                field: "observer_states.code_indices".to_string(),
                expected: times.len(),
                actual: code_indices.len(),
            }
            .into());
        }
        let mut groups: Vec<Vec<usize>> = vec![Vec::new(); unique_codes.len()];
        for (row, &slot) in code_indices.iter().enumerate() {
            groups
                .get_mut(slot)
                .ok_or_else(|| {
                    SpiceBackendError::ObsCodes(
                        "code_indices reference a missing dictionary slot".to_string(),
                    )
                })?
                .push(row);
        }
        let mut out = vec![f64::NAN; code_indices.len() * 6];
        for (slot, rows) in groups.iter().enumerate() {
            if rows.is_empty() {
                continue;
            }
            let code = &unique_codes[slot];
            let epochs: Vec<Epoch> = rows.iter().map(|&row| times.epochs[row]).collect();
            let group_times = TimeArray::new(times.scale, epochs)?;
            let coordinates = if let Some(site) = self.obscodes.get(code.as_str()) {
                // MPC observatory codes deliberately win over numeric NAIF text.
                // For example, "007" is an observatory code, not body 7.
                self.ground_observer_state(site, &group_times, frame, origin)?
            } else {
                let body_id = match parse_numeric_observer_id(code)? {
                    Some(body_id) => body_id,
                    None => self.bodn2c(code).map_err(|_| {
                        SpiceBackendError::InvalidObserverSite {
                            code: code.clone(),
                            message: format!(
                                "{code} is not a valid MPC observatory code and was not found in SPICE kernels."
                            ),
                        }
                    })?,
                };
                // The shared typed-NAIF path asks SpiceKit 0.3 to compose the
                // selected route into the requested output frame, after this
                // string API has applied MPC/name precedence.
                self.observer_states_from_naif_id(body_id, &group_times, frame, origin)?
            };
            let values = coordinates.values.cartesian().ok_or_else(|| {
                SpiceBackendError::NotCovered(
                    "ground observer states were not Cartesian".to_string(),
                )
            })?;
            for (group_row, &row) in rows.iter().enumerate() {
                out[row * 6..row * 6 + 6].copy_from_slice(&values[group_row]);
            }
        }
        Ok(out)
    }

    /// Resolve one explicit integer NAIF observer without text/MPC lookup.
    ///
    /// This is the shared checked state path for the typed Python API and for
    /// string codes only after their separate MPC/name precedence has resolved
    /// an integer. Caller-facing labels are intentionally outside this method.
    pub fn observer_states_from_naif_id(
        &self,
        body_id: i32,
        times: &TimeArray,
        frame: Frame,
        origin: &OriginId,
    ) -> Result<CoordinateBatch, SpiceBackendError> {
        self.state_batch(&OriginId::Naif(body_id), origin, frame, times)
    }

    /// Paths of every kernel currently loaded, in load order. The `kernels`
    /// Vec is the registry: `furnsh` is idempotent by path and `unload`
    /// removes by path, so this is the single source of truth for "what is
    /// loaded" (superseding the former Python-side registered-kernels set).
    pub fn registered_kernels(&self) -> Vec<String> {
        self.kernels
            .iter()
            .map(|kernel| kernel.path().display().to_string())
            .collect()
    }

    fn is_path_registered(&self, path: &Path) -> bool {
        self.kernels.iter().any(|kernel| kernel.path() == path)
    }

    /// Whether `path` is currently loaded. Component-equivalent spellings
    /// (for example repeated separators or `.`) have the same identity as the
    /// Rust kernel pool; symlinks remain distinct paths.
    pub fn is_registered(&self, path: &str) -> bool {
        self.is_path_registered(Path::new(path))
    }

    /// Unload every kernel and clear all custom name bindings. Used for test
    /// isolation (a Rust-level reset of the process-global backend) and any
    /// caller that needs a clean kernel pool.
    pub fn clear(&mut self) {
        self.kernels.clear();
        self.pool.clear();
        self.custom_names.clear();
        self.obscodes.clear();
    }

    /// Native `transform_coordinates`: the full composition -- representation
    /// change, origin translation via SPICE (perturber or observatory), and
    /// constant-frame rotation, with covariance forward-AD when covariance is
    /// supplied -- in one call, using this backend for the origin shift. This
    /// is the Rust-native equivalent of the legacy public `transform_coordinates`
    /// (same name per the surface-parity requirement).
    ///
    /// `target_origin = None` preserves each row's input origin (no shift).
    /// Origin-translation vectors are resolved in the INPUT frame and applied
    /// before frame rotation. Returns `Ok(None)` for combinations this native
    /// path does not yet cover (time-varying ITRF93 frames), signalling the
    /// caller to fall back to the legacy composition.
    #[allow(clippy::too_many_arguments)]
    pub fn transform_coordinates(
        &self,
        coords_flat: &[f64],
        covariance_flat: Option<&[f64]>,
        rep_in: Representation,
        rep_out: Representation,
        frame_in: Frame,
        frame_out: Frame,
        origins: &OriginArray,
        target_origin: Option<&OriginId>,
        times: &TimeArray,
        t0: &[f64],
        mu: &[f64],
        a: f64,
        f: f64,
        max_iter: usize,
        tol: f64,
    ) -> Result<Option<TransformOutput>, SpiceBackendError> {
        // The transform kernels use the crate-level coords `Frame` (the SPICE
        // backend and this method use the schema `types::Frame`) and only
        // support constant ecliptic<->equatorial rotation. Time-varying ITRF93
        // and unspecified frames are not handled by this native path yet and
        // fall back to the legacy composition (`Ok(None)`).
        // Unspecified frames are not transformable natively.
        if frame_in == Frame::Unspecified || frame_out == Frame::Unspecified {
            return Ok(None);
        }
        let to_kernel_frame = |frame: Frame| match frame {
            Frame::Ecliptic => KernelFrame::Ecliptic,
            Frame::Equatorial => KernelFrame::Equatorial,
            Frame::Itrf93 => KernelFrame::Itrf93,
            Frame::Unspecified => unreachable!("unspecified frames handled above"),
        };

        // Input non-Cartesian conversion uses each row's input-origin mu.
        // Keplerian/cometary output after an origin shift must instead use the
        // target-origin mu (legacy translates Cartesian first, then constructs
        // the output representation at the new origin).
        let target_mu_values;
        let mu_out = if matches!(
            rep_out,
            Representation::Keplerian | Representation::Cometary
        ) {
            match target_origin {
                Some(target) => {
                    target_mu_values = vec![origin_mu_au3_day2(target)?; times.len()];
                    target_mu_values.as_slice()
                }
                None => mu,
            }
        } else {
            mu
        };

        // Origin-translation vectors (resolved in the INPUT frame), applied as
        // a constant offset before frame rotation. Skip when there is no origin
        // change.
        let translation_flat: Option<Vec<f64>> = match target_origin {
            Some(target) if origins.origins.iter().any(|origin| origin != target) => {
                let vectors = self.origin_translation_vectors(origins, target, frame_in, times)?;
                Some(vectors.into_iter().flatten().collect())
            }
            _ => None,
        };

        // An ITRF93 frame CHANGE needs a time-varying (per-epoch) rotation that
        // the constant-frame kernel does not provide; same-frame ITRF93 (no
        // change) and ecliptic<->equatorial go through the constant path below.
        let itrf93_frame_change =
            frame_in != frame_out && (frame_in == Frame::Itrf93 || frame_out == Frame::Itrf93);
        if itrf93_frame_change {
            // Only Cartesian input is supported for the time-varying rotation
            // (matches the legacy _rust_transform_supports contract).
            if rep_in != Representation::Cartesian {
                return Ok(None);
            }
            // Origin shift in the input frame first (covariance-invariant),
            // then the time-varying rotation of state + covariance.
            let mut cart = coords_flat.to_vec();
            if let Some(shift) = translation_flat.as_deref() {
                for (value, delta) in cart.iter_mut().zip(shift.iter()) {
                    *value += delta;
                }
            }
            let (rotated, rotated_cov) =
                self.rotate_time_varying(&cart, covariance_flat, frame_in, frame_out, times)?;
            if rep_out == Representation::Cartesian {
                return Ok(Some(TransformOutput {
                    values: rotated,
                    ncols: 6,
                    covariance: rotated_cov,
                }));
            }
            // Representation conversion in the (now target) frame: identity
            // frame rotation with covariance forward-AD.
            let ktarget = to_kernel_frame(frame_out);
            return Ok(Some(match rotated_cov.as_deref() {
                Some(cov) => {
                    let rows = rotated.len() / 6;
                    let dimension = if rows > 0 && cov.len() == rows * 81 {
                        9
                    } else {
                        6
                    };
                    let (values, cov_out) = transform_with_covariance_flat(
                        &rotated,
                        cov,
                        dimension,
                        Representation::Cartesian,
                        rep_out,
                        ktarget,
                        ktarget,
                        t0,
                        mu_out,
                        mu_out,
                        a,
                        f,
                        max_iter,
                        tol,
                        None,
                    );
                    TransformOutput {
                        values,
                        ncols: 6,
                        covariance: Some(cov_out),
                    }
                }
                None => {
                    let (values, ncols) = transform_values_flat6(
                        &rotated,
                        Representation::Cartesian,
                        rep_out,
                        ktarget,
                        ktarget,
                        t0,
                        mu_out,
                        mu_out,
                        a,
                        f,
                        max_iter,
                        tol,
                        None,
                    )
                    .map_err(SpiceBackendError::NotCovered)?;
                    TransformOutput {
                        values,
                        ncols,
                        covariance: None,
                    }
                }
            }));
        }

        // Constant-frame path: same-frame (any frame, no rotation) or
        // ecliptic<->equatorial constant rotation, plus representation change
        // and covariance forward-AD, in one kernel call.
        let kframe_in = to_kernel_frame(frame_in);
        let kframe_out = to_kernel_frame(frame_out);
        if let Some(cov) = covariance_flat {
            let rows = coords_flat.len() / 6;
            let elements_per_row = cov.len().checked_div(rows).ok_or_else(|| {
                SpiceBackendError::NotCovered(
                    "covariance rows must match coordinate rows".to_string(),
                )
            })?;
            let dimension = (elements_per_row as f64).sqrt() as usize;
            if dimension * dimension != elements_per_row || !matches!(dimension, 6 | 9) {
                return Err(SpiceBackendError::NotCovered(format!(
                    "covariance dimension must be 6 or 9, got {elements_per_row} elements per row"
                )));
            }
            let (values, cov_out) = transform_with_covariance_flat(
                coords_flat,
                cov,
                dimension,
                rep_in,
                rep_out,
                kframe_in,
                kframe_out,
                t0,
                mu,
                mu_out,
                a,
                f,
                max_iter,
                tol,
                translation_flat.as_deref(),
            );
            Ok(Some(TransformOutput {
                values,
                ncols: 6,
                covariance: Some(cov_out),
            }))
        } else {
            let (values, ncols) = transform_values_flat6(
                coords_flat,
                rep_in,
                rep_out,
                kframe_in,
                kframe_out,
                t0,
                mu,
                mu_out,
                a,
                f,
                max_iter,
                tol,
                translation_flat.as_deref(),
            )
            .map_err(SpiceBackendError::NotCovered)?;
            Ok(Some(TransformOutput {
                values,
                ncols,
                covariance: None,
            }))
        }
    }

    /// Load an ordered set of kernel paths through the Rust-owned registry.
    ///
    /// Path validation, format detection, parsing, load-order semantics, and
    /// duplicate suppression all remain inside this backend. This is the
    /// shared standalone/Python initialization entry point.
    pub fn initialize_kernels<P: AsRef<Path>>(
        &mut self,
        paths: &[P],
    ) -> Result<(), SpiceBackendError> {
        for path in paths {
            self.furnsh(path)?;
        }
        Ok(())
    }

    pub fn furnsh<P: AsRef<Path>>(&mut self, path: P) -> Result<(), SpiceBackendError> {
        let path = path.as_ref();
        let path_s = path.display().to_string();
        if self.is_path_registered(path) {
            return Ok(());
        }

        match peek_daf_idword(path)? {
            Some(idword) if idword.starts_with(b"DAF/SPK") => {
                // KernelPool owns parsing, route selection, frame composition,
                // and the loaded reader. Register the component-equivalent path
                // only after furnish succeeds so both lifetimes stay atomic.
                self.pool
                    .furnish(path)
                    .map_err(|source| furnish_error(path_s.clone(), source))?;
                self.kernels.push(Kernel::Spk {
                    path: path.to_path_buf(),
                });
            }
            Some(idword) if idword.starts_with(b"DAF/PCK") => {
                self.pool
                    .furnish(path)
                    .map_err(|source| furnish_error(path_s.clone(), source))?;
                self.kernels.push(Kernel::Pck {
                    path: path.to_path_buf(),
                });
            }
            _ => {
                let content =
                    parse_text_kernel(path).map_err(|source| SpiceBackendError::TextKernel {
                        path: path_s.clone(),
                        source,
                    })?;
                if content.is_empty() {
                    return Err(SpiceBackendError::UnsupportedTextKernel { path: path_s });
                }
                let has_bindings = !content.bindings.is_empty();
                self.kernels.push(Kernel::Text {
                    path: path.to_path_buf(),
                    content,
                });
                if has_bindings {
                    self.rebuild_name_index();
                }
            }
        }
        Ok(())
    }

    pub fn unload<P: AsRef<Path>>(&mut self, path: P) {
        let path = path.as_ref();
        self.pool.unload(path);
        let mut had_text = false;
        self.kernels.retain(|kernel| {
            if kernel.path() != path {
                return true;
            }
            had_text |= matches!(kernel, Kernel::Text { .. });
            false
        });
        if had_text {
            self.rebuild_name_index();
        }
    }

    pub fn spkez(
        &self,
        target: i32,
        et: f64,
        frame: &str,
        observer: i32,
    ) -> Result<[f64; 6], SpiceBackendError> {
        let states = self.spkez_batch(target, observer, frame, &[et])?;
        Ok([
            states[0], states[1], states[2], states[3], states[4], states[5],
        ])
    }

    pub fn spkez_batch(
        &self,
        target: i32,
        observer: i32,
        frame: &str,
        ets: &[f64],
    ) -> Result<Vec<f64>, SpiceBackendError> {
        self.try_spk_state_batch(target, observer, frame, ets)
    }

    pub fn pxform_batch(
        &self,
        frame_from: &str,
        frame_to: &str,
        ets: &[f64],
    ) -> Result<Vec<f64>, SpiceBackendError> {
        self.try_pxform_batch(frame_from, frame_to, ets)
    }

    pub fn sxform_batch(
        &self,
        frame_from: &str,
        frame_to: &str,
        ets: &[f64],
    ) -> Result<Vec<f64>, SpiceBackendError> {
        self.try_sxform_batch(frame_from, frame_to, ets, "sxform")
    }

    pub fn bodn2c(&self, name: &str) -> Result<i32, SpiceBackendError> {
        let key = normalize_name(name);
        if let Some(&code) = self.custom_names.get(&key) {
            return Ok(code);
        }
        spicekit_bodn2c(name).map_err(SpiceBackendError::NaifId)
    }

    pub fn bodc2n(&self, code: i32) -> Result<&'static str, SpiceBackendError> {
        spicekit_bodc2n(code).map_err(SpiceBackendError::NaifId)
    }

    pub fn resolve_origin_id(&self, origin: &OriginId) -> Result<i32, SpiceBackendError> {
        match origin {
            OriginId::SolarSystemBarycenter => Ok(0),
            OriginId::Naif(id) => Ok(*id),
            OriginId::Named(name) if name == "SOLAR_SYSTEM_BARYCENTER" => Ok(0),
            OriginId::Named(name) => self.bodn2c(name),
        }
    }

    pub fn frame_pxform_matrices(
        &self,
        frame_from: Frame,
        frame_to: Frame,
        times: &TimeArray,
    ) -> Result<Vec<[[f64; 3]; 3]>, SpiceBackendError> {
        let ets = et_seconds(times)?;
        if let Some(rotation) = static_frame_rotation(frame_from, frame_to) {
            return Ok(vec![rotation; times.len()]);
        }
        let flat = self.pxform_batch(
            spice_frame_name(frame_from)?,
            spice_frame_name(frame_to)?,
            &ets,
        )?;
        Ok(unflatten3(&flat))
    }

    pub fn frame_sxform_matrices(
        &self,
        frame_from: Frame,
        frame_to: Frame,
        times: &TimeArray,
    ) -> Result<Vec<[[f64; 6]; 6]>, SpiceBackendError> {
        let ets = et_seconds(times)?;
        if let Some(rotation) = static_frame_rotation(frame_from, frame_to) {
            return Ok(vec![sxform_from_static_rotation(rotation); times.len()]);
        }
        let flat = self.sxform_batch(
            spice_frame_name(frame_from)?,
            spice_frame_name(frame_to)?,
            &ets,
        )?;
        Ok(unflatten6(&flat))
    }

    /// Time-varying (per-epoch) rotation of Cartesian states and optional
    /// covariance between `frame_in` and `frame_out`. Mirrors the Python
    /// `apply_time_varying_rotation`: fetch the per-epoch 6x6 sxform matrices
    /// (km, km/s), unit-convert each to AU, AU/day, then apply per-row
    /// `M @ state` and `M @ Sigma @ M^T`. Used for ITRF93<->inertial frame
    /// changes (ecliptic<->equatorial reduces to the shared static rotation).
    pub fn rotate_time_varying(
        &self,
        states_flat: &[f64],
        covariance_flat: Option<&[f64]>,
        frame_in: Frame,
        frame_out: Frame,
        times: &TimeArray,
    ) -> Result<(Vec<f64>, Option<Vec<f64>>), SpiceBackendError> {
        if !states_flat.len().is_multiple_of(6) {
            return Err(SpiceBackendError::NotCovered(
                "states length must be a multiple of 6".to_string(),
            ));
        }
        let n = states_flat.len() / 6;
        let matrices = self.frame_sxform_matrices(frame_in, frame_out, times)?;
        if matrices.len() != n {
            return Err(SpiceBackendError::NotCovered(
                "sxform matrix count must match state rows".to_string(),
            ));
        }
        // sxform is km / km-s; states are AU / AU-day. With the diagonal unit
        // matrix U = diag(KM_PER_AU x3, KM_PER_AU/SECONDS_PER_DAY x3), the
        // AU-frame rotation is inv(U) @ M @ U, i.e. per element
        // M_aud[i][j] = M_km[i][j] * u[j] / u[i].
        let c_pos = KM_PER_AU;
        let c_vel = KM_PER_AU / SECONDS_PER_DAY;
        let u = [c_pos, c_pos, c_pos, c_vel, c_vel, c_vel];
        let mut matrices_flat = Vec::with_capacity(n * 36);
        for m in &matrices {
            for i in 0..6 {
                for j in 0..6 {
                    matrices_flat.push(m[i][j] * u[j] / u[i]);
                }
            }
        }
        // One matrix per row, so the per-row index is the identity mapping.
        let time_index: Vec<usize> = (0..n).collect();
        let Some(covariance) = covariance_flat else {
            let (rotated, _) =
                rotate_cartesian_time_varying_flat6(states_flat, &[], &time_index, &matrices_flat)
                    .map_err(|err| SpiceBackendError::NotCovered(err.to_string()))?;
            return Ok((rotated, None));
        };
        if n == 0 {
            return Ok((Vec::new(), Some(Vec::new())));
        }
        let elements_per_row = covariance.len().checked_div(n).ok_or_else(|| {
            SpiceBackendError::NotCovered(
                "covariance rows must match time-varying rotation state rows".to_string(),
            )
        })?;
        let dimension = match elements_per_row {
            36 => 6,
            81 => 9,
            _ => {
                return Err(SpiceBackendError::NotCovered(format!(
                    "time-varying covariance dimension must be 6 or 9, got {elements_per_row} elements per row"
                )));
            }
        };
        if covariance.len() != n * elements_per_row {
            return Err(SpiceBackendError::NotCovered(
                "covariance rows must match time-varying rotation state rows".to_string(),
            ));
        }
        let coordinate_covariance = if dimension == 6 {
            covariance.to_vec()
        } else {
            let mut coordinate_covariance = Vec::with_capacity(n * 36);
            for row in covariance.chunks_exact(81) {
                for coordinate_row in 0..6 {
                    coordinate_covariance
                        .extend_from_slice(&row[coordinate_row * 9..coordinate_row * 9 + 6]);
                }
            }
            coordinate_covariance
        };
        let (rotated, rotated_coordinate_covariance) = rotate_cartesian_time_varying_flat6(
            states_flat,
            &coordinate_covariance,
            &time_index,
            &matrices_flat,
        )
        .map_err(|err| SpiceBackendError::NotCovered(err.to_string()))?;
        if dimension == 6 {
            return Ok((rotated, Some(rotated_coordinate_covariance)));
        }

        let mut rotated_covariance = vec![f64::NAN; n * 81];
        for row_index in 0..n {
            let source = &covariance[row_index * 81..(row_index + 1) * 81];
            let destination = &mut rotated_covariance[row_index * 81..(row_index + 1) * 81];
            let coordinate_only = (0..9).all(|row| {
                (0..9).all(|column| row < 6 && column < 6 || source[row * 9 + column].is_nan())
            });
            for row in 0..6 {
                destination[row * 9..row * 9 + 6].copy_from_slice(
                    &rotated_coordinate_covariance
                        [row_index * 36 + row * 6..row_index * 36 + row * 6 + 6],
                );
            }
            if coordinate_only {
                continue;
            }
            if source.iter().any(|value| value.is_nan()) {
                destination.fill(f64::NAN);
                continue;
            }
            let matrix = &matrices_flat[row_index * 36..(row_index + 1) * 36];
            for output_row in 0..6 {
                for parameter in 6..9 {
                    destination[output_row * 9 + parameter] = (0..6)
                        .map(|input| matrix[output_row * 6 + input] * source[input * 9 + parameter])
                        .sum();
                    destination[parameter * 9 + output_row] = (0..6)
                        .map(|input| source[parameter * 9 + input] * matrix[output_row * 6 + input])
                        .sum();
                }
            }
            for row in 6..9 {
                destination[row * 9 + 6..row * 9 + 9]
                    .copy_from_slice(&source[row * 9 + 6..row * 9 + 9]);
            }
        }
        Ok((rotated, Some(rotated_covariance)))
    }

    pub fn state_vectors(
        &self,
        target: &OriginId,
        origin: &OriginId,
        frame: Frame,
        times: &TimeArray,
    ) -> Result<Vec<[f64; 6]>, SpiceBackendError> {
        let target_code = self.resolve_origin_id(target)?;
        let origin_code = self.resolve_origin_id(origin)?;
        if target_code == origin_code {
            return Ok(vec![[0.0; 6]; times.len()]);
        }

        let ets = et_seconds(times)?;
        let states = self.spkez_batch(target_code, origin_code, spice_frame_name(frame)?, &ets)?;
        Ok(km_kms_to_au_day(&states))
    }

    pub fn state_batch(
        &self,
        target: &OriginId,
        origin: &OriginId,
        frame: Frame,
        times: &TimeArray,
    ) -> Result<CoordinateBatch, SpiceBackendError> {
        let states = self.state_vectors(target, origin, frame, times)?;
        CoordinateBatch::cartesian(
            states,
            frame,
            OriginArray::repeat(origin.clone(), times.len()),
            Some(times.clone()),
            None,
        )
        .map_err(SpiceBackendError::from)
    }

    /// Single-crossing perturber-MOID orchestrator: for each perturber, fetch
    /// its per-epoch state relative to `origin` (spkez) and run the batched
    /// Rust MOID kernel against the `primary` Cartesian orbits, all in Rust.
    /// Returns `(moids, dt_mins)`, each laid out perturber-major then
    /// orbit-minor (`p * n + i`), matching the Python veneer's row assembly.
    pub fn calculate_perturber_moids(
        &self,
        primary_flat: &[f64],
        mus: &[f64],
        times: &TimeArray,
        perturbers: &[OriginId],
        frame: Frame,
        origin: &OriginId,
    ) -> Result<(Vec<f64>, Vec<f64>), SpiceBackendError> {
        if !primary_flat.len().is_multiple_of(6) {
            return Err(SpiceBackendError::NotCovered(
                "primary states must be a multiple of 6".to_string(),
            ));
        }
        let n = primary_flat.len() / 6;
        if mus.len() != n {
            return Err(SpiceBackendError::NotCovered(
                "mus length must match primary orbit rows".to_string(),
            ));
        }
        if times.len() != n {
            return Err(SpiceBackendError::NotCovered(
                "times length must match primary orbit rows".to_string(),
            ));
        }
        if self.kernels.is_empty() {
            return Err(SpiceBackendError::NotCovered(
                "SPICE backend has no loaded kernels; initialize it with explicit kernel paths before calculating perturber MOIDs"
                    .to_string(),
            ));
        }
        let mut moids = Vec::with_capacity(perturbers.len() * n);
        let mut dt_mins = Vec::with_capacity(perturbers.len() * n);
        for perturber in perturbers {
            let secondary = self.state_vectors(perturber, origin, frame, times)?;
            let secondary_flat: Vec<f64> = secondary.iter().flatten().copied().collect();
            let (m, dt) =
                calculate_moid_batch(primary_flat, &secondary_flat, mus).map_err(|error| {
                    SpiceBackendError::NotCovered(format!(
                        "global MOID solver failed for perturber {} row {}: {}",
                        perturber.code(),
                        error.row,
                        error.source
                    ))
                })?;
            moids.extend(m);
            dt_mins.extend(dt);
        }
        Ok((moids, dt_mins))
    }

    pub fn origin_translation_vectors(
        &self,
        origins: &OriginArray,
        target_origin: &OriginId,
        frame: Frame,
        times: &TimeArray,
    ) -> Result<Vec<[f64; 6]>, SpiceBackendError> {
        if origins.len() != times.len() {
            return Err(SchemaError::LengthMismatch {
                field: "origin_translation.origins".to_string(),
                expected: times.len(),
                actual: origins.len(),
            }
            .into());
        }

        let target_code = self.resolve_origin_id(target_origin)?;
        let all_ets = et_seconds(times)?;
        let mut out = vec![[0.0; 6]; times.len()];
        for (source, indices) in unique_origin_indices(origins) {
            // Perturber origins (NAIF bodies / OriginCodes) resolve to a NAIF
            // id and translate via spkez; MPC observatory-code origins do not
            // resolve as bodies and instead translate via the loaded obscodes
            // ground-observer state. This mirrors the Python
            // _resolve_origin_translation_vectors dispatch (perturber first,
            // then observatory) so the transform orchestrator can shift either
            // kind of origin natively.
            match self.resolve_origin_id(&source) {
                Ok(source_code) => {
                    if source_code == target_code {
                        continue;
                    }
                    let ets = indices.iter().map(|&i| all_ets[i]).collect::<Vec<_>>();
                    let flat =
                        self.spkez_batch(source_code, target_code, spice_frame_name(frame)?, &ets)?;
                    let states = km_kms_to_au_day(&flat);
                    for (state, &row) in states.iter().zip(indices.iter()) {
                        out[row] = *state;
                    }
                }
                Err(_) => {
                    let code = source.code();
                    let site = self.obscodes.get(&code).ok_or_else(|| {
                        SpiceBackendError::InvalidObserverSite {
                            code: code.clone(),
                            message: "unknown origin: not a NAIF body or loaded observatory code"
                                .to_string(),
                        }
                    })?;
                    let epochs: Vec<Epoch> = indices.iter().map(|&i| times.epochs[i]).collect();
                    let group_times = TimeArray::new(times.scale, epochs)?;
                    let coords =
                        self.ground_observer_state(site, &group_times, frame, target_origin)?;
                    let values = coords.values.cartesian().ok_or_else(|| {
                        SpiceBackendError::NotCovered(
                            "observer states were not Cartesian".to_string(),
                        )
                    })?;
                    for (state, &row) in values.iter().zip(indices.iter()) {
                        out[row] = *state;
                    }
                }
            }
        }
        Ok(out)
    }

    pub fn coordinate_origin_translation_vectors(
        &self,
        coordinates: &CoordinateBatch,
        target_origin: &OriginId,
    ) -> Result<Vec<[f64; 6]>, SpiceBackendError> {
        let times = coordinates
            .times
            .as_ref()
            .ok_or_else(|| SchemaError::MissingRequiredField("coordinates.time".to_string()))?;
        self.origin_translation_vectors(
            &coordinates.origins,
            target_origin,
            coordinates.frame,
            times,
        )
    }

    pub fn ground_observer_state(
        &self,
        site: &GroundObserverSite,
        times: &TimeArray,
        frame: Frame,
        origin: &OriginId,
    ) -> Result<CoordinateBatch, SpiceBackendError> {
        site.validate()?;
        spice_frame_name(frame)?;

        let topocentric = site.itrf93_state();

        // Deduplicate epochs so the expensive SPICE lookups (Earth ephemeris
        // via spkez, ITRF93->frame rotation via pxform) run once per DISTINCT
        // epoch and scatter back to rows. Mirrors the legacy
        // get_mpc_observer_state vectorization (np.unique + inverse indices):
        // many rows sharing exposure epochs (surveys / ephemeris grids) no
        // longer repeat identical per-row SPICE calls, which is what dominates
        // this SPICE-bound path.
        let (unique_times, inverse) = dedup_epochs(times)?;
        // When every epoch is distinct the dedup collapses nothing and the
        // scatter is the identity, so we can use the per-epoch states directly
        // and avoid an extra O(n) copy pass -- keeping the common
        // per-observation (all-unique) case regression-free.
        let all_unique = unique_times.len() == times.len();

        let mut states = if frame == Frame::Itrf93 {
            vec![topocentric; times.len()]
        } else {
            let earth = self.state_vectors(&earth_origin(), origin, frame, &unique_times)?;
            let rotations = self.frame_pxform_matrices(Frame::Itrf93, frame, &unique_times)?;
            let unique_states: Vec<[f64; 6]> = earth
                .iter()
                .zip(rotations.iter())
                .map(|(earth_state, rotation)| {
                    let position =
                        rotate3(rotation, &[topocentric[0], topocentric[1], topocentric[2]]);
                    let velocity =
                        rotate3(rotation, &[topocentric[3], topocentric[4], topocentric[5]]);
                    let mut state = *earth_state;
                    add_position_velocity(&mut state, &position, &velocity);
                    state
                })
                .collect();
            if all_unique {
                unique_states
            } else {
                inverse.iter().map(|&slot| unique_states[slot]).collect()
            }
        };

        if frame == Frame::Itrf93 && self.resolve_origin_id(origin)? != EARTH_NAIF_ID {
            let unique_earth = self.state_vectors(&earth_origin(), origin, frame, &unique_times)?;
            for (state, &slot) in states.iter_mut().zip(inverse.iter()) {
                add_state(state, &unique_earth[slot]);
            }
        }

        CoordinateBatch::cartesian(
            states,
            frame,
            OriginArray::repeat(origin.clone(), times.len()),
            Some(times.clone()),
            None,
        )
        .map_err(SpiceBackendError::from)
    }

    fn rebuild_name_index(&mut self) {
        self.custom_names.clear();
        for k in &self.kernels {
            if let Kernel::Text { content, .. } = k {
                for binding in &content.bindings {
                    self.custom_names
                        .insert(normalize_name(&binding.name), binding.code);
                }
            }
        }
    }

    /// Most recently loaded structured `KPL/LSK` leapseconds-kernel content,
    /// or `None` if no LSK has been loaded. adam-core's `Timestamp.rescale()`
    /// uses ERFA for time-scale conversions, so this accessor is exposed for
    /// downstream introspection rather than being consumed internally.
    pub fn leapseconds(&self) -> Option<&LeapSecondsKernel> {
        self.kernels.iter().rev().find_map(|k| match k {
            Kernel::Text { content, .. } => content.leapseconds.as_ref(),
            _ => None,
        })
    }

    /// All Earth->ITRF93-style body-fixed frame associations parsed from
    /// loaded text kernels, in load order.
    pub fn frame_associations(&self) -> Vec<&FrameAssociation> {
        self.kernels
            .iter()
            .filter_map(|k| match k {
                Kernel::Text { content, .. } => Some(&content.frame_associations),
                _ => None,
            })
            .flat_map(|v| v.iter())
            .collect()
    }

    /// Per-epoch states through the pool, flattened. An uncovered epoch is
    /// a `NotCovered` error naming it.
    fn try_spk_state_batch(
        &self,
        target: i32,
        center: i32,
        frame: &str,
        ets: &[f64],
    ) -> Result<Vec<f64>, SpiceBackendError> {
        let what = format!(
            "rust SPK readers do not cover target={target} observer={center} frame={frame}"
        );
        let inertial = match frame {
            "J2000" | "ITRF93" => NaifFrame::J2000,
            "ECLIPJ2000" => NaifFrame::EclipJ2000,
            _ => return Err(SpiceBackendError::NotCovered(what)),
        };
        let states = resolve_chunked(ets, |chunk| {
            self.pool.spk_state_batch(target, center, inertial, chunk)
        })
        .map_err(|err| not_covered(&what, err))?;

        let mut out = Vec::with_capacity(ets.len() * 6);
        if frame == "ITRF93" {
            let sxform = self.try_sxform_batch("J2000", "ITRF93", ets, "sxform")?;
            for (i, state) in states.iter().enumerate() {
                let m = slice_to_mat6(&sxform[i * 36..(i + 1) * 36]);
                out.extend_from_slice(&apply_sxform(&m, state));
            }
        } else {
            for state in &states {
                out.extend_from_slice(state);
            }
        }
        Ok(out)
    }

    fn try_pxform_batch(
        &self,
        frame_from: &str,
        frame_to: &str,
        ets: &[f64],
    ) -> Result<Vec<f64>, SpiceBackendError> {
        let sx = self.try_sxform_batch(frame_from, frame_to, ets, "pxform")?;
        let mut out = Vec::with_capacity(ets.len() * 9);
        for i in 0..ets.len() {
            let base = i * 36;
            for r in 0..3 {
                for c in 0..3 {
                    out.push(sx[base + r * 6 + c]);
                }
            }
        }
        Ok(out)
    }

    /// Per-epoch inertial to body-fixed transforms through the pool,
    /// flattened 6x6. An uncovered epoch is a `NotCovered` error naming it.
    fn try_sxform_batch(
        &self,
        frame_from: &str,
        frame_to: &str,
        ets: &[f64],
        op: &str,
    ) -> Result<Vec<f64>, SpiceBackendError> {
        let what = format!("rust PCK readers do not cover {op}({frame_from},{frame_to})");
        let (inertial_name, body_name, body_is_to) =
            match (is_inertial(frame_from), is_inertial(frame_to)) {
                (true, false) => (frame_from, frame_to, true),
                (false, true) => (frame_to, frame_from, false),
                _ => return Err(SpiceBackendError::NotCovered(what)),
            };
        let body_frame =
            body_frame_code(body_name).map_err(|_| SpiceBackendError::NotCovered(what.clone()))?;
        let inertial = if inertial_name == "J2000" {
            NaifFrame::J2000
        } else {
            NaifFrame::EclipJ2000
        };
        let matrices = resolve_chunked(ets, |chunk| {
            self.pool.pck_sxform_batch(body_frame, inertial, chunk)
        })
        .map_err(|err| not_covered(&what, err))?;
        let mut out = Vec::with_capacity(ets.len() * 36);
        for m in &matrices {
            let m = if body_is_to { *m } else { invert_sxform(m) };
            out.extend(m.iter().flat_map(|row| row.iter()).copied());
        }
        Ok(out)
    }
}

/// Run `evaluate` over `ets`, serially below the spawn-tax threshold or when
/// already inside Rayon, and in chunks on Rayon only for a top-level call.
///
/// A caller may hold a non-reentrant lock across this query. Entering nested
/// Rayon could then execute unrelated work that needs that caller-owned lock.
/// Keeping the nested slice serial avoids that re-entry while retaining chunks
/// for ordinary top-level batch queries.
fn resolve_chunked<T, F>(ets: &[f64], evaluate: F) -> Result<Vec<T>, PoolError>
where
    T: Send,
    F: Fn(&[f64]) -> Result<Vec<T>, PoolError> + Sync,
{
    if ets.len() < RAYON_SERIAL_THRESHOLD_EPOCHS || rayon::current_thread_index().is_some() {
        return evaluate(ets);
    }
    let chunks: Vec<Vec<T>> = ets
        .par_chunks(RESOLVE_CHUNK_EPOCHS)
        .map(&evaluate)
        .collect::<Result<_, _>>()?;
    Ok(chunks.into_iter().flatten().collect())
}

/// `NotCovered` naming the uncovered epoch when the pool reports one.
fn not_covered(what: &str, err: PoolError) -> SpiceBackendError {
    SpiceBackendError::NotCovered(match err {
        PoolError::SpkInsufficientData { et, .. } | PoolError::PckInsufficientData { et, .. } => {
            format!("{what} at MJD {:.5} TDB", 51544.5 + et / SECONDS_PER_DAY)
        }
        other => format!("{what}: {other}"),
    })
}

/// Map a pool `furnish` failure onto the backend's open errors.
fn furnish_error(path: String, source: PoolError) -> SpiceBackendError {
    match source {
        PoolError::Spk(source) => SpiceBackendError::SpkOpen { path, source },
        PoolError::Pck(source) => SpiceBackendError::PckOpen { path, source },
        source => SpiceBackendError::Furnish { path, source },
    }
}

impl OriginTranslationProvider for AdamCoreSpiceBackend {
    fn origin_translation_vectors(
        &self,
        origins: &OriginArray,
        target_origin: &OriginId,
        frame: Frame,
        times: &TimeArray,
    ) -> SchemaResult<Vec<[f64; 6]>> {
        // Method-call syntax resolves to the inherent method (inherent methods
        // take precedence over trait methods), so this delegates to the SPICE
        // implementation and maps its error into the coords SchemaError surface.
        self.origin_translation_vectors(origins, target_origin, frame, times)
            .map_err(|err| SchemaError::InvalidRecordBatch(err.to_string()))
    }
}

/// Parse the MPC extended observatory-codes JSON (as shipped by the Python
/// `mpc_obscodes` package: an object keyed by observatory code whose values are
/// `{ "Longitude": f64, "cos": f64, "sin": f64, "Name": str }`) into
/// ground-observer sites. Space-based codes with null/non-finite geodetic
/// fields are skipped. This is the Rust-native source of topocentric parallax
/// coefficients, replacing the Python `Observers`/`get_observer_state` lookup;
/// the resulting [`GroundObserverSite`] feeds [`AdamCoreSpiceBackend::ground_observer_state`].
pub fn parse_mpc_obscodes(
    json: &str,
) -> Result<HashMap<String, GroundObserverSite>, SpiceBackendError> {
    let raw: HashMap<String, serde_json::Value> =
        serde_json::from_str(json).map_err(|err| SpiceBackendError::ObsCodes(err.to_string()))?;
    let mut sites = HashMap::with_capacity(raw.len());
    for (code, entry) in raw {
        let longitude = entry.get("Longitude").and_then(serde_json::Value::as_f64);
        let cos_phi = entry.get("cos").and_then(serde_json::Value::as_f64);
        let sin_phi = entry.get("sin").and_then(serde_json::Value::as_f64);
        let (Some(longitude), Some(cos_phi), Some(sin_phi)) = (longitude, cos_phi, sin_phi) else {
            continue;
        };
        if !(longitude.is_finite() && cos_phi.is_finite() && sin_phi.is_finite()) {
            continue;
        }
        let site = GroundObserverSite::new(code.clone(), longitude, cos_phi, sin_phi)?;
        sites.insert(code, site);
    }
    Ok(sites)
}

pub fn builtin_bodn2c(name: &str) -> Result<i32, SpiceBackendError> {
    spicekit_bodn2c(name).map_err(SpiceBackendError::NaifId)
}

pub fn builtin_bodc2n(code: i32) -> Result<&'static str, SpiceBackendError> {
    spicekit_bodc2n(code).map_err(SpiceBackendError::NaifId)
}

pub fn parse_text_kernel_bindings<P: AsRef<Path>>(
    path: P,
) -> Result<Vec<BodyBinding>, SpiceBackendError> {
    let path_ref = path.as_ref();
    parse_text_kernel(path_ref)
        .map(|content| content.bindings)
        .map_err(|source| SpiceBackendError::TextKernel {
            path: path_ref.display().to_string(),
            source,
        })
}

pub fn parse_text_kernel_content<P: AsRef<Path>>(
    path: P,
) -> Result<TextKernelContent, SpiceBackendError> {
    let path_ref = path.as_ref();
    parse_text_kernel(path_ref).map_err(|source| SpiceBackendError::TextKernel {
        path: path_ref.display().to_string(),
        source,
    })
}

fn peek_daf_idword(path: &Path) -> Result<Option<[u8; 8]>, SpiceBackendError> {
    let mut file = File::open(path).map_err(|source| SpiceBackendError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let mut idword = [0u8; 8];
    match file.read_exact(&mut idword) {
        Ok(()) => {
            if idword.starts_with(b"DAF/") {
                Ok(Some(idword))
            } else {
                Ok(None)
            }
        }
        Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => Ok(None),
        Err(source) => Err(SpiceBackendError::Io {
            path: path.display().to_string(),
            source,
        }),
    }
}

pub fn pck_sxform_matrix(
    reader: &PckFile,
    frame_from: &str,
    frame_to: &str,
    et: f64,
) -> Result<[[f64; 6]; 6], SpiceBackendError> {
    let (inertial_name, body_name, body_is_to) =
        match (is_inertial(frame_from), is_inertial(frame_to)) {
            (true, false) => (frame_from, frame_to, true),
            (false, true) => (frame_to, frame_from, false),
            (true, true) | (false, false) => {
                return Err(SpiceBackendError::UnsupportedFrame(format!(
                    "{frame_from}->{frame_to}"
                )));
            }
        };

    let body_frame = body_frame_code(body_name)?;
    let (ref_frame, euler) =
        reader
            .euler_state_with_ref(body_frame, et)
            .map_err(|err| match err {
                PckError::NoCoverage { .. } => SpiceBackendError::NotCovered(format!("{err}")),
                other => SpiceBackendError::PckOpen {
                    path: "<loaded PCK>".to_string(),
                    source: other,
                },
            })?;
    let (r, dr) = pck_euler_rotation_and_derivative(
        euler[0], euler[1], euler[2], euler[3], euler[4], euler[5],
    );
    let ref_to_body = sxform_from_rotation(&r, &dr);
    let target_to_ref = static_inter_inertial(inertial_name, ref_frame)?;
    let target_to_ref_6x6 = sxform_from_rotation(&target_to_ref, &[[0.0; 3]; 3]);
    let target_to_body = matmul6(&ref_to_body, &target_to_ref_6x6);

    Ok(if body_is_to {
        target_to_body
    } else {
        invert_sxform(&target_to_body)
    })
}

fn body_frame_code(name: &str) -> Result<i32, SpiceBackendError> {
    match name {
        "ITRF93" => Ok(ITRF93_FRAME_CODE),
        _ => Err(SpiceBackendError::UnsupportedFrame(name.to_string())),
    }
}

fn is_inertial(name: &str) -> bool {
    matches!(name, "J2000" | "ECLIPJ2000")
}

fn static_inter_inertial(
    target_name: &str,
    ref_id: i32,
) -> Result<[[f64; 3]; 3], SpiceBackendError> {
    const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    match (target_name, ref_id) {
        ("J2000", 1) | ("ECLIPJ2000", 17) => Ok(IDENTITY),
        ("J2000", 17) => Ok(j2000_to_eclipj2000()),
        ("ECLIPJ2000", 1) => {
            let s = j2000_to_eclipj2000();
            Ok([
                [s[0][0], s[1][0], s[2][0]],
                [s[0][1], s[1][1], s[2][1]],
                [s[0][2], s[1][2], s[2][2]],
            ])
        }
        _ => Err(SpiceBackendError::UnsupportedFrame(format!(
            "target={target_name}, ref_id={ref_id}"
        ))),
    }
}

fn matmul6(a: &[[f64; 6]; 6], b: &[[f64; 6]; 6]) -> [[f64; 6]; 6] {
    let mut c = [[0.0f64; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            let mut acc = 0.0;
            for (k, b_row) in b.iter().enumerate() {
                acc += a[i][k] * b_row[j];
            }
            c[i][j] = acc;
        }
    }
    c
}

fn slice_to_mat6(values: &[f64]) -> [[f64; 6]; 6] {
    let mut m = [[0.0f64; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            m[i][j] = values[i * 6 + j];
        }
    }
    m
}

fn parse_numeric_observer_id(code: &str) -> Result<Option<i32>, SpiceBackendError> {
    let bytes = code.as_bytes();
    let digits = match bytes {
        [b'+' | b'-', digits @ ..] if !digits.is_empty() => digits,
        digits if !digits.is_empty() => digits,
        _ => return Ok(None),
    };
    if !digits.iter().all(u8::is_ascii_digit) {
        return Ok(None);
    }
    code.parse::<i32>()
        .map(Some)
        .map_err(|_| SpiceBackendError::InvalidObserverSite {
            code: code.to_string(),
            message: "numeric NAIF observer ID must fit in a signed 32-bit integer".to_string(),
        })
}

fn normalize_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut prev_space = true;
    for ch in name.chars() {
        if ch.is_whitespace() || ch == '_' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            for up in ch.to_uppercase() {
                out.push(up);
            }
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

pub fn spice_frame_name(frame: Frame) -> Result<&'static str, SpiceBackendError> {
    match frame {
        Frame::Equatorial => Ok("J2000"),
        Frame::Ecliptic => Ok("ECLIPJ2000"),
        Frame::Itrf93 => Ok("ITRF93"),
        Frame::Unspecified => Err(SpiceBackendError::UnsupportedFrame(
            "unspecified".to_string(),
        )),
    }
}

pub fn et_seconds(times: &TimeArray) -> Result<Vec<f64>, SpiceBackendError> {
    Ok(times.rescale(TimeScale::Tdb)?.tdb_et_seconds()?)
}

fn earth_origin() -> OriginId {
    OriginId::Naif(EARTH_NAIF_ID)
}

/// Deduplicate a time array into its distinct epochs (first-appearance order)
/// plus a per-row inverse index mapping each original row to its slot in the
/// unique set. Lets SPICE-bound per-epoch work (spkez, pxform) run once per
/// distinct epoch and scatter to rows -- the Rust analogue of the legacy
/// `get_mpc_observer_state` `np.unique(..., return_inverse=True)` vectorization.
fn dedup_epochs(times: &TimeArray) -> Result<(TimeArray, Vec<usize>), SpiceBackendError> {
    let epochs = &times.epochs;
    let n = epochs.len();
    let key = |epoch: &Epoch| (epoch.days, epoch.nanos);
    let mut unique: Vec<Epoch> = Vec::new();
    let mut inverse: Vec<usize> = Vec::with_capacity(n);
    // Ephemeris epoch arrays are usually sorted, so a consecutive-run dedup
    // needs no hash map -- and for the common all-distinct case it is a cheap
    // linear pass rather than n hash insertions. Fall back to a hash map only
    // for unsorted input (non-adjacent duplicates).
    if epochs.windows(2).all(|w| key(&w[0]) <= key(&w[1])) {
        for epoch in epochs {
            if unique.last().map(key) != Some(key(epoch)) {
                unique.push(*epoch);
            }
            inverse.push(unique.len() - 1);
        }
    } else {
        let mut slot_by_key: std::collections::HashMap<(i64, i64), usize> =
            std::collections::HashMap::with_capacity(n);
        for epoch in epochs {
            let slot = *slot_by_key.entry(key(epoch)).or_insert_with(|| {
                unique.push(*epoch);
                unique.len() - 1
            });
            inverse.push(slot);
        }
    }
    let unique_times = TimeArray::new(times.scale, unique)?;
    Ok((unique_times, inverse))
}

fn static_frame_rotation(frame_from: Frame, frame_to: Frame) -> Option<[[f64; 3]; 3]> {
    if frame_from == Frame::Unspecified || frame_to == Frame::Unspecified {
        return None;
    }
    if frame_from == frame_to {
        return Some(identity3());
    }
    match (frame_from, frame_to) {
        (Frame::Equatorial, Frame::Ecliptic) => Some(j2000_to_eclipj2000()),
        (Frame::Ecliptic, Frame::Equatorial) => Some(transpose3(&j2000_to_eclipj2000())),
        _ => None,
    }
}

fn unique_origin_indices(origins: &OriginArray) -> Vec<(OriginId, Vec<usize>)> {
    let mut unique: Vec<(OriginId, Vec<usize>)> = Vec::new();
    for (row, origin) in origins.origins.iter().cloned().enumerate() {
        if let Some((_existing, indices)) = unique
            .iter_mut()
            .find(|(existing, _indices)| *existing == origin)
        {
            indices.push(row);
        } else {
            unique.push((origin, vec![row]));
        }
    }
    unique
}

fn km_kms_to_au_day(flat: &[f64]) -> Vec<[f64; 6]> {
    flat.chunks_exact(6)
        .map(|chunk| {
            [
                chunk[0] / KM_PER_AU,
                chunk[1] / KM_PER_AU,
                chunk[2] / KM_PER_AU,
                chunk[3] / KM_PER_AU * SECONDS_PER_DAY,
                chunk[4] / KM_PER_AU * SECONDS_PER_DAY,
                chunk[5] / KM_PER_AU * SECONDS_PER_DAY,
            ]
        })
        .collect()
}

fn unflatten3(flat: &[f64]) -> Vec<[[f64; 3]; 3]> {
    flat.chunks_exact(9)
        .map(|chunk| {
            [
                [chunk[0], chunk[1], chunk[2]],
                [chunk[3], chunk[4], chunk[5]],
                [chunk[6], chunk[7], chunk[8]],
            ]
        })
        .collect()
}

fn unflatten6(flat: &[f64]) -> Vec<[[f64; 6]; 6]> {
    flat.chunks_exact(36)
        .map(|chunk| {
            let mut matrix = [[0.0; 6]; 6];
            for row in 0..6 {
                for col in 0..6 {
                    matrix[row][col] = chunk[row * 6 + col];
                }
            }
            matrix
        })
        .collect()
}

fn identity3() -> [[f64; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

fn transpose3(matrix: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [matrix[0][0], matrix[1][0], matrix[2][0]],
        [matrix[0][1], matrix[1][1], matrix[2][1]],
        [matrix[0][2], matrix[1][2], matrix[2][2]],
    ]
}

fn sxform_from_static_rotation(rotation: [[f64; 3]; 3]) -> [[f64; 6]; 6] {
    let mut matrix = [[0.0; 6]; 6];
    for row in 0..3 {
        for col in 0..3 {
            matrix[row][col] = rotation[row][col];
            matrix[row + 3][col + 3] = rotation[row][col];
        }
    }
    matrix
}

fn rotate3(rotation: &[[f64; 3]; 3], vector: &[f64; 3]) -> [f64; 3] {
    [
        rotation[0][0] * vector[0] + rotation[0][1] * vector[1] + rotation[0][2] * vector[2],
        rotation[1][0] * vector[0] + rotation[1][1] * vector[1] + rotation[1][2] * vector[2],
        rotation[2][0] * vector[0] + rotation[2][1] * vector[1] + rotation[2][2] * vector[2],
    ]
}

fn scale3(vector: &[f64; 3], scale: f64) -> [f64; 3] {
    [vector[0] * scale, vector[1] * scale, vector[2] * scale]
}

fn add_position_velocity(state: &mut [f64; 6], position: &[f64; 3], velocity: &[f64; 3]) {
    state[0] += position[0];
    state[1] += position[1];
    state[2] += position[2];
    state[3] += velocity[0];
    state[4] += velocity[1];
    state[5] += velocity[2];
}

fn add_state(state: &mut [f64; 6], delta: &[f64; 6]) {
    for i in 0..6 {
        state[i] += delta[i];
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Seek, SeekFrom, Write};
    use std::sync::Mutex;

    use adam_core_rs_coords::types::{CoordinateValues, Epoch};
    use tempfile::{tempdir, NamedTempFile};

    use super::*;

    #[test]
    fn numeric_observer_ids_are_strict_and_checked() {
        assert_eq!(parse_numeric_observer_id("-95").unwrap(), Some(-95));
        assert_eq!(parse_numeric_observer_id("+95").unwrap(), Some(95));
        assert_eq!(parse_numeric_observer_id("007").unwrap(), Some(7));
        assert_eq!(parse_numeric_observer_id("TESS").unwrap(), None);
        assert_eq!(parse_numeric_observer_id("- 95").unwrap(), None);
        assert!(matches!(
            parse_numeric_observer_id("2147483648"),
            Err(SpiceBackendError::InvalidObserverSite { .. })
        ));
    }

    #[test]
    fn resolve_chunked_stays_serial_when_nested_and_chunks_top_level_calls() {
        let epochs = (0..RAYON_SERIAL_THRESHOLD_EPOCHS)
            .map(|epoch| epoch as f64)
            .collect::<Vec<_>>();

        let nested_calls = Mutex::new(Vec::new());
        let nested = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("nested test pool")
            .install(|| {
                assert!(rayon::current_thread_index().is_some());
                resolve_chunked(&epochs, |chunk| {
                    nested_calls
                        .lock()
                        .expect("nested call log")
                        .push((rayon::current_thread_index(), chunk.len()));
                    Ok(chunk.to_vec())
                })
            })
            .expect("nested resolution");
        assert_eq!(
            nested
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            epochs
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
        );
        let nested_calls = nested_calls.into_inner().expect("nested call log");
        assert_eq!(nested_calls.len(), 1);
        assert!(nested_calls[0].0.is_some());
        assert_eq!(nested_calls[0].1, RAYON_SERIAL_THRESHOLD_EPOCHS);

        let top_level_epochs = epochs.clone();
        let (top_level, mut chunk_lengths) = std::thread::spawn(move || {
            assert!(rayon::current_thread_index().is_none());
            let calls = Mutex::new(Vec::new());
            let resolved = resolve_chunked(&top_level_epochs, |chunk| {
                calls.lock().expect("top-level call log").push(chunk.len());
                Ok(chunk.to_vec())
            })
            .expect("top-level resolution");
            (resolved, calls.into_inner().expect("top-level call log"))
        })
        .join()
        .expect("top-level caller");
        chunk_lengths.sort_unstable();
        assert_eq!(
            top_level
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            epochs
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
        );
        assert_eq!(
            chunk_lengths,
            vec![RESOLVE_CHUNK_EPOCHS; RAYON_SERIAL_THRESHOLD_EPOCHS / RESOLVE_CHUNK_EPOCHS]
        );
    }

    #[test]
    fn builtin_body_lookup_works() {
        let backend = AdamCoreSpiceBackend::new();
        assert_eq!(backend.bodn2c("EARTH").unwrap(), 399);
        assert_eq!(backend.bodn2c("EARTH_MOON_BARYCENTER").unwrap(), 3);
        assert_eq!(backend.bodc2n(399).unwrap(), "EARTH");
    }

    #[test]
    fn transform_coordinates_no_origin_change_matches_kernels() {
        use adam_core_rs_coords::types::{Frame as SchemaFrame, OriginArray, OriginId, TimeArray};
        use adam_core_rs_coords::{
            transform_values_flat6, transform_with_covariance_flat6, Frame as KernelFrame,
            Representation,
        };

        let backend = AdamCoreSpiceBackend::new();
        let coords = vec![
            1.0, 0.5, -0.3, 0.01, 0.005, -0.003, -2.1, 0.8, 0.02, -0.004, 0.012, 0.0008,
        ];
        let t0 = vec![60000.0, 60000.0];
        let mu = vec![2.95912208284120e-04_f64; 2];
        let times = TimeArray::new(
            TimeScale::Tdb,
            vec![Epoch::new(60000, 0), Epoch::new(60000, 0)],
        )
        .unwrap();
        let origins = OriginArray::repeat(OriginId::from_code("SUN"), 2);

        // No origin change (target None): values match transform_values_flat6.
        let out = backend
            .transform_coordinates(
                &coords,
                None,
                Representation::Cartesian,
                Representation::Spherical,
                SchemaFrame::Ecliptic,
                SchemaFrame::Equatorial,
                &origins,
                None,
                &times,
                &t0,
                &mu,
                0.0,
                0.0,
                100,
                1e-15,
            )
            .unwrap()
            .unwrap();
        let (expected, ncols) = transform_values_flat6(
            &coords,
            Representation::Cartesian,
            Representation::Spherical,
            KernelFrame::Ecliptic,
            KernelFrame::Equatorial,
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
        assert_eq!(out.ncols, ncols);
        assert_eq!(out.values, expected);
        assert!(out.covariance.is_none());

        // With covariance: matches transform_with_covariance_flat6.
        let cov = vec![1e-18_f64; 2 * 36];
        let out_cov = backend
            .transform_coordinates(
                &coords,
                Some(&cov),
                Representation::Cartesian,
                Representation::Cartesian,
                SchemaFrame::Ecliptic,
                SchemaFrame::Equatorial,
                &origins,
                None,
                &times,
                &t0,
                &mu,
                0.0,
                0.0,
                100,
                1e-15,
            )
            .unwrap()
            .unwrap();
        let (exp_vals, exp_cov) = transform_with_covariance_flat6(
            &coords,
            &cov,
            Representation::Cartesian,
            Representation::Cartesian,
            KernelFrame::Ecliptic,
            KernelFrame::Equatorial,
            &t0,
            &mu,
            &mu,
            0.0,
            0.0,
            100,
            1e-15,
            None,
        );
        assert_eq!(out_cov.values, exp_vals);
        assert_eq!(out_cov.covariance.unwrap(), exp_cov);

        // Time-varying ITRF93 is native, but an empty backend has no PCK
        // coverage for the requested sxform and must fail explicitly.
        let itrf_error = backend
            .transform_coordinates(
                &coords,
                None,
                Representation::Cartesian,
                Representation::Cartesian,
                SchemaFrame::Ecliptic,
                SchemaFrame::Itrf93,
                &origins,
                None,
                &times,
                &t0,
                &mu,
                0.0,
                0.0,
                100,
                1e-15,
            )
            .unwrap_err();
        assert!(matches!(itrf_error, SpiceBackendError::NotCovered(_)));
    }

    #[test]
    fn time_varying_rotation_preserves_full_nongrav_covariance_blocks() {
        let backend = AdamCoreSpiceBackend::new();
        let states = vec![1.0, 0.5, -0.3, 0.01, 0.005, -0.003];
        let times = TimeArray::new(TimeScale::Tdb, vec![Epoch::new(60_000, 0)]).unwrap();
        let mut covariance = vec![0.0; 81];
        for index in 0..9 {
            covariance[index * 9 + index] = (index + 1) as f64 * 1.0e-12;
        }
        covariance[7] = 2.5e-13;
        covariance[7 * 9] = 2.5e-13;

        let (values, rotated_covariance) = backend
            .rotate_time_varying(
                &states,
                Some(&covariance),
                Frame::Ecliptic,
                Frame::Equatorial,
                &times,
            )
            .unwrap();
        let (expected_values, expected_covariance) = transform_with_covariance_flat(
            &states,
            &covariance,
            9,
            Representation::Cartesian,
            Representation::Cartesian,
            KernelFrame::Ecliptic,
            KernelFrame::Equatorial,
            &[60_000.0],
            &[1.0],
            &[1.0],
            0.0,
            0.0,
            100,
            1e-15,
            None,
        );
        for (actual, expected) in values.iter().zip(expected_values.iter()) {
            assert!((actual - expected).abs() < 1.0e-15);
        }
        let rotated_covariance = rotated_covariance.unwrap();
        for (actual, expected) in rotated_covariance.iter().zip(expected_covariance.iter()) {
            assert!((actual - expected).abs() < 1.0e-26);
        }
        assert_eq!(
            &rotated_covariance[6 * 9 + 6..6 * 9 + 9],
            &covariance[6 * 9 + 6..6 * 9 + 9]
        );
        assert_eq!(
            &rotated_covariance[7 * 9 + 6..7 * 9 + 9],
            &covariance[7 * 9 + 6..7 * 9 + 9]
        );
        assert_eq!(
            &rotated_covariance[8 * 9 + 6..8 * 9 + 9],
            &covariance[8 * 9 + 6..8 * 9 + 9]
        );
    }

    #[test]
    fn parse_mpc_obscodes_extracts_ground_sites_and_skips_space_based() {
        let json = r#"{
            "500": {"Longitude": 0.0, "cos": 0.0, "sin": 0.0, "Name": "Geocentric"},
            "X05": {"Longitude": 243.14012, "cos": 0.845303, "sin": 0.533213, "Name": "ZTF"},
            "C49": {"Longitude": null, "cos": null, "sin": null, "Name": "Space-based"}
        }"#;
        let sites = parse_mpc_obscodes(json).unwrap();
        assert_eq!(sites.len(), 2);
        assert!(!sites.contains_key("C49"));
        let x05 = sites.get("X05").expect("X05 site");
        assert!((x05.longitude_deg - 243.14012).abs() < 1.0e-9);
        assert!((x05.cos_phi - 0.845303).abs() < 1.0e-9);
        assert!((x05.sin_phi - 0.533213).abs() < 1.0e-9);
    }

    const SAMPLE_LSK: &str = concat!(
        "\\begindata\n",
        "DELTET/DELTA_T_A = 32.184\n",
        "DELTET/K = 1.657D-3\n",
        "DELTET/EB = 1.671D-2\n",
        "DELTET/M = ( 6.239996D0 1.99096871D-7 )\n",
        "DELTET/DELTA_AT = ( 10, @1972-JAN-1, 11, @1972-JUL-1 )\n",
        "\\begintext\n",
    );

    #[test]
    fn furnsh_retains_leapseconds_kernel_content() {
        let mut lsk_file = NamedTempFile::new().unwrap();
        write!(lsk_file, "{SAMPLE_LSK}").unwrap();
        lsk_file.flush().unwrap();

        let mut backend = AdamCoreSpiceBackend::new();
        backend.furnsh(lsk_file.path()).unwrap();

        let lsk = backend
            .leapseconds()
            .expect("LSK content should be retained, not classified as ignored");
        assert!((lsk.delta_t_a - 32.184).abs() < 1e-12);
        assert_eq!(lsk.delta_at.len(), 2);
        assert_eq!(lsk.delta_at[0].leap_seconds, 10);
        assert_eq!(lsk.delta_at[1].leap_seconds, 11);
    }

    #[test]
    fn perturber_moids_require_explicit_kernel_initialization() {
        let backend = AdamCoreSpiceBackend::new();
        let times = TimeArray::new(TimeScale::Tdb, vec![Epoch::new(60_000, 0)]).unwrap();
        let error = backend
            .calculate_perturber_moids(
                &[1.0, 0.0, 0.0, 0.0, 0.017, 0.0],
                &[2.95912208284120e-4],
                &times,
                &[OriginId::from_code("EARTH")],
                Frame::Ecliptic,
                &OriginId::from_code("SUN"),
            )
            .unwrap_err();
        assert!(error
            .to_string()
            .contains("initialize it with explicit kernel paths"));
    }

    #[test]
    fn global_initializer_is_idempotent_while_read_guard_is_held() {
        let mut lsk_file = NamedTempFile::new().unwrap();
        write!(lsk_file, "{SAMPLE_LSK}").unwrap();
        lsk_file.flush().unwrap();
        let path = lsk_file.path().display().to_string();
        let mut missing_lsk = NamedTempFile::new().unwrap();
        write!(missing_lsk, "{SAMPLE_LSK}").unwrap();
        missing_lsk.flush().unwrap();
        let missing_path = missing_lsk.path().display().to_string();

        try_initialize_global_kernels(std::slice::from_ref(&path)).unwrap();

        let read_guard = global_backend().read().expect("canonical read guard");
        try_initialize_global_kernels(std::slice::from_ref(&path))
            .expect("idempotent batch initialization under a reader");
        try_initialize_global_kernels(std::slice::from_ref(&path))
            .expect("idempotent single-path furnishing under a reader");
        assert!(read_guard.is_registered(&path));

        let error = try_initialize_global_kernels(std::slice::from_ref(&missing_path))
            .expect_err("a real mutation must fail fast while the reader is held");
        assert!(matches!(error, GlobalKernelInitializationError::Busy));
        assert!(!read_guard.is_registered(&missing_path));
        drop(read_guard);

        global_backend()
            .write()
            .expect("cleanup write guard")
            .unload(&path);
    }

    #[test]
    fn initialize_kernels_owns_batch_deduplication() {
        let mut lsk_file = NamedTempFile::new().unwrap();
        write!(lsk_file, "{SAMPLE_LSK}").unwrap();
        lsk_file.flush().unwrap();

        let mut backend = AdamCoreSpiceBackend::new();
        backend
            .initialize_kernels(&[lsk_file.path(), lsk_file.path()])
            .unwrap();

        assert_eq!(backend.registered_kernels().len(), 1);
        assert!(backend.leapseconds().is_some());
    }

    #[test]
    fn furnsh_rejects_text_kernel_with_no_supported_content() {
        let mut empty = NamedTempFile::new().unwrap();
        write!(
            empty,
            "\\begintext\nThis text kernel has only commentary.\n\\begindata\n\\begintext\n"
        )
        .unwrap();
        empty.flush().unwrap();

        let mut backend = AdamCoreSpiceBackend::new();
        let err = backend.furnsh(empty.path()).expect_err(
            "empty text kernels must fail loudly so unsupported content cannot be silently dropped",
        );
        assert!(matches!(
            err,
            SpiceBackendError::UnsupportedTextKernel { .. }
        ));
    }

    #[test]
    fn text_kernel_bindings_are_last_loaded_wins() {
        let mut first = NamedTempFile::new().unwrap();
        write!(
            first,
            "\\begindata\nNAIF_BODY_NAME += ( 'OVERRIDE_ME' )\nNAIF_BODY_CODE += ( -1 )\n\\begintext\n"
        )
        .unwrap();
        first.flush().unwrap();

        let mut second = NamedTempFile::new().unwrap();
        write!(
            second,
            "\\begindata\nNAIF_BODY_NAME += ( 'OVERRIDE_ME' )\nNAIF_BODY_CODE += ( -2 )\n\\begintext\n"
        )
        .unwrap();
        second.flush().unwrap();

        let mut backend = AdamCoreSpiceBackend::new();
        backend.furnsh(first.path()).unwrap();
        assert_eq!(backend.bodn2c("OVERRIDE_ME").unwrap(), -1);
        backend.furnsh(second.path()).unwrap();
        assert_eq!(backend.bodn2c("OVERRIDE_ME").unwrap(), -2);
        backend.unload(second.path());
        assert_eq!(backend.bodn2c("OVERRIDE_ME").unwrap(), -1);
    }

    fn tdb_times() -> TimeArray {
        TimeArray::from_parts(
            TimeScale::Tdb,
            vec![51_544, 51_544],
            vec![43_200_000_000_000, 43_300_000_000_000],
        )
        .unwrap()
    }

    fn write_test_spk() -> (tempfile::TempDir, String) {
        let dir = tempdir().unwrap();
        let path = dir.path().join("test.bsp");
        let epochs = et_seconds(&tdb_times()).unwrap();
        let start_et = *epochs.first().unwrap();
        let end_et = *epochs.last().unwrap();
        let mut writer = SpkWriter::new_spk("adam-core-rs-spice-service-test");
        writer
            .add_type9(Type9Segment {
                target: 42,
                center: 0,
                frame_id: 1,
                start_et,
                end_et,
                segment_id: "TEST BODY".to_string(),
                degree: 1,
                states: vec![
                    KM_PER_AU,
                    2.0 * KM_PER_AU,
                    3.0 * KM_PER_AU,
                    KM_PER_AU / SECONDS_PER_DAY,
                    2.0 * KM_PER_AU / SECONDS_PER_DAY,
                    3.0 * KM_PER_AU / SECONDS_PER_DAY,
                    2.0 * KM_PER_AU,
                    4.0 * KM_PER_AU,
                    6.0 * KM_PER_AU,
                    2.0 * KM_PER_AU / SECONDS_PER_DAY,
                    4.0 * KM_PER_AU / SECONDS_PER_DAY,
                    6.0 * KM_PER_AU / SECONDS_PER_DAY,
                ],
                epochs,
            })
            .unwrap();
        writer.write(&path).unwrap();
        (dir, path.display().to_string())
    }

    #[test]
    fn typed_frame_service_handles_static_inertial_rotation() {
        let backend = AdamCoreSpiceBackend::new();
        let times = TimeArray::from_parts(TimeScale::Utc, vec![60_000], vec![0]).unwrap();

        let px = backend
            .frame_pxform_matrices(Frame::Equatorial, Frame::Ecliptic, &times)
            .unwrap();
        assert_eq!(px.len(), 1);
        assert_eq!(px[0], j2000_to_eclipj2000());

        let sx = backend
            .frame_sxform_matrices(Frame::Ecliptic, Frame::Ecliptic, &times)
            .unwrap();
        assert_eq!(sx[0][0][0], 1.0);
        assert_eq!(sx[0][3][3], 1.0);
    }

    #[test]
    fn perturber_cache_releases_mutex_before_parallel_spkez_batch() {
        let (_dir, path) = write_test_spk();
        let mut backend = AdamCoreSpiceBackend::new();
        backend.furnsh(path).unwrap();
        backend.probe_spkez_cache_lock_scope = true;

        // Exactly the top-level parallel threshold, with unique in-coverage
        // epochs, forces the cache-miss path into resolve_chunked's Rayon
        // branch. The non-blocking probe immediately before spkez_batch above
        // fails instead of hanging if the cache mutex is still held.
        assert!(rayon::current_thread_index().is_none());
        let rows = RAYON_SERIAL_THRESHOLD_EPOCHS;
        let days = vec![51_544; rows];
        let nanos = (0..rows)
            .map(|row| 43_200_000_000_000 + row as i64 * 1_000_000)
            .collect::<Vec<_>>();
        let states = backend
            .perturber_states_cached(42, 0, "J2000", &days, &nanos, rows * 2)
            .expect("parallel cache-miss resolution");

        assert_eq!(states.len(), rows * 6);
        assert_eq!(backend.spkez_state_cache_len(), rows * 2);
    }

    #[test]
    fn state_batch_returns_coordinate_batch_in_adam_core_units() {
        let (_dir, path) = write_test_spk();
        let mut backend = AdamCoreSpiceBackend::new();
        backend.furnsh(path).unwrap();
        let times = tdb_times();

        let batch = backend
            .state_batch(
                &OriginId::Naif(42),
                &OriginId::SolarSystemBarycenter,
                Frame::Equatorial,
                &times,
            )
            .unwrap();

        assert_eq!(batch.frame, Frame::Equatorial);
        assert_eq!(
            batch.origins.origins,
            vec![OriginId::SolarSystemBarycenter; 2]
        );
        let values = match batch.values {
            CoordinateValues::Cartesian(values) => values,
            _ => panic!("state_batch must return Cartesian coordinates"),
        };
        assert_eq!(values[0], [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
        assert_eq!(values[1], [2.0, 4.0, 6.0, 2.0, 4.0, 6.0]);
    }

    #[test]
    fn origin_translation_vectors_group_sources_and_preserve_row_order() {
        let (_dir, path) = write_test_spk();
        let mut backend = AdamCoreSpiceBackend::new();
        backend.furnsh(path).unwrap();
        let times = tdb_times();
        let origins = OriginArray::new(vec![OriginId::SolarSystemBarycenter, OriginId::Naif(42)]);

        let vectors = backend
            .origin_translation_vectors(
                &origins,
                &OriginId::SolarSystemBarycenter,
                Frame::Equatorial,
                &times,
            )
            .unwrap();

        assert_eq!(vectors[0], [0.0; 6]);
        assert_eq!(vectors[1], [2.0, 4.0, 6.0, 2.0, 4.0, 6.0]);
    }

    #[test]
    fn ground_observer_itrf93_state_matches_adam_core_formula() {
        let backend = AdamCoreSpiceBackend::new();
        let site = GroundObserverSite::new("TEST", 90.0, 1.0, 0.0).unwrap();
        let times = TimeArray::new(TimeScale::Tdb, vec![Epoch::new(60_000, 0); 2]).unwrap();

        let batch = backend
            .ground_observer_state(&site, &times, Frame::Itrf93, &earth_origin())
            .unwrap();
        let values = match batch.values {
            CoordinateValues::Cartesian(values) => values,
            _ => panic!("observer states must be Cartesian"),
        };

        assert!(values.iter().all(|row| *row == values[0]));
        assert!(values[0][0].abs() < 1.0e-18);
        assert!((values[0][1] - EARTH_EQUATORIAL_RADIUS_AU).abs() < 1.0e-18);
        assert!(
            (values[0][3] + EARTH_ROTATION_RAD_PER_DAY * EARTH_EQUATORIAL_RADIUS_AU).abs()
                < 1.0e-18
        );
        assert!(values[0][4].abs() < 1.0e-18);
    }

    fn write_spk_window(dir: &Path, name: &str, start_et: f64, end_et: f64, x_km: f64) -> String {
        let path = dir.join(name);
        let mut writer = SpkWriter::new_spk("adam-core-rs-spice-coverage-test");
        writer
            .add_type9(Type9Segment {
                target: 42,
                center: 0,
                frame_id: 1,
                start_et,
                end_et,
                segment_id: "TEST BODY".to_string(),
                degree: 1,
                states: vec![x_km, 0.0, 0.0, 0.0, 0.0, 0.0, x_km, 0.0, 0.0, 0.0, 0.0, 0.0],
                epochs: vec![start_et, end_et],
            })
            .unwrap();
        writer.write(&path).unwrap();
        path.display().to_string()
    }

    fn rotate_j2000_to_eclipj2000_independent(state: [f64; 6]) -> [f64; 6] {
        // Independently specified IAU J2000 mean obliquity, rather than the
        // SpiceKit rotation helper under test.
        let epsilon = (84_381.448_f64 / 3_600.0).to_radians();
        let (s, c) = epsilon.sin_cos();
        [
            state[0],
            c * state[1] + s * state[2],
            -s * state[1] + c * state[2],
            state[3],
            c * state[4] + s * state[5],
            -s * state[4] + c * state[5],
        ]
    }

    fn linear_state(base: [f64; 3], velocity: [f64; 3], et: f64) -> [f64; 6] {
        [
            base[0] + velocity[0] * et,
            base[1] + velocity[1] * et,
            base[2] + velocity[2] * et,
            velocity[0],
            velocity[1],
            velocity[2],
        ]
    }

    fn native_state(frame_id: i32, j2000: [f64; 6]) -> [f64; 6] {
        match frame_id {
            1 | 999 => j2000,
            17 => rotate_j2000_to_eclipj2000_independent(j2000),
            _ => panic!("test helper does not know frame {frame_id}"),
        }
    }

    fn patch_summary_i32(path: &Path, index: usize, offset_in_summary: u64, value: i32) {
        const SUMMARY_RECORD_OFFSET: u64 = 1024;
        const SUMMARY_HEADER_BYTES: u64 = 24;
        const SUMMARY_BYTES: u64 = 40;
        let offset = SUMMARY_RECORD_OFFSET
            + SUMMARY_HEADER_BYTES
            + index as u64 * SUMMARY_BYTES
            + offset_in_summary;
        let mut file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
        file.seek(SeekFrom::Start(offset)).unwrap();
        file.write_all(&value.to_le_bytes()).unwrap();
        file.sync_all().unwrap();
    }

    fn write_frame_spk(
        dir: &Path,
        name: &str,
        target: i32,
        center: i32,
        frame_id: i32,
        data_type: i32,
        kinematics_j2000: ([f64; 3], [f64; 3]),
    ) -> String {
        let (base_j2000, velocity_j2000) = kinematics_j2000;
        let path = dir.join(name);
        let epochs = vec![0.0, 100.0];
        let states = epochs
            .iter()
            .flat_map(|&et| native_state(frame_id, linear_state(base_j2000, velocity_j2000, et)))
            .collect();
        let mut writer = SpkWriter::new_spk("adam-core-spicekit-030-frame-test");
        writer
            .add_type9(Type9Segment {
                target,
                center,
                frame_id,
                start_et: epochs[0],
                end_et: epochs[1],
                segment_id: format!("FRAME {target} {center} {frame_id} {data_type}"),
                degree: 1,
                states,
                epochs,
            })
            .unwrap();
        writer.write(&path).unwrap();
        if data_type == 13 {
            // Type 9 and Type 13 discrete-state layouts both contain six-state
            // rows, epochs, and a trailing window-size-minus-one value. The
            // published SpiceKit regression uses the same frozen conversion.
            patch_summary_i32(&path, 0, 28, 13);
        } else {
            assert_eq!(data_type, 9);
        }
        path.display().to_string()
    }

    fn assert_state_close(actual: [f64; 6], expected: [f64; 6]) {
        for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
            let tolerance = 2.0e-11 * expected.abs().max(1.0);
            assert!(
                (actual - expected).abs() <= tolerance,
                "component {index}: actual={actual:.17e}, expected={expected:.17e}, tolerance={tolerance:.3e}"
            );
        }
    }

    #[test]
    fn spicekit_030_type9_and_type13_frames_match_independent_vectors() {
        let dir = tempdir().unwrap();
        let base = [12_345.25, -23_456.5, 34_567.75];
        let velocity = [1.25, -2.5, 3.75];

        for data_type in [9, 13] {
            for frame_id in [1, 17] {
                let path = write_frame_spk(
                    dir.path(),
                    &format!("direct-{data_type}-{frame_id}.bsp"),
                    -95,
                    0,
                    frame_id,
                    data_type,
                    (base, velocity),
                );
                let spk = SpkFile::open(&path).unwrap();
                assert_eq!(spk.segments()[0].data_type, data_type);
                assert_eq!(spk.segments()[0].frame, frame_id);
                assert_eq!(
                    (spk.segments()[0].start_et, spk.segments()[0].end_et),
                    (0.0, 100.0)
                );

                let mut backend = AdamCoreSpiceBackend::new();
                backend.furnsh(&path).unwrap();
                for et in [0.0, 37.5, 100.0] {
                    let expected_j2000 = linear_state(base, velocity, et);
                    let expected_eclip = rotate_j2000_to_eclipj2000_independent(expected_j2000);
                    assert_state_close(backend.spkez(-95, et, "J2000", 0).unwrap(), expected_j2000);
                    assert_state_close(
                        backend.spkez(-95, et, "ECLIPJ2000", 0).unwrap(),
                        expected_eclip,
                    );

                    // The re-exported no-frame reader remains native: J2000 is
                    // bit-preserved and ECLIPJ2000 is not double-rotated.
                    let expected_native = native_state(frame_id, expected_j2000);
                    assert_state_close(spk.state(-95, 0, et).unwrap(), expected_native);
                    if frame_id == 1 {
                        assert_eq!(
                            spk.state(-95, 0, et).unwrap().map(f64::to_bits),
                            expected_j2000.map(f64::to_bits)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn mixed_frame_routes_compose_in_the_requested_frame() {
        let dir = tempdir().unwrap();
        let child_base = [7_000.0, -8_000.0, 9_000.0];
        let child_velocity = [0.75, -1.25, 1.5];
        let parent_base = [101_000.0, 202_000.0, -303_000.0];
        let parent_velocity = [-4.0, 5.0, -6.0];
        let child = write_frame_spk(
            dir.path(),
            "mixed-child-type9-eclip.bsp",
            -95,
            42,
            17,
            9,
            (child_base, child_velocity),
        );
        let parent = write_frame_spk(
            dir.path(),
            "mixed-parent-type13-j2000.bsp",
            42,
            10,
            1,
            13,
            (parent_base, parent_velocity),
        );
        let mut backend = AdamCoreSpiceBackend::new();
        backend.furnsh(&child).unwrap();
        backend.furnsh(&parent).unwrap();

        for et in [0.0, 37.5, 100.0] {
            let child_state = linear_state(child_base, child_velocity, et);
            let parent_state = linear_state(parent_base, parent_velocity, et);
            let expected_j2000 = std::array::from_fn(|i| child_state[i] + parent_state[i]);
            assert_state_close(backend.spkez(-95, et, "J2000", 10).unwrap(), expected_j2000);
            assert_state_close(
                backend.spkez(-95, et, "ECLIPJ2000", 10).unwrap(),
                rotate_j2000_to_eclipj2000_independent(expected_j2000),
            );
        }
    }

    #[test]
    fn registry_path_alias_priority_and_unload_preserve_frame_results() {
        let dir = tempdir().unwrap();
        let lower_base = [10_000.0, 20_000.0, -30_000.0];
        let lower_velocity = [1.0, 2.0, -3.0];
        let higher_base = [40_000.0, -50_000.0, 60_000.0];
        let higher_velocity = [4.0, -5.0, 6.0];
        let lower = write_frame_spk(
            dir.path(),
            "lower-eclip.bsp",
            -95,
            10,
            17,
            9,
            (lower_base, lower_velocity),
        );
        let higher = write_frame_spk(
            dir.path(),
            "higher-j2000.bsp",
            -95,
            10,
            1,
            9,
            (higher_base, higher_velocity),
        );
        let double_slash = format!("{}//higher-j2000.bsp", dir.path().display());
        let dot_alias = format!("{}/./higher-j2000.bsp", dir.path().display());

        let mut backend = AdamCoreSpiceBackend::new();
        backend.furnsh(&lower).unwrap();
        backend.furnsh(&higher).unwrap();
        backend.furnsh(&double_slash).unwrap();
        backend.furnsh(&dot_alias).unwrap();
        assert_eq!(
            backend.registered_kernels(),
            vec![lower.clone(), higher.clone()]
        );
        assert!(backend.is_registered(&double_slash));
        assert!(backend.is_registered(&dot_alias));
        assert_state_close(
            backend.spkez(-95, 50.0, "J2000", 10).unwrap(),
            linear_state(higher_base, higher_velocity, 50.0),
        );

        // Idempotent aliases do not reopen a loaded path. Unload through any
        // equivalent spelling removes the same registry/pool entry and exposes
        // the lower-priority ECLIPJ2000 segment, which is correctly composed.
        std::fs::remove_file(&higher).unwrap();
        backend.furnsh(&double_slash).unwrap();
        backend.unload(&dot_alias);
        assert_eq!(backend.registered_kernels(), vec![lower]);
        assert_state_close(
            backend.spkez(-95, 50.0, "J2000", 10).unwrap(),
            linear_state(lower_base, lower_velocity, 50.0),
        );
    }

    #[test]
    fn failed_spk_registration_is_atomic_without_a_diagnostic_reopen() {
        let dir = tempdir().unwrap();
        let loaded = write_frame_spk(
            dir.path(),
            "loaded-before-failure.bsp",
            -95,
            10,
            17,
            9,
            ([1_000.0, 2_000.0, 3_000.0], [1.0, 2.0, 3.0]),
        );
        let malformed = dir.path().join("malformed.bsp");
        std::fs::write(&malformed, b"DAF/SPK ").unwrap();
        let mut backend = AdamCoreSpiceBackend::new();
        backend.furnsh(&loaded).unwrap();
        let registered_before = backend.registered_kernels();
        let pool_before = backend
            .pool
            .loaded()
            .iter()
            .map(|path| path.to_path_buf())
            .collect::<Vec<_>>();

        let error = backend
            .furnsh(&malformed)
            .expect_err("a malformed SPK must fail before registry insertion");
        assert!(!error.to_string().is_empty());
        assert_eq!(backend.registered_kernels(), registered_before);
        assert_eq!(backend.pool.loaded(), pool_before);
        assert_state_close(
            backend.spkez(-95, 50.0, "J2000", 10).unwrap(),
            linear_state([1_000.0, 2_000.0, 3_000.0], [1.0, 2.0, 3.0], 50.0),
        );
    }

    #[test]
    fn unsupported_selected_frame_fails_but_discarded_suffix_does_not() {
        let dir = tempdir().unwrap();
        let child = write_frame_spk(
            dir.path(),
            "supported-child.bsp",
            -95,
            10,
            17,
            9,
            ([7_000.0, 8_000.0, 9_000.0], [0.7, 0.8, 0.9]),
        );
        let discarded = write_frame_spk(
            dir.path(),
            "discarded-unsupported-suffix.bsp",
            10,
            0,
            999,
            9,
            ([100_000.0, 200_000.0, 300_000.0], [1.0, 2.0, 3.0]),
        );
        let mut backend = AdamCoreSpiceBackend::new();
        backend.furnsh(&child).unwrap();
        backend.furnsh(&discarded).unwrap();
        assert_state_close(
            backend.spkez(-95, 50.0, "J2000", 10).unwrap(),
            linear_state([7_000.0, 8_000.0, 9_000.0], [0.7, 0.8, 0.9], 50.0),
        );

        let selected_child = write_frame_spk(
            dir.path(),
            "selected-child.bsp",
            -96,
            42,
            17,
            9,
            ([1_000.0, 2_000.0, 3_000.0], [0.1, 0.2, 0.3]),
        );
        let selected_parent = write_frame_spk(
            dir.path(),
            "selected-unsupported-parent.bsp",
            42,
            10,
            999,
            13,
            ([4_000.0, 5_000.0, 6_000.0], [0.4, 0.5, 0.6]),
        );
        backend.furnsh(&selected_child).unwrap();
        backend.furnsh(&selected_parent).unwrap();
        let error = backend
            .spkez(-96, 50.0, "J2000", 10)
            .expect_err("a selected unsupported frame must not return plausible output");
        assert!(
            error
                .to_string()
                .contains("unsupported SPK reference frame 999"),
            "{error}"
        );
    }

    #[test]
    fn exact_spicekit_030_registry_resolution_is_frozen() {
        let lock = include_str!("../../../Cargo.lock");
        assert!(lock.contains(
            "name = \"spicekit\"\nversion = \"0.3.0\"\nsource = \"registry+https://github.com/rust-lang/crates.io-index\"\nchecksum = \"b7a56003a056da9100e36fb613a95006ca2fdb52ec150043fcdac632a4800076\""
        ));
    }

    #[test]
    fn exact_et_coverage_edges_round_trip_through_timearray() {
        const TARGET: i32 = 420_042;
        const CENTER: i32 = 0;
        const START_ET: f64 = 757_916_991.754_568_1;
        const END_ET: f64 = 757_976_510.962_767_2;
        const STATE: [f64; 6] = [12_345.0, -23_456.0, 34_567.0, 0.125, -0.25, 0.5];

        let dir = tempdir().unwrap();
        let path = dir.path().join("exact-et-edges.bsp");
        let mut writer = SpkWriter::new_spk("adam-core-exact-et-edge-regression");
        writer
            .add_type9(Type9Segment {
                target: TARGET,
                center: CENTER,
                frame_id: 1,
                start_et: START_ET,
                end_et: END_ET,
                segment_id: "EXACT ET EDGE BODY".to_string(),
                degree: 1,
                states: [STATE, STATE].concat(),
                epochs: vec![START_ET, END_ET],
            })
            .unwrap();
        writer.write(&path).unwrap();

        let mut backend = AdamCoreSpiceBackend::new();
        backend.furnsh(path.to_str().unwrap()).unwrap();

        let width = END_ET - START_ET;
        let caller_grid = vec![
            START_ET,
            START_ET + width * 0.125,
            START_ET + width * 0.25,
            START_ET + width * 0.5,
            START_ET + width * 0.75,
            START_ET + width * 0.875,
            END_ET,
        ];
        let stored = TimeArray::from_et(&caller_grid).unwrap();
        let projected = et_seconds(&stored).unwrap();
        assert_eq!(
            projected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            caller_grid
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );

        let states = backend
            .spkez_batch(TARGET, CENTER, "J2000", &projected)
            .expect("closed SPK bounds and the interior grid must be covered");
        for state in states.chunks_exact(6) {
            for (axis, (component, expected)) in state.iter().zip(STATE).enumerate() {
                let tolerance = if axis < 3 { 1.0e-9 } else { 1.0e-12 };
                assert!((component - expected).abs() < tolerance);
            }
        }

        let outside = [
            f64::from_bits(START_ET.to_bits() - 1),
            f64::from_bits(END_ET.to_bits() + 1),
        ];
        let outside_stored = TimeArray::from_et(&outside).unwrap();
        let outside_projected = et_seconds(&outside_stored).unwrap();
        assert_eq!(
            outside_projected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            outside
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        for et in outside_projected {
            let error = backend.spkez(TARGET, et, "J2000", CENTER).unwrap_err();
            assert!(error.is_not_covered(), "{error}");
        }

        let wrong_target = backend
            .spkez(TARGET + 1, caller_grid[3], "J2000", CENTER)
            .unwrap_err();
        assert!(wrong_target.is_not_covered(), "{wrong_target}");
        let wrong_center = backend
            .spkez(TARGET, caller_grid[3], "J2000", CENTER + 1)
            .unwrap_err();
        assert!(wrong_center.is_not_covered(), "{wrong_center}");
    }

    #[test]
    fn spkez_batch_reads_across_two_spk_files_per_epoch() {
        let dir = tempdir().unwrap();
        let early = write_spk_window(dir.path(), "early.bsp", 0.0, 100.0, 1.0);
        let late = write_spk_window(dir.path(), "late.bsp", 200.0, 300.0, 2.0);
        let mut backend = AdamCoreSpiceBackend::new();
        backend.furnsh(&early).unwrap();
        backend.furnsh(&late).unwrap();

        // Each epoch on its own already worked. The batch is the regression.
        let states = backend
            .spkez_batch(42, 0, "J2000", &[50.0, 250.0, 10.0])
            .expect("the union of the two files covers the batch");
        assert_eq!(states.len(), 18);
        assert!((states[0] - 1.0).abs() < 1.0e-9, "{}", states[0]);
        assert!((states[6] - 2.0).abs() < 1.0e-9, "{}", states[6]);
        assert!((states[12] - 1.0).abs() < 1.0e-9, "{}", states[12]);
    }

    #[test]
    fn spkez_chains_segments_across_furnished_files_and_honors_unload() {
        let dir = tempdir().unwrap();
        let parent = write_spk_window(dir.path(), "parent.bsp", 0.0, 100.0, 1.0);
        let child = dir.path().join("child.bsp");
        let mut writer = SpkWriter::new_spk("adam-core-rs-spice-chain-test");
        writer
            .add_type9(Type9Segment {
                target: 43,
                center: 42,
                frame_id: 1,
                start_et: 0.0,
                end_et: 100.0,
                segment_id: "CHILD BODY".to_string(),
                degree: 1,
                states: vec![2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                epochs: vec![0.0, 100.0],
            })
            .unwrap();
        writer.write(&child).unwrap();

        let mut backend = AdamCoreSpiceBackend::new();
        backend.furnsh(&parent).unwrap();
        backend.furnsh(&child).unwrap();
        // Neither file alone supplies 43 relative to 0. The pool must follow
        // 43 -> 42 in the child file and 42 -> 0 in the parent file.
        assert!((backend.spkez(43, 50.0, "J2000", 0).unwrap()[0] - 3.0).abs() < 1.0e-9);

        let override_parent = write_spk_window(dir.path(), "override.bsp", 0.0, 100.0, 10.0);
        backend.furnsh(&override_parent).unwrap();
        assert!((backend.spkez(43, 50.0, "J2000", 0).unwrap()[0] - 12.0).abs() < 1.0e-9);
        backend.unload(&override_parent);
        assert!((backend.spkez(43, 50.0, "J2000", 0).unwrap()[0] - 3.0).abs() < 1.0e-9);
        backend.clear();
        assert!(backend
            .spkez(43, 50.0, "J2000", 0)
            .unwrap_err()
            .is_not_covered());
    }

    #[test]
    fn spkez_batch_names_the_first_uncovered_epoch() {
        let dir = tempdir().unwrap();
        let early = write_spk_window(dir.path(), "early.bsp", 0.0, 100.0, 1.0);
        let mut backend = AdamCoreSpiceBackend::new();
        backend.furnsh(&early).unwrap();

        let err = backend
            .spkez_batch(42, 0, "J2000", &[50.0, 10_000.0])
            .expect_err("10000 s past J2000 is outside the only loaded file");
        let message = err.to_string();
        assert!(err.is_not_covered(), "{message}");
        assert!(message.contains("MJD 51544.61574"), "{message}");
    }
}
