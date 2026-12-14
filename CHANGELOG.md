# Changelog

This file contains notable changes in adam-core

## [Unreleased]

### Added

- Matching public Python and Rust ``estimate_colors`` APIs for native
  ``SourceCatalog``/``Orbits`` inputs. Public Rust owns the complete workflow
  and returns a typed ``ColorFitBatch``; the private PyO3 function only adapts
  IPC transport. Canonical-filter resolution, optional explicit composition-aware
  projection, HG12*/HG/c1c2 fitting, clipping, identifiability, covariance,
  diagnostics, and per-object failures remain Rust-owned. Python only marshals
  Arrow IPC, validates the exact result schema, and wraps the quivr table.

### Changed

- Rust color-fit rows now expose non-exhaustive typed ``ColorFitStatus`` values
  while preserving the exact Arrow status strings. ``ColorEstimationError`` is
  also non-exhaustive. Call-level time/schema failures retain operation context;
  isolated object errors deliberately use clean Rust-native scientific text
  without Python ``ValueError:``/``RuntimeError:`` prefixes, and invalid MPC
  codes no longer repeat the code in a wrapper prefix.
- One owned ``ColorEstimationResources`` context supplies either explicit
  directory-backed data or five bandpass Parquet tables embedded in the
  compiled ``adam_core_rs_coords`` crate plus the documented
  ``adam_core_rs_kernel_data::Resolver`` chain for observer-geometry kernels
  and MPC obscodes. The geometry dependencies remain DE440, all three EOP
  kernels, and the ITRF93 frame kernel: the same five previously furnished with
  the generic six-kernel default, now without its incidental TLS. Color first
  uses the shared ``TimeArray::rescale(TimeScale::Tdb)`` path, whose established
  policy uses ERFA/erfars for UTC↔TAI and project-local TAI↔TT and
  TT↔TDB conversions. Observer evaluation therefore receives TDB epochs, so
  SPICE does not consume an LSK on this path. Generic SPICE defaults remain
  unchanged. The embedded tables parse once without
  crate-source/runtime files; explicit custom directories remain path-cached.
  SPICE/obscodes setup
  is lazy until an object reaches observer geometry, and identical concurrent
  first initialization waits and succeeds. Kernels still accumulate
  process-wide, the first loaded nonempty obscodes table wins, and the read
  guard is retained through remaining science; callers must initialize before
  concurrent mutation and warm UTC rescaling on one thread until the separately
  tracked ERFA first-use race is fixed.

### Fixed

- Strongly hyperbolic universal-variable propagation uses a finite bracket and
  progress-safeguarded Newton/bisection solve, including arc and light-time
  continuation. It avoids Stumpff overflow, preserves `Dual` derivatives, and
  treats a scaled time target that underflows to zero as the identity. The
  progress trigger uses the residual/target ratio across the full accepted
  warm-hint range, without an unprotected dimensionless-anomaly interval, and
  forces bisection after two exponential-tail Newton steps fail to halve the
  bracket. On this path, diagnostic `iterations` exclude bracketing and
  derivative-polish work;
  `tol` is a relative step bound, and convergence may instead occur at the f64
  formulation-noise floor or representable bracket width. Rare near-rectilinear
  and impact geometries can therefore be formulation-noise-limited even with a
  `Converged` status. Finite bracketing and generic derivative polish add
  measurable work to already healthy strongly hyperbolic rows.
- High-level two-body propagation now fails fast with the typed
  `non_finite_output_state` reason whenever any reconstructed state is
  non-finite, including legacy conics whose solver also reports
  `MaxIterations` or `ZeroDerivative`. Low-level diagnostic APIs continue to
  return their per-row state and status; finite `MaxIterations` policy is
  unchanged.
- Hyperbolic Keplerian and cometary conversions preserve signed mean anomaly,
  preventing pre-perihelion states such as C/2022 E3 from receiving an
  elliptic 2π wrap and converting to implausibly distant Cartesian states.
  For inbound hyperbolic states, public `calc_mean_anomaly` now returns the
  negative, signed value instead of a value wrapped into `[0, 2π)`.
- ADES PSV parsing handles a UTF-8 BOM on the first physical line, recognizes
  keyword-record candidates structurally, preserves warnings for unknown
  columns, and reports missing `obsTime`, non-first identity columns, and
  unsupported `artSat` identities as explicit header errors. Data before any
  keyword record fails explicitly; short or long rows fail at their physical
  boundary with exact line/count context instead of being silently dropped or
  synthesized.
- ADES PSV reading and writing use literal `|` separators with no quoting or
  multiline-record semantics. Quote characters round-trip verbatim; the writer
  rejects fields containing an unrepresentable delimiter or physical newline
  with field/row context, rejects first identity fields whose leading-trimmed
  value starts with reserved context marker `#` or `!`, and rejects physical
  newlines in context values.
- Canonical OD workflows report exact internal CMC2003 fit-covariance refusal
  as ordered, typed ``cmc_covariance_unavailable`` group failures so independent
  siblings continue; backend, protocol, runtime, and other invocation-level
  failures remain fatal and atomic.
- Repeated-state two-body ephemeris calls select the grouped light-time and
  spherical kernel from input data alone, preserving serial-reference bits for
  duplicate epochs across Rayon pool sizes.

## [0.8.0] - 2026-11-10

### Added

- Added per-axis VFC2017 uncertainty floor and replacement, performance-weighted
  covariance scaling, and measured-bias uncertainty flooring as typed optional
  transforms in the ordered observation pipeline.
- Canonical OD batches can execute independent groups concurrently on Rayon's
  shared pool while preserving deterministic product, failure, and fatal-error
  ordering.

### Changed

- Native Python bindings use PyO3/NumPy 0.28 and Arrow/Parquet 58. Standard
  wheels, CI, and release validation now cover CPython 3.11-3.14 on all existing
  manylinux and macOS targets. Optional JAX availability remains outside the
  standard support gate.
- Python ``calculate_perturber_moids`` removes the ignored ``chunk_size`` and
  ``max_processes`` arguments and requires explicit ``setup_SPICE()``
  initialization. ``setup_SPICE`` and ``setup_mpc_obscodes`` remove the
  ineffective ``force`` argument; repeated setup remains idempotent from the
  Rust backend's actual state.
- NumPy, PyO3, Rust, SPICE-backed, and benchmark MOID entry points remove the
  obsolete ``max_iter`` and ``xtol`` controls. MOID iteration and convergence
  policy are owned by the global solver.
- SPICE kernel initialization is one typed Rust-owned operation. The
  process-global backend now uses an ``RwLock``; canonical OD holds a shared
  read guard across each non-empty invocation. Runtime kernel/site mutation,
  including missing-path initialization, fails immediately while scientific
  readers are active, while setup of an already-registered exact path remains
  an idempotent read-side no-op. Rust consumers migrate immutable queries from
  ``.lock()`` to ``.read()`` and perform initialization-only mutation under
  ``.write()`` before concurrent work; runtime mutation uses ``.try_write()``
  and fails instead of waiting behind readers.
- The public Rust OD expert surface is limited to ``prepare_observations``,
  ``solve_prepared_iod``, ``refine_prepared_orbit``, and
  ``PreparedObservations``. The 0.7 to 0.8 migration is:
  - ``run_iod_with_predictor`` is renamed to ``solve_prepared_iod``;
  - ``refine_with_predictor`` is renamed to ``refine_prepared_orbit``;
  - ``run_od_with_predictors`` and ``ConfiguredRunOdOutput`` are removed; use
    canonical ``adam_core::run_od``;
  - ``external_provider_metadata`` is replaced by
    ``ProviderMetadata::from_external_propagator``;
  - ``ErfaTimeProvider`` is replaced by a caller-owned ``TimeScaleProvider``
    implementation, which may delegate to ``TimeArray::rescale``;
  - ``GlobalSpiceTranslation`` is replaced by a
    ``global_backend().read()`` guard passed as the translation provider;
  - ``CanonicalStageSettings`` and ``canonical_stage_settings`` are internal;
    canonical callers pass typed stage configuration; and
  - ``two_body_provider_metadata`` is internal; canonical callers read actual
    identities from ``OdBatchResult::providers()``.
- The exhaustive public ``ObservationTransform`` enum adds
  ``Vfc2017AstrometricUncertaintyFloor``,
  ``Vfc2017AstrometricUncertaintyReplace``,
  ``PerformanceWeightedCovarianceScaling``, and
  ``MeasuredBiasAstrometricUncertaintyFloor``.
- Removed the redundant private legacy differential-correction and full-OD
  implementations and their parity-oracle tests. Canonical workflow numerical
  behavior and provider/request contracts are unchanged.

### Fixed

- MOID calculations use the pure-Rust global Baluev-Mikryukov/DISTLINK
  critical-point solver through scalar, batch, and SPICE-backed paths, with
  deterministic witnesses and row-specific typed failures instead of the old
  NaN compatibility result.

### Compatibility

- **Python:** ``adam-core==0.8.0`` supports CPython 3.11-3.14. Callers must
  remove the retired MOID/setup arguments and initialize SPICE explicitly before
  perturber-MOID calls.
- **Rust:** all six public crates advance together to 0.8.0 with exact internal
  requirements and Rust 1.87 as the MSRV. The Arrow 54 to Arrow 58 transition,
  OD migration map, exhaustive-enum additions, and backend synchronization
  change are source-breaking for direct Rust consumers.

## [0.7.0] - 2026-11-06

### Added

- A Rust-authoritative, complete OD configuration boundary: ``OdConfig``,
  stage-specific ``IodRunConfig``, ``RefinementRunConfig``, and
  ``EvaluationConfig``, ordered ``ObservationPipeline`` declarations, strict
  semantic resource bindings, immutable path-free profiles, and canonical
  configuration fingerprints/provenance.
- Closed native observation transforms for filling missing astrometric
  uncertainty, EFCC18 catalog-bias correction, station/band residual covariance
  adjustment, and nightly batch deweighting. Resource content identity, size,
  schema, and structure are validated before a bound pipeline can execute.
- Predictor-level Rust composition under ``adam_core_rs_coords::od::algorithms``:
  ``prepare_observations``, ``run_iod_with_predictor``,
  ``refine_with_predictor``, and ``run_od_with_predictors``. The configured
  composition prepares one coordinate batch and gives that same batch to IOD
  and refinement.
- Rust-owned bounded deterministic IOD/search/correction/ranging, whitened and
  robust differential correction, covariance validation, worst-residual and
  CMC2003 rejection, and propagation-only native provider ABI v2.
- Original/used astrometry with exact diagonal variances, complete per-member
  source/observer and membership fingerprints, exact orbit-state fingerprints,
  and an unkeyed validated consistency digest over route, complete configuration,
  input identity, and propagated IOD metadata, plus physical parameters and
  non-gravitational parameters in fitted-result schemas where applicable.
  Older serialized tables upgrade with nullable fields but canonical
  refinement/evaluation fail closed until complete identity is present.
- Canonical batch ``run_iod``, ``run_od``, ``refine``, and
  ``evaluate_orbits`` workflows with Rust-owned deterministic grouping,
  complete preflight, typed per-group failures, explicit memberships, and
  canonical path-free runtime provenance. Rust decides output disposition,
  success/status, solution/outlier flags, state retention, and typed failure
  classification. Failure rows distinguish emitted ``orbit_id`` from
  ``input_orbit_id``; Python only assembles the returned typed columns. Every
  workflow returns exactly
  ``FittedOrbits``, ``FittedOrbitMembers``, and
  ``OrbitDeterminationFailures``.

### Changed

- Python OD code is a typed declaration, resource-binding, Arrow-marshalling,
  and result-assembly boundary. Numerical expert functions live under
  ``adam_core.orbit_determination.algorithms``; propagators contribute only
  their negotiated native propagation capsule and do not own fitting,
  rejection, covariance, transforms, grouping, or OD policy.
- ``CORE_OD_V1`` and ``ASTEROID_INSTITUTE_OD_V1`` expand in Rust and require
  explicit local paths for their semantic resource slots. Profile execution
  performs no runtime acquisition or fallback. Python depends exactly on
  ``jpl-debias-2018==2023.3.1.1`` and the public helper resolves only its
  exported ``bias_dat`` path; Rust still validates the exact file identity and
  structure. Standalone Rust remains explicit-path-only.
- The ``ASTEROID_INSTITUTE_OD_V1`` definition pins the current
  space-observatory-inclusive station tables (1,126 residual-covariance rows
  and 2,480 uncertainty-fill rows). ``CORE_OD_V1`` is unchanged. Deployment
  and distribution details for separately supplied licensed resources remain
  outside adam-core.
- ``orbit_to_oem(version="2.0")`` writes validated OEM 2.0 with ICRF, 16
  significant digits, millisecond epochs, comments, and covariance blocks in
  RSW/RTN/TNW. ``version=None`` retains legacy output; SANA orbit-relative
  frames such as VNC_ROTATING remain an OEM 3.0 provision.
- The accepted d21 numerical policy is represented explicitly, including
  light-time tolerance ``1e-12``, ephemeris maximum iterations ``1000``, and
  light-time maximum iterations ``10``. Fit evaluation and solver budgets are
  independent, IOD traversal is bounded, and provider/protocol/global failures
  remain fail-closed.
- Historical IOD-policy evidence used ASSIST propagation with MPC observations
  on 2026-10-14: the selected policy seeded 116 of 122 first solutions across
  126 walk-forward objects, versus 16 for the legacy combinations/prefit gate
  and 114 for the comparison ladder. The backend name records study context;
  the policy and public workflows remain provider-generic.
- Native provider ABI v2 uses an append-only negotiated layout, explicit
  identity and capability metadata, stable per-row failure codes, optional
  dynamics-consistent STMs, and complete physical/non-gravitational parameter
  transport. The provisional v1 layout is rejected.
- **Breaking Rust API:** ``PropagationError`` adds ``RowFailure`` and
  ``CmcCovarianceUnavailable``. Exhaustive downstream matches must handle
  candidate-local numerical failures and fail-closed CMC covariance refusal.
  Fatal provider and ABI/protocol failures remain separate variants.

### Fixed

- Canonical OD configuration JSON now preserves every finite ``f64`` bit
  across Python construction, Rust parsing, persisted provenance, and later
  validation. Configuration identity is validated before observation-pipeline
  or provider work, and composed results validate the complete seed
  configuration/profile and every propagated IOD metadata field through an
  unkeyed consistency digest. Validated seed configuration JSON is re-emitted
  canonically before composed provenance, so equivalent whitespace and finite
  float spellings are representation-only.
- SPICE state lookup now resolves each epoch across all furnished kernels
  through spicekit's ``KernelPool`` rather than requiring one file to cover a
  complete batch.
- Weak-direction covariance validation now uses a second 0.1-sigma probe after
  a failed 1-sigma probe. Approximately quadratic scaling identifies curvature;
  a step-independent response is reported as evaluation noise with a provider
  integration-tolerance hint. Backend prediction errors still propagate, and
  the diagnostic tests fit-surface consistency rather than uncertainty realism.
- A sliced Quivr table (for example ``orbits[i:i+1]`` with a nonzero Arrow
  offset) handed to a typed Rust record-batch crossing could be read from the
  parent table's first rows. The Python bridge now materializes offset arrays
  with ``adam_core._rust.arrow.contiguous_record_batch`` before propagation,
  ephemeris, trajectory, and porkchop crossings. ``take``, ``apply_mask``, and
  IPC inputs were already correct; sliced-table regressions live in
  ``dynamics/tests/test_dynamics_table_slices.py``.

### Removed

- The executable Python observation-model hierarchy, composite model callbacks,
  Python fitter/plugin hierarchy, model-attestation machinery, implicit
  ``models=`` selection, observatory-bias keyword routing, and public one-group
  configured workflow aliases. There are no compatibility aliases for these
  APIs.
- Python prediction callbacks and provider-owned OD work units. Unsupported
  Python-only propagators now fail with migration guidance instead of being
  invoked per prediction.

### Migration from pre-0.7 OD APIs

- Replace ``initial_orbit_determination`` / ``iod`` with ``run_iod``;
  ``od`` with ``run_od``; and ``differential_correction`` with ``refine``.
  Replace direct residual evaluation with ``evaluate_orbits``. Python calls are
  association/member-backed batch functions returning exactly
  ``(FittedOrbits, FittedOrbitMembers, OrbitDeterminationFailures)``. Standalone
  Rust calls the same orchestration through ``adam_core::{run_iod, run_od,
  refine, evaluate_orbits}`` (or ``adam_core::od``), receives ``OdBatchResult``,
  and borrows its three immutable slices or consumes ``into_products()``.
- Split declaration from execution scope: ``IodStageConfig`` contains only the
  complete IOD/search/correction/ranging declaration; bound ``IodRunConfig``
  additionally owns the ordered pipeline, verified resources, and optional
  profile identity. ``EvaluationConfig`` is independent and self-contained;
  passing a full ``OdConfig`` to IOD or evaluation is no longer accepted.
- Select every pipeline, semantic resource, stage config, and propagation-only
  provider explicitly. Python ``None`` explicitly selects Core's built-in
  two-body provider; Rust uses ``OdPropagator::two_body()``. Python callbacks,
  provider-owned OD, profile-selected propagators, and resource fallback are
  removed.
- Replace ``NativeOrbitFitter``, ``OrbitFitter``, ``LeastSquares``, executable
  observation models, ``CompositeModel``, ``models=``, and
  ``observatory_bias_model=`` with a bound ``OdConfig`` or one of its stage
  projections. Removed APIs have no compatibility aliases.
- Construct raw IOD/OD input as ``SourceCatalog`` plus explicit
  ``Associations``. Supply ``FittedOrbitMembers`` explicitly to refinement and
  evaluation. One object uses the same batch route; linkage sorting and
  alternate one-group orchestration are not public 0.7 APIs.
- Bind every semantic resource slot explicitly. Use
  ``core_od_v1_resource_bindings()`` for the public profile's installed EFCC18
  path, or pass explicit ``ResourceBindings``. Standalone Rust always receives
  paths directly. There is no runtime acquisition or resource/profile fallback.
- Use ``ObservationPipeline.as_supplied()`` only for deliberate external
  preprocessing; predefined profiles are ineligible for that provenance.
  Transform declaration order and repetition are significant.
- Legacy fitted-member artifacts without complete original/used astrometry,
  memberships, source fingerprints, configuration, and orbit-state identity
  cannot be refined or evaluated canonically. Rerun IOD/OD to create the 0.7
  handoff rather than translating incomplete provenance.
- ``orbit_id`` is mutable relational data. Relabel by directly editing the
  orbit row and all matching member foreign keys together. Rename helpers are
  removed; scientific/member fingerprints do not depend on that label.
- Remove uses of model/callback/plugin APIs, public preparation helpers,
  ``OdPropagatorSource``, raw group handles, rename APIs, and OD build-identity
  fields/checks. Core build identity remains artifact diagnostics only and is
  not a scientific provenance or compatibility dimension.
- The public Rust crates compile and link without Python or PyO3. Canonical
  standalone Rust OD workflows do not import Python, use PyO3/IPC, or discover
  OD semantic-resource packages; callers pass explicit ``ResourceBindings``.
  This OD rule does not change the separate optional Python-package probe in
  ``adam_core::kernel_data`` for installed NAIF kernel-data distributions.
- Tests should compare NaN-bearing results by canonical IPC bytes/bit patterns,
  assert typed failure columns and original group IDs, and verify exact
  ``run_od == run_iod + refine`` composition instead of Python callback order.

### Compatibility

- Core 0.7's canonical OD workflows require explicit configuration. The
  built-in two-body route needs no capsule; an external provider must supply
  the complete propagation-only ABI-v2 identity and provenance fingerprints.
  Invalid input/configuration/resource/provider contracts fail atomically;
  safely isolated scientific failures continue as typed group failures.
- These changes are source-breaking for the removed Python and Rust OD
  surfaces and define the adam-core 0.7.0 boundary.

## [0.6.1] - 2026-10-16

### Fixed

- Restored fresh Cargo resolution for Rust 1.87 consumers after all `zip`
  releases compatible with that MSRV were yanked. Kernel-data wheel extraction
  now uses `rawzip` with the existing pure-Rust `flate2` backend while
  retaining Stored and Deflate support, Zip64 parsing, CRC/size verification,
  and atomic cache publication.

### Compatibility

- No numerical algorithm, scientific model, covariance behavior, `SourceCatalog`
  schema, OEM behavior, or public Python/Rust API changed. The Python package
  and all six public Rust crates advance together to `0.6.1` so exact internal
  crate requirements remain coherent.

## [0.6.0] - 2026-10-15

### Added

- `orbit_to_oem` writes OEM 3.0 (`version="3.0"`) with labels, comments and local orbital frame covariance blocks (`covariance_frame`), and writes the state block of 9x9 covariances.
- `LocalFrameCovariances` and `local_frame_jacobians` rotate covariances into RSW, TNW and VNC frames; `orbit_from_oem` reads ICRF, J2000 and GCRF.
- Nullable `astcat` and `photcat` provenance columns on the Python
  `SourceCatalog` schema and Rust `SourceCatalogBatch`, preserving exact source
  strings and nulls through Arrow/Parquet and observation IPC.

### Changed

- OEM 2.0 output remains the default and byte-compatible for existing 6x6
  covariance inputs; when a 9x9 covariance is supplied, its Cartesian 6x6
  state block is emitted.
- OEM readers accept the equivalent `ICRF`, `J2000`, and `GCRF` frame labels.

### Compatibility

- The Python and Rust provenance fields are additive and row-nullable. Current
  Python `SourceCatalog.from_pyarrow`/`from_parquet` readers and the current Rust
  observation IPC dispatcher upgrade legacy 25-column
  `SourceCatalog` artifacts that lack `astcat` and `photcat` by adding typed
  null `LargeString` fields. The Python shim also accepts a legacy Arrow table
  missing only one of the two fields. It does not customize generic Quivr
  dataframe readers or relax unrelated schema/type validation.
- No compatibility claim is made for older adam-core readers consuming the new
  27-column schema. Adding fields to the public, exhaustively constructible Rust
  `SourceCatalogBatch` is semver-breaking for Rust consumers.
- The Rust OEM surface is intentionally source-breaking: the old
  `oem_write_kvn` export is removed; `oem_to_kvn` accepts comments and decimal
  precision; and `oem_render_orbits_kvn` / `oem_write_orbits_kvn` accept
  `OemWriteOptions` while reporting the number of rounded OEM epochs.
- The private CPython native symbol `_rust_native.oem_write_kvn` is removed;
  supported Python callers continue through `orbit_to_oem` and `orbit_from_oem`.
- These Rust API changes require the Python package and all six public Rust
  crates to advance together to `0.6.0`. Package publication remains a separate
  release decision.

## [0.5.8] - 2026-10-05

### Added

- Standards-complete MPC minor-planet, comet, and satellite designation codecs,
  plus strict classification into ADES `permID`, `provID`, and `trkSub` fields.
- ATLAS Teide (`R17`) station and observatory-band mappings.

### Changed

- ADES `rmsRA` and `rmsDec` accept the representable positive range from
  `0.00001` through values below `99999.5`, reducing fixed-point precision only
  as needed to satisfy the seven-character PSV field width.

### Compatibility

- MPC designation codecs now require canonical, standards-defined spellings,
  use the MPC A-prefix form for pre-1925 minor-planet provisionals, and raise
  `ValueError` for malformed or ambiguous forms that legacy helpers accepted.
- The minimum representable ADES `rmsRA` and `rmsDec` value is now `0.00001`;
  smaller positive values cannot be represented in PosDecimalTypeW7.

## [0.5.7] - 2026-08-31

### Added

- Native CPython 3.11-3.13 wheels for manylinux 2.17 x86-64/AArch64 and
  macOS Apple silicon/Intel, with clean-room artifact acceptance and build-once
  trusted-publishing automation. Windows is deferred while upstream ASSIST
  requires POSIX memory mapping.
- Rust-native rotation-period estimation, grouped detection workflows, and
  best-apparition selection, including Rust-owned timing samples.
- Automatic kernel-data resolution for pure-Rust consumers: explicit override,
  installed Python package, cache, then checksummed wheel download.
- Upstream `main` at `9b756803` is integrated: MPC Obs80 parsing, strict Scout
  `file=mpc` snapshots and lifecycle errors, and validity-bounded Trajectory
  methods are Rust-owned behind compatible Python schemas.

### Changed

- The compiled Rust extension is now required. Public Python functions remain
  compatibility veneers while numerical, table, product, query, and
  orchestration work executes in Rust.
- Astropy, Astroquery, Healpy, and plotting stacks are explicit optional extras;
  ordinary time conversion, SBDB access, HEALPix operations, and geographic
  timezone lookup no longer import them in the default runtime.
- ASSIST orchestration belongs to `adam-assist`, which consumes
  `libassist-sys` and `librebound-sys` directly. No `assist-rs` v2 facade is
  published.
- `coordinates.residuals.calculate_chi2` now documents and enforces the
  covariance contract required by valid covariance matrices: inputs must be
  symmetric positive definite. Singular or indefinite matrices raise
  `ValueError`; NaN diagonal entries still raise, and NaN off-diagonal entries
  are treated as zero with a warning for legacy compatibility.
- `gaussIOD(mu=...)` now uses the supplied central-body gravitational parameter
  consistently for candidate geometry and velocity. The legacy implementation
  incorrectly reverted to the solar constant inside its velocity helpers.

### Compatibility

- Python 3.10 and older are no longer supported; the native release supports
  Python 3.11 through 3.13.
- Private JAX Jacobian and light-time helpers are removed. Public compatibility
  entrypoints use Rust kernels, and JAX is not a default runtime dependency.
- Ray-backed orchestration symbols are removed; historical scheduling keyword
  arguments remain accepted where needed for call compatibility.
- Optional Astropy/UT1, Astroquery monkeypatch, Healpy, plotting, external
  propagator, and provider integrations remain explicit boundaries.

### Known limitations

- Near-parabolic and hyperbolic cometary conversion retains the inherited
  legacy defect tracked by issue #210; its post-stable correction is not part
  of this migration release.

## [0.2.4] - 2024-09-20

### Added

- `Observers.from_codes()` method allows creation of observers from equal length arrays of codes and times, to be treated as pairs.
- `SourceCatalog` class has been added to better represent data coming directly from source catalogs.
