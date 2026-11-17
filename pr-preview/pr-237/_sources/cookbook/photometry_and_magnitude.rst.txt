Photometry, Phase Angle, and Light Curves
=========================================

This guide covers the full ``adam_core`` photometry stack:

1. geometric phase-angle and V-band magnitude primitives
2. bandpass-aware magnitude prediction and conversion
3. generic multi-filter color and phase-law estimation
4. inverse fitting of ``H_v`` from detections
5. light-curve construction from nominal and variant ephemerides

Photometry Model and Data Requirements
--------------------------------------

Key assumptions used by ``adam_core.photometry``:

* H-G model for apparent magnitude.
* ``H_v`` and ``G`` are read from orbit physical parameters for ephemeris-level prediction.
* Direct geometry helpers expect object and observer states in a shared heliocentric frame.
* Bandpass-aware APIs require canonical filter IDs (map from reported bands first).

Atomic Geometry Functions
-------------------------

Use these when you already have row-aligned object and observer states.

.. code-block:: python

   from adam_core.photometry import (
       calculate_apparent_magnitude_v,
       calculate_apparent_magnitude_v_and_phase_angle,
       calculate_phase_angle,
   )

   # object_coords and observers should be aligned row-wise (same length),
   # in a shared heliocentric frame and origin.
   alpha_deg = calculate_phase_angle(object_coords, observers)
   mag_v = calculate_apparent_magnitude_v(
       H_v=20.1,
       object_coords=object_coords,
       observer=observers,
       G=0.15,
   )

   # Faster when you need both outputs.
   mag_v2, alpha_deg2 = calculate_apparent_magnitude_v_and_phase_angle(
       H_v=20.1,
       object_coords=object_coords,
       observer=observers,
       G=0.15,
   )

Ephemeris-Level Photometry and Phase Angle
------------------------------------------

For operational pipelines, usually compute these through ephemeris generation.
The example assumes ``propagator`` is a configured implementation supplied by
the application.

.. code-block:: python

   import numpy as np
   from adam_core.observers import Observers
   from adam_core.orbits.query import query_sbdb
   from adam_core.time import Timestamp

   orbits = query_sbdb(["Apophis"])
   times = Timestamp.from_mjd(
       np.arange(60200.0, 60230.0, 1.0),
       scale="utc",
   )
   observers = Observers.from_code("I41", times)

   ephemeris = propagator.generate_ephemeris(
       orbits,
       observers,
       predict_magnitudes=True,
       predict_phase_angle=True,
       max_processes=4,
   )

   # Ephemeris columns now include:
   # - ephemeris.predicted_magnitude_v
   # - ephemeris.alpha

Light-Curve Construction
------------------------

``adam_core`` does not require a dedicated light-curve class. Build light-curve
products directly from ephemeris tables.

.. code-block:: python

   import matplotlib.pyplot as plt
   import pyarrow.compute as pc

   df = ephemeris.to_dataframe()
   df = df.sort_values("coordinates.time.days")

   # Filter to rows with valid predicted magnitude.
   valid = ~df["predicted_magnitude_v"].isna()
   lc = df.loc[valid, ["coordinates.time.days", "predicted_magnitude_v", "alpha"]]

   fig, ax = plt.subplots(figsize=(8, 4))
   ax.plot(lc["coordinates.time.days"], lc["predicted_magnitude_v"], marker=".")
   ax.invert_yaxis()  # brighter objects are lower magnitudes
   ax.set_xlabel("MJD (UTC)")
   ax.set_ylabel("Predicted magnitude (V)")
   ax.set_title("Predicted V-band light curve")

Bandpass-Aware Prediction
-------------------------

For survey-specific filters, map reported bands to canonical filter IDs and then
predict magnitudes per exposure.

.. code-block:: python

   import numpy as np
   import pyarrow as pa
   from adam_core.photometry import predict_magnitudes
   from adam_core.photometry.bandpasses import map_to_canonical_filter_bands

   # exposures has observatory_code and reported filter strings.
   canonical = map_to_canonical_filter_bands(
       exposures.observatory_code,
       exposures.filter,
       allow_fallback_filters=True,
   )
   exposures_canon = exposures.set_column(
       "filter",
       pa.array(canonical, type=pa.large_string()),
   )

   mags = predict_magnitudes(
       H=20.1,
       object_coords=object_coords,
       exposures=exposures_canon,
       G=0.15,
       reference_filter="V",
       composition="NEO",
   )

Supported Canonical Filters
---------------------------

``convert_magnitude`` accepts the following canonical filter IDs as either the
source or target. These filters have vendored throughput curves from the SVO
Filter Profile Service. ``V`` is the canonical Bessell V filter retained for
backwards compatibility.

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - System or instrument
     - Canonical filter IDs
   * - Bessell
     - ``V``, ``Bessell_U``, ``Bessell_B``, ``Bessell_R``, ``Bessell_I``
   * - Rubin/LSST
     - ``LSST_u``, ``LSST_g``, ``LSST_r``, ``LSST_i``, ``LSST_z``, ``LSST_y``
   * - SDSS
     - ``SDSS_u``, ``SDSS_g``, ``SDSS_r``, ``SDSS_i``, ``SDSS_z``
   * - Pan-STARRS1
     - ``PS1_g``, ``PS1_r``, ``PS1_i``, ``PS1_z``, ``PS1_y``, ``PS1_w``
   * - ZTF
     - ``ZTF_g``, ``ZTF_r``, ``ZTF_i``
   * - DECam
     - ``DECam_u``, ``DECam_g``, ``DECam_r``, ``DECam_i``, ``DECam_z``,
       ``DECam_Y``, ``DECam_VR``
   * - Mosaic3
     - ``Mosaic3_z``
   * - BASS/Bok 90Prime
     - ``BASS_g``, ``BASS_r``
   * - SkyMapper
     - ``SkyMapper_u``, ``SkyMapper_v``, ``SkyMapper_g``, ``SkyMapper_r``,
       ``SkyMapper_i``, ``SkyMapper_z``
   * - ATLAS
     - ``ATLAS_c``, ``ATLAS_o``

Reported-Band Resolution
------------------------

``map_to_canonical_filter_bands`` first passes through an already-canonical
filter ID. Otherwise it uses the MPC observatory code and reported band to apply
the following explicit mappings. The observatory code is needed only to resolve
a reported band; once both source and target are canonical,
``convert_magnitude`` does not use observatory metadata.

.. list-table:: Explicit observatory mappings
   :header-rows: 1
   :widths: 18 62 20

   * - MPC observatory code
     - Reported band → canonical filter
     - Instrument
   * - ``W84``
     - ``u`` → ``DECam_u``; ``g`` → ``DECam_g``; ``r`` → ``DECam_r``;
       ``i`` → ``DECam_i``; ``z`` → ``DECam_z``; ``Y`` → ``DECam_Y``;
       ``y`` → ``DECam_Y``; ``VR`` → ``DECam_VR``; ``vr`` → ``DECam_VR``
     - DECam
   * - ``695``
     - ``z`` → ``Mosaic3_z``
     - Mosaic3/MzLS
   * - ``I41``
     - ``g`` → ``ZTF_g``; ``r`` → ``ZTF_r``; ``i`` → ``ZTF_i``
     - ZTF
   * - ``Q55``
     - ``u`` → ``SkyMapper_u``; ``v`` → ``SkyMapper_v``;
       ``g`` → ``SkyMapper_g``; ``r`` → ``SkyMapper_r``;
       ``i`` → ``SkyMapper_i``; ``z`` → ``SkyMapper_z``
     - SkyMapper
   * - ``X05``
     - ``u`` → ``LSST_u``; ``g`` → ``LSST_g``; ``r`` → ``LSST_r``;
       ``i`` → ``LSST_i``; ``z`` → ``LSST_z``; ``y`` → ``LSST_y``;
       ``Y`` → ``LSST_y``
     - Rubin/LSST
   * - ``T05``, ``T08``, ``M22``, ``W68``
     - ``c`` → ``ATLAS_c``; ``Ac`` → ``ATLAS_c``; ``o`` → ``ATLAS_o``;
       ``Ao`` → ``ATLAS_o``
     - ATLAS
   * - ``R17``
     - ``w`` → ``V``
     - ATLAS-TDO (Teide); no measured w curve is published, Bessell V
       stands in per Tonry et al. 2025
   * - ``V00``
     - ``g`` → ``BASS_g``; ``r`` → ``BASS_r``
     - BASS/Bok 90Prime
   * - ``F51``, ``F52``
     - ``w`` → ``PS1_w``; ``Pw`` → ``PS1_w``
     - Pan-STARRS1

For ``X05``, MPC/ADES forms ``Lu``, ``Lg``, ``Lr``, ``Li``, ``Lz``, ``Ly``
(and their uppercase variants), ``LSST_<band>``, and ``Y`` are also normalized
to the corresponding LSST filter.

If no explicit observatory mapping exists and ``allow_fallback_filters=True``,
the following conservative generic fallbacks are available:

.. list-table:: Generic reported-band fallbacks
   :header-rows: 1
   :widths: 40 60

   * - Generic reported band
     - Canonical filter ID
   * - ``u``
     - ``SDSS_u``
   * - ``g``
     - ``SDSS_g``
   * - ``r``
     - ``SDSS_r``
   * - ``i``
     - ``SDSS_i``
   * - ``z``
     - ``SDSS_z``
   * - ``y``
     - ``PS1_y``

Generic fallback matching is currently case-insensitive, so an unresolved
uppercase label such as ``U``, ``R``, ``I``, or ``Y`` would also select the
corresponding lowercase fallback above. Because uppercase labels can represent
different photometric systems, use a canonical ID such as ``Bessell_U``,
``Bessell_R``, or ``Bessell_I`` directly when that is the intended filter. Set
``allow_fallback_filters=False`` whenever an exact instrument mapping is
required. Canonical IDs and explicit observatory mappings still resolve in this
strict mode, while rows that would need a generic fallback raise. Combine strict
mode with ``on_unknown="skip"`` to retain those rows as ``None`` instead.

Generic ``c``, ``o``, and ``w`` labels, clear/unfiltered or blank labels, and
other unknown bands are intentionally not assigned a canonical response. The
explicit ATLAS and Pan-STARRS1 mappings above remain supported because their
observatory codes disambiguate those bands. Unknowns raise by default or can be
retained as ``None`` with ``on_unknown="skip"``.

Bandpass Conversion and Color Terms
-----------------------------------

Use these when you already have magnitudes in one canonical filter and need
another. The conversion is a composition-dependent synthetic color term, not an
empirical observatory or catalog debiasing correction.

.. code-block:: python

   import numpy as np
   from adam_core.photometry import convert_magnitude
   from adam_core.photometry.bandpasses import (
       bandpass_color_terms,
       bandpass_delta_mag,
       map_to_canonical_filter_bands,
       register_custom_template,
   )

   m_ztf_r = np.array([20.1, 20.4], dtype=float)

   # Resolve I41/r to the canonical ZTF_r filter, then convert to Bessell V.
   ztf_r = map_to_canonical_filter_bands(
       ["I41", "I41"],
       ["r", "r"],
       allow_fallback_filters=False,
   )
   m_v = convert_magnitude(
       magnitude=m_ztf_r,
       source_filter_id=ztf_r,
       target_filter_id=np.array(["V", "V"], dtype=object),
       composition="NEO",
   )

   # Resolve X05/i to LSST_i and convert the same ZTF measurements directly.
   lsst_i = map_to_canonical_filter_bands(
       ["X05", "X05"],
       ["i", "i"],
       allow_fallback_filters=False,
   )
   m_lsst_i = convert_magnitude(
       magnitude=m_ztf_r,
       source_filter_id=ztf_r,
       target_filter_id=lsst_i,
       composition="NEO",
   )

   delta_v_to_g = bandpass_delta_mag("NEO", "V", "LSST_g")
   color_terms = bandpass_color_terms("NEO", source_filter_id="V")

   # Optional: register a custom reflectance template for local analysis.
   register_custom_template(
       template_id="CUSTOM_RED",
       wavelength_nm=np.array([400.0, 600.0, 900.0]),
       reflectance=np.array([0.8, 1.0, 1.3]),
   )

Inspecting Vendored Bandpass Data
---------------------------------

For validation and debugging, inspect the packaged curves/maps/integrals tables.

.. code-block:: python

   import numpy as np
   from adam_core.photometry.bandpasses import (
       compute_mix_integrals,
       get_integrals,
       load_asteroid_templates,
       load_bandpass_curves,
       load_observatory_band_map,
       load_template_integrals,
   )

   curves = load_bandpass_curves()
   mapping = load_observatory_band_map()
   templates = load_asteroid_templates()
   integrals = load_template_integrals()

   ids = np.array(["V", "LSST_r", "DECam_g"], dtype=object)
   neo_int = get_integrals("NEO", ids)
   custom_mix = compute_mix_integrals(0.7, 0.3, ids)

Generic Color and Phase-Law Estimation
--------------------------------------

``estimate_colors`` accepts native ``SourceCatalog`` observations and ``Orbits``
and returns one ``ColorFit`` row for each non-null object ID in first-appearance
order. Python and Rust expose the matching public name ``estimate_colors``.
The Python API is a single-call facade over public ``adam_core::estimate_colors``;
the private IPC adapter only decodes typed inputs, calls that API once, and
encodes its ``ColorFitBatch``. Public Rust owns setup, grouping, propagation,
geometry, canonical-filter resolution, phase fitting, clipping, covariance,
diagnostics, and per-object failure isolation. Rust rows expose the
``ColorFitStatus`` enum; Arrow and Python preserve its stable string values.

Pure-Rust callers obtain bandpasses embedded in the compiled coords crate and
resolved observer-geometry/MPC data without a Python installation or retained
crate-source files:

.. code-block:: rust

   use adam_core::kernel_data::Resolver;
   use adam_core::{
       estimate_colors,
       ColorEstimationResources,
       ColorPhaseModel,
   };

   let resources = ColorEstimationResources::resolve(
       &Resolver::from_env(),
   )?;
   let fits = estimate_colors(
       &observations,
       &orbits,
       ColorPhaseModel::Hg12Star,
       true,
       None,
       false,
       None,
       &resources,
   )?;
   println!("{}", fits.rows[0].status);

These resources initialize shared process state lazily. Embedded bandpass bytes
parse once in memory, while explicit custom directories cache by path. Empty
orbit batches and objects isolated before observer geometry do not initialize
SPICE or MPC obscodes. Observer geometry still uses DE440, EOP
predict/historical/high-precision, and the ITRF93 frame kernel: the same five
geometry dependencies that the old eager generic six-kernel setup furnished.
The lazy path omits only its incidental TLS. Color first calls the shared
``TimeArray::rescale(TimeScale::Tdb)`` path; that established policy uses
ERFA/erfars for UTC↔TAI while retaining project-local TAI↔TT and TT↔TDB
handling. Observer evaluation therefore receives TDB epochs, so SPICE does not
consume an LSK for this path. Kernels accumulate in load order, and the first
successfully loaded nonempty MPC obscodes table remains authoritative. The
estimate holds its SPICE read guard from first observer preparation through all
remaining objects. Identical concurrent first calls wait for one initializer
and then proceed, but callers must initialize the complete observer-geometry
resource set before concurrent mutation. A later generic ``setup_SPICE()`` may
still add TLS, so call it before starting concurrent color or SPICE science.
Until the separately tracked ERFA first-use race is corrected, perform one UTC
rescale on a single thread before concurrent color calls containing UTC times.

By default every resolved canonical filter is an independent fitted intercept.
There is no implicit LSST projection or asteroid composition:

.. code-block:: python

   from adam_core.photometry import estimate_colors

   fits = estimate_colors(
       observations=source_catalog,
       orbits=orbits,
       phi_type="HG12star",  # also "HG" or "c1c2"
       force_g_bounds=True,  # default
       strict_band_mapping=True,  # default: no generic SDSS/PS1 guesses
   )

   usable = [
       row
       for row in fits.table.to_pylist()
       if row["status"] in ("ok", "phase_param_clamped")
   ]
   row = usable[0]
   print(row["filter_ids"])
   print(row["absolute_magnitudes"])
   print(list(zip(
       row["color_lhs_filter_ids"],
       row["color_rhs_filter_ids"],
       row["colors"],
       strict=True,
   )))

``filter_ids`` is byte-wise sorted. ``absolute_magnitudes``,
``absolute_magnitude_sigmas``, and ``num_used_by_filter`` align with it;
``magnitude_covariance`` is its row-major ``N*N`` covariance. Color lists contain
all ``lhs < rhs`` pairs with orientation ``H_lhs - H_rhs``. List children are
never Arrow null: non-identifiable floating-point products are NaN instead.

Composition-dependent projection is opt-in and complete. Supply both the shared
``BandpassComposition`` and an explicit mapping for every source filter that may
participate, including identity mappings. Unlisted filters remain attributable
but count as unsupported:

.. code-block:: python

   fits = estimate_colors(
       source_catalog,
       orbits,
       "HG12star",
       color_term_composition="C",
       filter_projection={
           "ATLAS_c": "LSST_g",
           "ATLAS_o": "LSST_r",
           "LSST_g": "LSST_g",  # explicit identity edge
           "LSST_r": "LSST_r",
       },
   )

Statuses are ``ok``, ``no_orbit``, ``multiple_orbits``,
``no_usable_photometry``, ``too_many_outliers``,
``phase_param_clamped``, ``failed_to_converge``, and ``failed``. Only ``ok``
and ``phase_param_clamped`` carry magnitudes and colors. Null/invalid photometry and
unresolved filters do not abort the batch. Once row classification occurred,
counts obey
``num_obs = num_invalid + num_unsupported_filter + num_clipped + num_used``.
``no_orbit`` and ``multiple_orbits`` have ``num_obs`` but null classification
counts. On attempted-fit failures, ``num_used`` means rows admitted to that fit.
A fit that does not converge retains filter IDs, per-filter counts, and scalar
diagnostics but nulls scientific products; terminal failures null all list
fields.

Short arcs cannot constrain the phase slope. An arc that spans only a few
degrees of phase angle often yields a free ``G`` or ``G12*`` outside its
validity bounds (``G12*`` in ``[0, 1]``, ``G`` in ``[-0.255, 1]``). With the
default ``force_g_bounds=True`` the parameter is then fixed at the nearest
bound and the filter intercepts are refitted. The row has status
``phase_param_clamped``, ``phase_param`` equal to the bound,
``phase_param_sigma`` NaN, and the free value in ``error``. Colors between
filters observed over the same phase angles change very little under clamping
(at most 0.006 mag in ``LSST_g - LSST_r`` across the Rubin First Look
regression objects). Absolute magnitudes depend directly on the phase law, so
clamped ``H`` values carry an unquantified phase-law uncertainty.
``force_g_bounds=False`` reports the free fit unchanged. A nonempty orbit table must use Cartesian ``ecliptic``
coordinates; frame or representation errors fail the call. Heliocentric origin
is validated per matching orbit, so a non-Sun origin produces an isolated
``failed`` row. An empty orbit table produces ``no_orbit`` rows. UTC orbit
epochs are accepted; active non-gravitational solutions produce isolated failed
rows. Isolated failures use clean Rust-native error text without Python
exception-class prefixes. Call-level time conversion errors retain their full
operation context.

Estimating ``H_v`` From Detections
----------------------------------

Use inverse fitting when detections and exposure metadata are available.

.. code-block:: python

   from adam_core.photometry import (
       estimate_absolute_magnitude_v_from_detections,
       estimate_absolute_magnitude_v_from_detections_grouped,
   )

   # Single-object fit.
   fitted = estimate_absolute_magnitude_v_from_detections(
       detections=detections,
       exposures=exposures,
       object_coords=object_coords,
       composition="NEO",
       G=0.15,
       strict_band_mapping=False,
   )

   # Multi-object grouped fit (survey scale).
   grouped = estimate_absolute_magnitude_v_from_detections_grouped(
       detections=detections,
       exposures=exposures,
       object_coords=object_coords,
       object_ids=object_ids,
       composition="NEO",
       G=0.15,
       strict_band_mapping=False,
   )

Variant Light Curves and Collapse
---------------------------------

For uncertain orbits, propagate variant ensembles and collapse back to a mean
light curve with covariance.

.. code-block:: python

   from adam_core.orbits import VariantOrbits

   variants = VariantOrbits.create(orbits, method="sigma-point")
   variant_ephemeris = propagator.generate_ephemeris(
       variants,
       observers,
       predict_magnitudes=True,
       predict_phase_angle=True,
       max_processes=4,
   )

   collapsed = variant_ephemeris.collapse_by_object_id(aberration_mode="recompute")
   print(collapsed.to_dataframe().head())

When to Use
-----------

* ``calculate_*`` primitives: custom geometry and debugging.
* ``generate_ephemeris(..., predict_magnitudes=True, predict_phase_angle=True)``:
  production light-curve generation.
* ``predict_magnitudes`` + bandpass mapping: survey/filter-aware prediction.
* ``estimate_colors``: generic canonical-filter colors and shared phase-law fits.
* ``estimate_absolute_magnitude_*``: calibrating ``H_v`` from detection history.
* ``VariantEphemeris.collapse_by_object_id``: uncertainty-aware light curves.

Related Documentation
---------------------

* :doc:`rotation_periods`
* :doc:`../use_cases/observability_and_light_curves`
* :doc:`../reference/api/adam_core.photometry`
* :doc:`../reference/api/adam_core.propagator`
* :doc:`../reference/api/adam_core.orbits`
