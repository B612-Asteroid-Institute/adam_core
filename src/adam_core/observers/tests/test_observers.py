from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from adam_core._rust.arrow import pa, pc

from ...coordinates.origin import OriginCodes
from ...time import Timestamp
from ...utils.spice import get_perturber_state, get_spice_body_state
from ...utils.spice_backend import NotCovered, get_backend
from ..observers import (
    E_EARTH,
    OBSERVATORY_CODES,
    OBSERVATORY_PARALLAX_COEFFICIENTS,
    Observers,
)
from ..state import get_mpc_observer_state, get_observer_state


def _has_geodetic_coordinates(code: str) -> bool:
    parallax_coeffs = OBSERVATORY_PARALLAX_COEFFICIENTS.select("code", code)
    if len(parallax_coeffs) == 0:
        return False
    row = parallax_coeffs.table.to_pylist()[0]
    return not np.any(np.isnan([row["longitude"], row["cos_phi"], row["sin_phi"]]))


def _valid_mpc_code(*, backend=None) -> str | None:
    for code in sorted(OBSERVATORY_CODES):
        if code == "500" or len(code) != 3 or not _has_geodetic_coordinates(code):
            continue
        if backend is None:
            return code
        try:
            backend.bodn2c(code)
        except NotCovered:
            return code
    return None


@pytest.fixture
def codes_times() -> tuple[pa.Array, Timestamp]:
    codes = pa.array(
        ["500", "X05", "I41", "X05", "I41", "W84", "500"],
    )

    times = Timestamp.from_kwargs(
        days=[59000, 59001, 59002, 59003, 59004, 59005, 59006],
        nanos=[0, 0, 0, 0, 0, 0, 0],
        scale="tdb",
    )
    return codes, times


def test_Observers_from_codes(codes_times) -> None:
    # Test that observers from code returns the correct number of observers
    # and in the order that they were requested
    codes, times = codes_times

    observers = Observers.from_codes(codes, times)
    assert len(observers) == 7
    assert pc.all(pc.equal(observers.code, codes)).as_py()
    assert pc.all(pc.equal(observers.coordinates.time.days, times.days)).as_py()
    assert pc.all(pc.equal(observers.coordinates.time.nanos, times.nanos)).as_py()


def test_Observers_from_codes_non_pyarrow(codes_times) -> None:
    # Test that observers from code returns the correct number of observers
    # and in the order that they were requested
    codes, times = codes_times

    observers = Observers.from_codes(codes.to_numpy(zero_copy_only=False), times)
    assert len(observers) == 7
    assert pc.all(pc.equal(observers.code, codes)).as_py()
    assert pc.all(pc.equal(observers.coordinates.time.days, times.days)).as_py()
    assert pc.all(pc.equal(observers.coordinates.time.nanos, times.nanos)).as_py()

    observers = Observers.from_codes(codes.to_pylist(), times)
    assert len(observers) == 7
    assert pc.all(pc.equal(observers.code, codes)).as_py()
    assert pc.all(pc.equal(observers.coordinates.time.days, times.days)).as_py()
    assert pc.all(pc.equal(observers.coordinates.time.nanos, times.nanos)).as_py()


def test_Observers_from_codes_batch_spanning_earth_orientation_kernels() -> None:
    """One batch may need several binary PCKs: the historical, high-precision and
    predicted Earth orientation kernels have disjoint coverage (the predicted
    kernel starts 2020-01-01; the high-precision one ends a few months after its
    release). CSPICE serves each epoch from the kernel covering it, and so must
    the Rust backend: a batch holding a 2010 epoch and a 2035 epoch has to
    succeed and equal the per-epoch results (before the fix it raised NotCovered
    although every single epoch resolved)."""
    code = _valid_mpc_code()
    assert code is not None
    mjds = [
        55200.0,
        64328.0,
    ]  # 2010-01-04 (pre predicted kernel), 2035-01-01 (predicted only)
    times = Timestamp.from_mjd(mjds, scale="utc")
    batch = Observers.from_codes([code] * len(mjds), times)
    assert len(batch) == len(mjds)
    for i, mjd in enumerate(mjds):
        single = Observers.from_code(code, Timestamp.from_mjd([mjd], scale="utc"))
        np.testing.assert_array_equal(
            batch.coordinates.values[i], single.coordinates.values[0]
        )


def test_Observers_from_codes_raises(codes_times) -> None:
    # Test that observers from code raises an error if the codes and times
    # are not the same length
    codes, times = codes_times

    with pytest.raises(ValueError, match="codes and times must have the same length."):
        Observers.from_codes(codes[:3], times)
    with pytest.raises(ValueError, match="codes and times must have the same length."):
        Observers.from_codes(codes, times[:3])

    with pytest.raises(
        ValueError,
        match="INVALID_CODE is not a valid MPC observatory code and was not found in SPICE kernels",
    ):
        Observers.from_codes(["INVALID_CODE"], times[:1])


def test_get_mpc_observer_state_unique_epoch_scatter_matches_per_row() -> None:
    # Mixed duplicate/unique times: the vectorized unique-epoch path must
    # produce the same states as computing each row independently, with
    # results scattered back to the correct rows. Guards the O(N * U) ->
    # O(N log N) rewrite of the topocentric correction loop.
    mjds = [59002.75, 59000.0, 59000.5, 59001.25, 59000.0, 59001.25]
    times = Timestamp.from_mjd(np.array(mjds), scale="tdb")
    combined = get_mpc_observer_state("X05", times)

    for i, mjd in enumerate(mjds):
        single = get_mpc_observer_state(
            "X05", Timestamp.from_mjd(np.array([mjd]), scale="tdb")
        )
        np.testing.assert_allclose(combined.r[i], single.r[0], rtol=1e-13, atol=1e-16)
        np.testing.assert_allclose(combined.v[i], single.v[0], rtol=1e-13, atol=1e-16)

    # Duplicate-time rows must be exactly identical to each other.
    np.testing.assert_array_equal(combined.r[1], combined.r[4])
    np.testing.assert_array_equal(combined.v[1], combined.v[4])
    np.testing.assert_array_equal(combined.r[3], combined.r[5])
    np.testing.assert_array_equal(combined.v[3], combined.v[5])


def test_ObservatoryParallaxCoefficients_lon_lat() -> None:
    # Data taken from: https://en.wikipedia.org/wiki/List_of_observatory_codes
    # From: https://geohack.toolforge.org/geohack.php?pagename=Zwicky_Transient_Facility&params=33.35731_N_116.85981_W_
    I41 = OBSERVATORY_PARALLAX_COEFFICIENTS.select("code", "I41")
    lon, lat = I41.lon_lat()
    np.testing.assert_allclose(lon[0], -116.85981, atol=1e-4, rtol=0)
    np.testing.assert_allclose(lat[0], 33.35731, atol=1e-4, rtol=0)

    # From: https://geohack.toolforge.org/geohack.php?pagename=Vera_C._Rubin_Observatory&params=30_14_40.7_S_70_44_57.9_W_region:CL-CO_type:landmark
    X05 = OBSERVATORY_PARALLAX_COEFFICIENTS.select("code", "X05")
    lon, lat = X05.lon_lat()
    np.testing.assert_allclose(lon[0], -70.749417, atol=1e-4, rtol=0)
    np.testing.assert_allclose(lat[0], -30.244639, atol=1e-4, rtol=0)

    # From: https://geohack.toolforge.org/geohack.php?pagename=V%C3%ADctor_M._Blanco_Telescope&params=30.16967_S_70.80653_W_
    W84 = OBSERVATORY_PARALLAX_COEFFICIENTS.select("code", "W84")
    lon, lat = W84.lon_lat()
    np.testing.assert_allclose(lon[0], -70.80653, atol=1e-3, rtol=0)
    np.testing.assert_allclose(lat[0], -30.169679, atol=1e-3, rtol=0)

    # From: https://geohack.toolforge.org/geohack.php?params=32_22_48.6_S_20_48_38.1_E
    M22 = OBSERVATORY_PARALLAX_COEFFICIENTS.select("code", "M22")
    lon, lat = M22.lon_lat()
    # The MPC's published coordinates moved by ~1 arcsec (mpc-obscodes
    # 20.81059 -> 20.81033 deg) from the geohack value; 1e-3 as for W84.
    np.testing.assert_allclose(lon[0], 20.810583, atol=1e-3, rtol=0)
    np.testing.assert_allclose(lat[0], -32.380167, atol=1e-3, rtol=0)

    # From: https://geohack.toolforge.org/geohack.php?params=20_42_26.04_N_156_15_21.28_W
    F51 = OBSERVATORY_PARALLAX_COEFFICIENTS.select("code", "F51")
    lon, lat = F51.lon_lat()
    np.testing.assert_allclose(lon[0], -156.255911, atol=1e-4, rtol=0)
    np.testing.assert_allclose(lat[0], 20.707233, atol=1e-4, rtol=0)


def test_ObservatoryParallaxCoeffiecients_timezone() -> None:
    I41 = OBSERVATORY_PARALLAX_COEFFICIENTS.select("code", "I41")
    assert I41.timezone() == "America/Los_Angeles"

    X05 = OBSERVATORY_PARALLAX_COEFFICIENTS.select("code", "X05")
    assert X05.timezone() == "America/Santiago"

    W84 = OBSERVATORY_PARALLAX_COEFFICIENTS.select("code", "W84")
    assert W84.timezone() == "America/Santiago"

    M22 = OBSERVATORY_PARALLAX_COEFFICIENTS.select("code", "M22")
    assert M22.timezone() == "Africa/Johannesburg"

    F51 = OBSERVATORY_PARALLAX_COEFFICIENTS.select("code", "F51")
    assert F51.timezone() == "Pacific/Honolulu"


def test_ObservatoryParallaxCoefficients_timezone_validity_and_timing() -> None:
    from zoneinfo import ZoneInfo

    from adam_core import _rust_native as _rn

    coefficients = OBSERVATORY_PARALLAX_COEFFICIENTS
    timezone_names = coefficients.timezone()
    assert len(timezone_names) == len(coefficients)
    for timezone_name in timezone_names:
        if timezone_name != "None":
            ZoneInfo(timezone_name)

    samples = _rn.benchmark_observatory_timezones_numpy(
        coefficients.longitude.to_numpy(zero_copy_only=False),
        coefficients.cos_phi.to_numpy(zero_copy_only=False),
        coefficients.sin_phi.to_numpy(zero_copy_only=False),
        float(E_EARTH**2),
        1,
        2,
        1,
    )
    assert len(samples) == 2
    assert all(sample[0] >= 0.0 for sample in samples)


def test_origincode_observer() -> None:
    """Test getting observer state using an OriginCodes enum."""
    test_time = Timestamp.from_iso8601(["2022-01-01T00:00:00Z"])

    # Test with EARTH OriginCode
    earth_code = OriginCodes.EARTH

    # Get state using get_observer_state
    observer_state = get_observer_state(
        earth_code, test_time, frame="ecliptic", origin=OriginCodes.SUN
    )

    # Get state using get_perturber_state
    perturber_state = get_perturber_state(
        earth_code, test_time, frame="ecliptic", origin=OriginCodes.SUN
    )

    # Both should return identical results
    np.testing.assert_allclose(
        observer_state.values, perturber_state.values, rtol=1e-10
    )


def test_mpc_observatory_code() -> None:
    """Test getting observer state using an MPC observatory code."""
    test_time = Timestamp.from_iso8601(["2022-01-01T00:00:00Z"])

    # Use "500" (geocenter) which should return Earth's state directly
    geocenter_state = get_observer_state(
        "500", test_time, frame="ecliptic", origin=OriginCodes.SUN
    )

    # Get Earth's state
    earth_state = get_perturber_state(
        OriginCodes.EARTH, test_time, frame="ecliptic", origin=OriginCodes.SUN
    )

    # Both should return identical results
    np.testing.assert_allclose(geocenter_state.values, earth_state.values, rtol=1e-10)

    test_code = _valid_mpc_code()
    if test_code is not None:

        # Get state using the MPC code
        mpc_state = get_observer_state(
            test_code, test_time, frame="ecliptic", origin=OriginCodes.SUN
        )

        # Verify we got valid state vectors
        assert mpc_state.values.shape == (1, 6)
        assert mpc_state.frame == "ecliptic"
        assert mpc_state.origin.code[0].as_py() == "SUN"

        # The MPC observatory state should be near Earth but not identical
        # (it's on Earth's surface)
        earth_distance = np.linalg.norm(
            mpc_state.values[0, :3] - earth_state.values[0, :3]
        )

        # Distance should be small (Earth radius is about 4.2e-5 AU)
        assert 1e-6 < earth_distance < 1e-4


def test_signed_numeric_naif_observer_and_typed_label(tmp_path: Path) -> None:
    """Signed NAIF text and the typed API share one Rust state path."""
    from adam_core.spice import write_spk_type9
    from adam_core.utils.spice import (
        register_spice_kernel,
        setup_SPICE,
        unregister_spice_kernel,
    )

    setup_SPICE()
    times = Timestamp.from_mjd([60000.0, 60000.25, 60000.5], scale="tdb")
    epochs = times.et().to_numpy(zero_copy_only=False)
    states = np.column_stack(
        [
            np.linspace(1.0e7, 1.1e7, len(times)),
            np.linspace(2.0e7, 2.1e7, len(times)),
            np.linspace(3.0e7, 3.1e7, len(times)),
            np.full(len(times), 1.0),
            np.full(len(times), 2.0),
            np.full(len(times), 3.0),
        ]
    )
    kernel = tmp_path / "numeric-observer.bsp"
    write_spk_type9(
        kernel,
        target=-95,
        center=10,
        frame="J2000",
        segment_id="NUMERIC_OBSERVER",
        degree=1,
        states=states,
        epochs_et=epochs,
    )
    register_spice_kernel(str(kernel))
    try:
        numeric = Observers.from_code("-95", times)
        typed = Observers.from_naif_code(-95, times, code="TESS")
        assert numeric.code.to_pylist() == ["-95"] * len(times)
        assert typed.code.to_pylist() == ["TESS"] * len(times)
        np.testing.assert_array_equal(
            numeric.coordinates.values, typed.coordinates.values
        )
        with pytest.raises(ValueError, match="signed 32-bit"):
            Observers.from_naif_code(2**31, times)
        with pytest.raises(ValueError, match="signed 32-bit"):
            Observers.from_code("2147483648", times)
    finally:
        unregister_spice_kernel(str(kernel))


@pytest.mark.parametrize(
    ("naif_id", "origin_code"),
    [
        (399, OriginCodes.EARTH),
        (301, OriginCodes.MOON),
        (499, OriginCodes.MARS),
    ],
)
def test_typed_naif_id_bypasses_mpc_decimal_precedence(
    naif_id: int, origin_code: OriginCodes, tmp_path: Path
) -> None:
    """Typed body IDs never become same-looking three-digit MPC sites."""
    from adam_core.utils.spice import (
        register_spice_kernel,
        setup_SPICE,
        unregister_spice_kernel,
    )

    setup_SPICE()
    times = Timestamp.from_mjd([60000.0, 60000.25], scale="tdb")
    assert str(naif_id) in OBSERVATORY_CODES

    # The default DE440 set exposes Earth and Moon but not the Mars centre 499.
    # Add a J2000 direct segment so typed 499 can still be compared with the
    # independent, established OriginCodes.MARS path.
    extra_kernel = None
    if naif_id == OriginCodes.MARS.value:
        extra_kernel = tmp_path / "mars-499.bsp"
        _write_observer_route_kernel(
            extra_kernel,
            times,
            target=naif_id,
            center=10,
            frame="J2000",
            position_km=2.5e8,
        )
        register_spice_kernel(str(extra_kernel))

    try:
        # F2 regression: from_naif_code must not stringify through from_codes.
        with patch.object(
            Observers,
            "from_codes",
            side_effect=AssertionError("typed NAIF identity entered the MPC text path"),
        ):
            typed = Observers.from_naif_code(naif_id, times, code=f"BODY {naif_id}")

        expected = Observers.from_code(origin_code, times)
        np.testing.assert_allclose(
            typed.coordinates.values,
            expected.coordinates.values,
            rtol=1e-14,
            atol=1e-14,
        )
        assert typed.code.to_pylist() == [f"BODY {naif_id}"] * len(times)

        mpc_site = Observers.from_code(str(naif_id), times)
        assert not np.allclose(
            typed.coordinates.values[:, :3],
            mpc_site.coordinates.values[:, :3],
            rtol=0.0,
            atol=1e-8,
        )
    finally:
        if extra_kernel is not None:
            unregister_spice_kernel(str(extra_kernel))


def _write_observer_route_kernel(
    path: Path,
    times: Timestamp,
    *,
    target: int,
    center: int,
    frame: str,
    position_km: float,
) -> None:
    from adam_core.spice import write_spk_type9

    epochs = times.et().to_numpy(zero_copy_only=False)
    states = np.zeros((len(times), 6), dtype=np.float64)
    states[:, 0] = position_km
    write_spk_type9(
        path,
        target=target,
        center=center,
        frame=frame,
        segment_id=f"ROUTE_{target}_{center}_{frame}",
        degree=1,
        states=states,
        epochs_et=epochs,
    )


def _rotate_j2000_to_eclipj2000_independent(states: np.ndarray) -> np.ndarray:
    """Rotate states using the independently specified IAU J2000 obliquity."""
    epsilon = np.radians(84_381.448 / 3_600.0)
    sine, cosine = np.sin(epsilon), np.cos(epsilon)
    rotated = np.array(states, dtype=np.float64, copy=True)
    for offset in (0, 3):
        y = states[:, offset + 1]
        z = states[:, offset + 2]
        rotated[:, offset + 1] = cosine * y + sine * z
        rotated[:, offset + 2] = -sine * y + cosine * z
    return rotated


def _patch_spk_summary_i32(
    path: Path, value: int, *, index: int = 0, offset_in_summary: int
) -> None:
    """Patch one frozen DAF summary integer in a synthetic test fixture."""
    import struct

    offset = 1024 + 24 + index * 40 + offset_in_summary
    with path.open("r+b") as file:
        file.seek(offset)
        file.write(struct.pack("<i", value))
        file.flush()


def _write_frame_fixture(
    path: Path,
    times: Timestamp,
    *,
    target: int,
    center: int,
    frame: str,
    data_type: int,
    base_j2000_km: tuple[float, float, float],
    velocity_j2000_km_s: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Write fixed linear Type-9/13 states and return independent references."""
    from adam_core.spice import write_spk_type9

    epochs = times.et().to_numpy(zero_copy_only=False)
    delta = epochs - epochs[0]
    j2000 = np.column_stack(
        [
            base_j2000_km[0] + velocity_j2000_km_s[0] * delta,
            base_j2000_km[1] + velocity_j2000_km_s[1] * delta,
            base_j2000_km[2] + velocity_j2000_km_s[2] * delta,
            np.full(len(times), velocity_j2000_km_s[0]),
            np.full(len(times), velocity_j2000_km_s[1]),
            np.full(len(times), velocity_j2000_km_s[2]),
        ]
    )
    native = (
        j2000 if frame == "J2000" else _rotate_j2000_to_eclipj2000_independent(j2000)
    )
    write_spk_type9(
        path,
        target=target,
        center=center,
        frame=frame,
        segment_id=f"FROZEN_{target}_{center}_{frame}_TYPE_{data_type}",
        degree=1,
        states=native,
        epochs_et=epochs,
    )
    if data_type == 13:
        # Type 9 and 13 discrete-state layouts share states, epochs and the
        # trailing window-size-minus-one word. This is the same frozen fixture
        # conversion used by the published SpiceKit 0.3.0 regression.
        _patch_spk_summary_i32(path, 13, offset_in_summary=28)
    else:
        assert data_type == 9
    return j2000, native, epochs


# Frozen before this candidate from the supplied public DE440/CSPICE science
# packet: Sun relative to SSB in ECLIPJ2000, km and km/s, at MJD UTC
# 60600.25, 60600.75, 60601.25, and 60601.75.
_FROZEN_DE440_SUN_SSB_ECLIP_KM_S = np.array(
    [
        [
            -936286.612231427,
            -688022.8281837297,
            28106.921118678758,
            0.011694237998881127,
            -0.007801257125117615,
            -0.00017645837712472034,
        ],
        [
            -935781.315401622,
            -688359.6700688608,
            28099.29427396122,
            0.011699135415363224,
            -0.007793272505011444,
            -0.00017663648755125282,
        ],
        [
            -935275.8067886983,
            -688696.1667459817,
            28091.65970882488,
            0.011704042746327616,
            -0.007785275230253873,
            -0.00017681580134384575,
        ],
        [
            -934770.0859677825,
            -689032.3176629419,
            28084.017371615686,
            0.011708959832928816,
            -0.007777265048506696,
            -0.00017699630322094142,
        ],
    ]
)


def _assert_core_state_matches_km(
    actual_au_day: np.ndarray,
    expected_km_s: np.ndarray,
    *,
    position_atol_km: float = 5e-6,
    velocity_atol_km_s: float = 5e-10,
) -> None:
    km_per_au = 149_597_870.700
    actual = np.array(actual_au_day, copy=True)
    actual[:, :3] *= km_per_au
    actual[:, 3:] *= km_per_au / 86_400.0
    np.testing.assert_allclose(
        actual[:, :3], expected_km_s[:, :3], rtol=0.0, atol=position_atol_km
    )
    np.testing.assert_allclose(
        actual[:, 3:], expected_km_s[:, 3:], rtol=0.0, atol=velocity_atol_km_s
    )


@pytest.mark.parametrize("data_type", [9, 13])
@pytest.mark.parametrize("frame", ["J2000", "ECLIPJ2000"])
def test_public_observer_paths_compose_type9_and_type13_frames(
    tmp_path: Path, data_type: int, frame: str
) -> None:
    """Typed, numeric, batch, and Core-bound aliases return requested frame."""
    from adam_core.spice import spk_coverage
    from adam_core.utils.spice import (
        register_spice_kernel,
        setup_SPICE,
        unregister_spice_kernel,
    )

    setup_SPICE()
    times = Timestamp.from_mjd([60000.0, 60000.25, 60000.5], scale="tdb")
    kernel = tmp_path / f"public-{data_type}-{frame}.bsp"
    alias = tmp_path / f"public-{data_type}-{frame}.tk"
    j2000, native, epochs = _write_frame_fixture(
        kernel,
        times,
        target=-95,
        center=10,
        frame=frame,
        data_type=data_type,
        base_j2000_km=(12_345.25, -23_456.5, 34_567.75),
        velocity_j2000_km_s=(1.25, -2.5, 3.75),
    )
    expected_eclip = _rotate_j2000_to_eclipj2000_independent(j2000)
    alias.write_text(
        "\\begindata\n"
        "  NAIF_BODY_NAME += ( 'CORE FRAME TEST' )\n"
        "  NAIF_BODY_CODE += ( -95 )\n"
        "\\begintext\n"
    )

    assert spk_coverage(kernel, -95) == [(float(epochs[0]), float(epochs[-1]))]
    assert spk_coverage(kernel, -170) == []
    register_spice_kernel(str(kernel))
    register_spice_kernel(str(alias))
    try:
        with patch(
            "adam_core.utils.spice.get_spice_body_state",
            side_effect=AssertionError("legacy state fallback was called"),
        ):
            numeric = Observers.from_code("-95", times)
            typed = Observers.from_naif_code(-95, times, code="TESS")
            named = Observers.from_code("CORE FRAME TEST", times)
            batch = Observers.from_codes(["-95", "CORE FRAME TEST", "-95"], times)
        for observers in (numeric, typed, named, batch):
            _assert_core_state_matches_km(observers.coordinates.values, expected_eclip)
        assert numeric.code.to_pylist() == ["-95"] * 3
        assert typed.code.to_pylist() == ["TESS"] * 3
        assert named.code.to_pylist() == ["CORE FRAME TEST"] * 3
        assert batch.code.to_pylist() == ["-95", "CORE FRAME TEST", "-95"]

        # Requested ECLIPJ2000 output must equal the native payload only for an
        # ECLIPJ2000 segment; the J2000 segment is independently rotated.
        if frame == "ECLIPJ2000":
            np.testing.assert_allclose(native, expected_eclip, rtol=0.0, atol=1e-12)
        outside = Timestamp.from_mjd([59999.0], scale="tdb")
        with pytest.raises(RuntimeError, match="do not cover"):
            Observers.from_naif_code(-95, outside)
    finally:
        unregister_spice_kernel(str(alias))
        unregister_spice_kernel(str(kernel))


@pytest.mark.parametrize("data_type", [9, 13])
@pytest.mark.parametrize("frame", ["J2000", "ECLIPJ2000"])
def test_ssb_segment_composes_with_frozen_real_sun_chain(
    tmp_path: Path, data_type: int, frame: str
) -> None:
    """A TESS-shaped SSB segment composes with pinned DE440 Sun states."""
    from adam_core.utils.spice import (
        register_spice_kernel,
        setup_SPICE,
        unregister_spice_kernel,
    )

    setup_SPICE()
    times = Timestamp.from_mjd([60600.25, 60600.75, 60601.25, 60601.75], scale="utc")
    kernel = tmp_path / f"ssb-sun-{data_type}-{frame}.bsp"
    j2000, _native, _epochs = _write_frame_fixture(
        kernel,
        times,
        target=-95,
        center=0,
        frame=frame,
        data_type=data_type,
        base_j2000_km=(89_878_000.0, 116_700_000.0, 4_000_000.0),
        velocity_j2000_km_s=(-0.21, 0.54, -0.07),
    )
    target_eclip = _rotate_j2000_to_eclipj2000_independent(j2000)
    expected_sun_relative = target_eclip - _FROZEN_DE440_SUN_SSB_ECLIP_KM_S

    register_spice_kernel(str(kernel))
    try:
        observers = Observers.from_naif_code(-95, times, code="TESS")
        assert observers.code.to_pylist() == ["TESS"] * 4
        assert len(observers) == len(times) == 4
        _assert_core_state_matches_km(
            observers.coordinates.values,
            expected_sun_relative,
            position_atol_km=5.0,
            velocity_atol_km_s=5e-6,
        )
    finally:
        unregister_spice_kernel(str(kernel))


def test_mixed_frame_route_composes_position_and_velocity(tmp_path: Path) -> None:
    """Selected ECLIPJ2000 child and J2000 parent compose in output frame."""
    from adam_core.utils.spice import (
        register_spice_kernel,
        setup_SPICE,
        unregister_spice_kernel,
    )

    setup_SPICE()
    times = Timestamp.from_mjd([60001.0, 60001.25, 60001.5], scale="tdb")
    parent = tmp_path / "mixed-parent-j2000.bsp"
    child = tmp_path / "mixed-child-ecliptic.bsp"
    parent_j2000, _, _ = _write_frame_fixture(
        parent,
        times,
        target=42,
        center=10,
        frame="J2000",
        data_type=13,
        base_j2000_km=(101_000.0, 202_000.0, -303_000.0),
        velocity_j2000_km_s=(-4.0, 5.0, -6.0),
    )
    child_j2000, _, _ = _write_frame_fixture(
        child,
        times,
        target=-95,
        center=42,
        frame="ECLIPJ2000",
        data_type=9,
        base_j2000_km=(7_000.0, -8_000.0, 9_000.0),
        velocity_j2000_km_s=(0.75, -1.25, 1.5),
    )
    expected = _rotate_j2000_to_eclipj2000_independent(child_j2000 + parent_j2000)
    register_spice_kernel(str(parent))
    register_spice_kernel(str(child))
    try:
        observers = Observers.from_naif_code(-95, times)
        _assert_core_state_matches_km(observers.coordinates.values, expected)
    finally:
        unregister_spice_kernel(str(child))
        unregister_spice_kernel(str(parent))


def test_selected_priority_path_aliases_and_unload_remain_correct(
    tmp_path: Path,
) -> None:
    """Aliases stay one identity; unload exposes a frame-correct lower file."""
    from adam_core.utils.spice import (
        list_registered_kernels,
        register_spice_kernel,
        setup_SPICE,
        unregister_spice_kernel,
    )

    setup_SPICE()
    times = Timestamp.from_mjd([60002.0, 60002.25], scale="tdb")
    lower = tmp_path / "lower-priority-ecliptic.bsp"
    higher = tmp_path / "higher-priority-j2000.bsp"
    lower_j2000, _, _ = _write_frame_fixture(
        lower,
        times,
        target=-95,
        center=10,
        frame="ECLIPJ2000",
        data_type=9,
        base_j2000_km=(10_000.0, 20_000.0, -30_000.0),
        velocity_j2000_km_s=(1.0, 2.0, -3.0),
    )
    higher_j2000, _, _ = _write_frame_fixture(
        higher,
        times,
        target=-95,
        center=10,
        frame="J2000",
        data_type=9,
        base_j2000_km=(40_000.0, -50_000.0, 60_000.0),
        velocity_j2000_km_s=(4.0, -5.0, 6.0),
    )
    double_slash = f"{tmp_path}//higher-priority-j2000.bsp"
    dot_alias = f"{tmp_path}/./higher-priority-j2000.bsp"
    register_spice_kernel(str(lower))
    register_spice_kernel(str(higher))
    register_spice_kernel(double_slash)
    register_spice_kernel(dot_alias)
    try:
        registered = list_registered_kernels()
        assert str(higher) in registered
        assert double_slash not in registered
        assert dot_alias not in registered
        selected = Observers.from_naif_code(-95, times, code="SELECTED")
        _assert_core_state_matches_km(
            selected.coordinates.values,
            _rotate_j2000_to_eclipj2000_independent(higher_j2000),
        )

        unregister_spice_kernel(dot_alias)
        assert str(higher) not in list_registered_kernels()
        exposed = Observers.from_naif_code(-95, times, code="EXPOSED")
        _assert_core_state_matches_km(
            exposed.coordinates.values,
            _rotate_j2000_to_eclipj2000_independent(lower_j2000),
        )
        assert exposed.code.to_pylist() == ["EXPOSED"] * 2
    finally:
        unregister_spice_kernel(dot_alias)
        unregister_spice_kernel(double_slash)
        unregister_spice_kernel(str(higher))
        unregister_spice_kernel(str(lower))


def test_selected_unsupported_frame_fails_without_masking_discarded_suffix(
    tmp_path: Path,
) -> None:
    """Unsupported selected conversion fails; an unused suffix is irrelevant."""
    from adam_core.utils.spice import (
        register_spice_kernel,
        setup_SPICE,
        unregister_spice_kernel,
    )

    setup_SPICE()
    times = Timestamp.from_mjd([60003.0, 60003.25], scale="tdb")
    child = tmp_path / "supported-child.bsp"
    discarded = tmp_path / "discarded-unsupported-suffix.bsp"
    child_j2000, _, _ = _write_frame_fixture(
        child,
        times,
        target=-95,
        center=10,
        frame="ECLIPJ2000",
        data_type=9,
        base_j2000_km=(7_000.0, 8_000.0, 9_000.0),
        velocity_j2000_km_s=(0.7, 0.8, 0.9),
    )
    _write_frame_fixture(
        discarded,
        times,
        target=10,
        center=0,
        frame="J2000",
        data_type=9,
        base_j2000_km=(100_000.0, 200_000.0, 300_000.0),
        velocity_j2000_km_s=(1.0, 2.0, 3.0),
    )
    _patch_spk_summary_i32(discarded, 999, offset_in_summary=24)
    register_spice_kernel(str(child))
    register_spice_kernel(str(discarded))
    try:
        direct = Observers.from_naif_code(-95, times)
        _assert_core_state_matches_km(
            direct.coordinates.values,
            _rotate_j2000_to_eclipj2000_independent(child_j2000),
        )
    finally:
        unregister_spice_kernel(str(discarded))
        unregister_spice_kernel(str(child))

    selected_child = tmp_path / "selected-child.bsp"
    selected_parent = tmp_path / "selected-unsupported-parent.bsp"
    _write_frame_fixture(
        selected_child,
        times,
        target=-96,
        center=42,
        frame="ECLIPJ2000",
        data_type=9,
        base_j2000_km=(1_000.0, 2_000.0, 3_000.0),
        velocity_j2000_km_s=(0.1, 0.2, 0.3),
    )
    _write_frame_fixture(
        selected_parent,
        times,
        target=42,
        center=10,
        frame="J2000",
        data_type=13,
        base_j2000_km=(4_000.0, 5_000.0, 6_000.0),
        velocity_j2000_km_s=(0.4, 0.5, 0.6),
    )
    _patch_spk_summary_i32(selected_parent, 999, offset_in_summary=24)
    register_spice_kernel(str(selected_child))
    register_spice_kernel(str(selected_parent))
    try:
        with pytest.raises(RuntimeError, match="unsupported SPK reference frame 999"):
            Observers.from_naif_code(-96, times)
    finally:
        unregister_spice_kernel(str(selected_parent))
        unregister_spice_kernel(str(selected_child))


def test_typed_naif_empty_and_validation_contracts() -> None:
    empty = Observers.from_naif_code(-95, Timestamp.empty(), code="TESS")
    assert len(empty) == 0
    with pytest.raises(ValueError, match="must be an integer"):
        Observers.from_naif_code(True, Timestamp.empty())
    with pytest.raises(ValueError, match="non-empty"):
        Observers.from_naif_code(-95, Timestamp.empty(), code="")
    with pytest.raises(ValueError, match="signed 32-bit"):
        Observers.from_naif_code(2**31, Timestamp.empty())


def test_invalid_code() -> None:
    """Test that using an invalid code raises the correct error."""
    test_time = Timestamp.from_iso8601(["2022-01-01T00:00:00Z"])

    # Try with a completely invalid code
    with pytest.raises(ValueError, match="not a valid MPC observatory code"):
        get_observer_state(
            "INVALID_CODE", test_time, frame="ecliptic", origin=OriginCodes.SUN
        )

    # Try with an invalid type
    with pytest.raises(AssertionError, match="code must be a string or OriginCodes"):
        get_observer_state(
            123,  # Not a string or OriginCodes
            test_time,
            frame="ecliptic",
            origin=OriginCodes.SUN,
        )


def test_mpc_vs_spice_precedence(tmp_path: Path) -> None:
    """Test that MPC observatory codes take precedence over a SPICE body
    binding sharing the same name. We register a temporary text kernel
    that aliases an unused MPC code to Mars, then verify the resolver
    still returns the MPC location — not Mars."""
    test_time = Timestamp.from_iso8601(["2022-01-01T00:00:00Z"])

    backend = get_backend()

    # Pick a valid Earth-based MPC code not already in SPICE's body-name table.
    test_mpc_code = _valid_mpc_code(backend=backend)
    if test_mpc_code is None:
        pytest.skip("Could not find a suitable MPC code for this test")

    mpc_state = get_mpc_observer_state(
        test_mpc_code, test_time, frame="ecliptic", origin=OriginCodes.SUN
    )
    mars_state = get_spice_body_state(
        OriginCodes.MARS_BARYCENTER.value,
        test_time,
        frame="ecliptic",
        origin=OriginCodes.SUN,
    )

    # Declare the alias via a text kernel — the runtime equivalent of
    # spiceypy's boddef, but through the pure-Rust text-kernel parser.
    alias_path = tmp_path / "mpc_alias.tk"
    alias_path.write_text(
        "\\begindata\n"
        f"  NAIF_BODY_NAME += ( '{test_mpc_code}' )\n"
        f"  NAIF_BODY_CODE += ( {OriginCodes.MARS_BARYCENTER.value} )\n"
        "\\begintext\n"
    )
    backend.furnsh(str(alias_path))
    try:
        hybrid_state = get_observer_state(
            test_mpc_code, test_time, frame="ecliptic", origin=OriginCodes.SUN
        )
        np.testing.assert_allclose(hybrid_state.values, mpc_state.values, rtol=1e-10)
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(
                hybrid_state.values, mars_state.values, rtol=1e-10
            )
    finally:
        backend.unload(str(alias_path))
