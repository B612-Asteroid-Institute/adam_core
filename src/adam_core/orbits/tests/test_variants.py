import numpy as np
import pyarrow.compute as pc
import pytest

from adam_core import _rust_native

from ...coordinates import CartesianCoordinates, Origin, SphericalCoordinates
from ...coordinates.covariances import CoordinateCovariances
from ...orbits.ephemeris import Ephemeris
from ...orbits.orbits import Orbits
from ...orbits.physical_parameters import PhysicalParameters
from ...time import Timestamp
from ...utils.helpers.orbits import make_real_orbits
from ..variants import VariantEphemeris, VariantOrbits


def _covariance_orbits(
    covariances: np.ndarray, with_physical_parameters: bool = False
) -> Orbits:
    """Orbits with explicit per-row covariance matrices for sampling tests."""
    n = covariances.shape[0]
    kwargs = dict(
        orbit_id=[f"o{i}" for i in range(n)],
        object_id=[f"obj{i}" for i in range(n)],
        coordinates=CartesianCoordinates.from_kwargs(
            x=np.linspace(1.0, 2.0, n),
            y=np.linspace(0.5, 1.5, n),
            z=np.linspace(0.1, 0.3, n),
            vx=[0.001] * n,
            vy=[0.002] * n,
            vz=[0.003] * n,
            time=Timestamp.from_mjd([60000.0] * n, scale="tdb"),
            covariance=CoordinateCovariances.from_matrix(covariances),
            origin=Origin.from_kwargs(code=["SUN"] * n),
            frame="ecliptic",
        ),
    )
    if with_physical_parameters:
        kwargs["physical_parameters"] = PhysicalParameters.from_kwargs(
            H_v=list(15.0 + np.arange(n)),
            G=[0.15] * n,
        )
    return Orbits.from_kwargs(**kwargs)


def _well_conditioned_covariances(n: int = 3) -> np.ndarray:
    base = np.diag([1e-6, 1e-6, 1e-6, 1e-9, 1e-9, 1e-9])
    return np.stack([base * (i + 1) for i in range(n)])


def _sigma_fallback_covariance() -> np.ndarray:
    """PSD covariance whose sigma points fail the 1e-12 auto reconstruction
    check (large-magnitude correlated entries), forcing the Monte Carlo
    fallback in both the legacy Python and Rust auto-mode samplers."""
    v = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5]) * 1e3
    return np.stack([np.outer(v, v) + np.eye(6)])


def test_VariantOrbits_create_monte_carlo_deterministic_with_seed():
    orbits = _covariance_orbits(_well_conditioned_covariances())
    v1 = VariantOrbits.create(orbits, method="monte-carlo", num_samples=500, seed=42)
    v2 = VariantOrbits.create(orbits, method="monte-carlo", num_samples=500, seed=42)
    assert len(v1) == len(orbits) * 500
    np.testing.assert_array_equal(v1.coordinates.values, v2.coordinates.values)
    np.testing.assert_allclose(
        v1.weights.to_numpy(zero_copy_only=False), 1.0 / 500, rtol=0, atol=0
    )


def test_VariantOrbits_create_monte_carlo_unseeded_is_nondeterministic():
    orbits = _covariance_orbits(_well_conditioned_covariances())
    v1 = VariantOrbits.create(orbits, method="monte-carlo", num_samples=200)
    v2 = VariantOrbits.create(orbits, method="monte-carlo", num_samples=200)
    assert not np.array_equal(v1.coordinates.values, v2.coordinates.values)


def test_VariantOrbits_create_monte_carlo_statistical_reconstruction():
    # Rust-native RNG (decision 2026-07-03: exact scipy RNG parity is not
    # required): gate the Monte Carlo sampler statistically instead.
    covariances = _well_conditioned_covariances(1)
    orbits = _covariance_orbits(covariances)
    variants = VariantOrbits.create(
        orbits, method="monte-carlo", num_samples=20000, seed=7
    )
    # Covariance reconstructs through the public collapse path.
    collapsed = variants.collapse(orbits)
    cov_hat = collapsed.coordinates.covariance.to_matrix()[0]
    np.testing.assert_allclose(np.diag(cov_hat), np.diag(covariances[0]), rtol=0.05)
    # Weighted sample mean matches the nominal state within ~4 standard
    # errors (deterministic given the fixed seed).
    values = variants.coordinates.values
    weights = variants.weights.to_numpy(zero_copy_only=False)
    mean_hat = (values * weights[:, None]).sum(axis=0)
    standard_error = np.sqrt(np.diag(covariances[0]) / 20000)
    z = np.abs(mean_hat - orbits.coordinates.values[0]) / standard_error
    assert z.max() < 4.0


def test_VariantOrbits_create_monte_carlo_preserves_physical_parameters():
    orbits = _covariance_orbits(
        _well_conditioned_covariances(), with_physical_parameters=True
    )
    variants = VariantOrbits.create(
        orbits, method="monte-carlo", num_samples=100, seed=1
    )
    np.testing.assert_array_equal(
        variants.physical_parameters.H_v.to_numpy(zero_copy_only=False),
        np.repeat([15.0, 16.0, 17.0], 100),
    )


def test_VariantOrbits_collapse_paths_have_rust_owned_timing():
    from ..arrow_bridge import orbits_to_record_batch, variants_to_record_batch

    orbits = _covariance_orbits(_well_conditioned_covariances())
    variants = VariantOrbits.create(orbits, method="sigma-point")
    orbit_batch = orbits_to_record_batch(orbits)
    variant_batch = variants_to_record_batch(variants)

    samples = _rust_native.benchmark_collapse_variant_orbits_arrow(
        orbit_batch, variant_batch, 2, 2, 1
    )
    assert len(samples) == 2
    assert all(len(trial) == 2 for trial in samples)
    assert all(value > 0.0 for trial in samples for value in trial)

    orbit_ids = [f"collapsed{i}" for i in range(len(orbits))]
    samples = _rust_native.benchmark_collapse_variant_orbits_by_object_id_arrow(
        variant_batch, orbit_ids, 2, 2, 1
    )
    assert len(samples) == 2
    assert all(len(trial) == 2 for trial in samples)
    assert all(value > 0.0 for trial in samples for value in trial)


def test_VariantOrbits_collapse_by_object_id_rejects_mixed_epochs():
    orbits = _covariance_orbits(_well_conditioned_covariances(2))
    variants = VariantOrbits.create(orbits, method="sigma-point")
    # Same object across two epochs must fail the single-epoch contract.
    mixed = variants.set_column(
        "object_id",
        pc.cast(
            pc.if_else(pc.equal(variants.object_id, "obj0"), "obj0", "obj0"),
            variants.object_id.type,
        ),
    ).set_column(
        "coordinates.time",
        Timestamp.from_kwargs(
            days=pc.add(
                variants.coordinates.time.days,
                pc.if_else(pc.equal(variants.orbit_id, variants.orbit_id[0]), 0, 1),
            ),
            nanos=variants.coordinates.time.nanos,
            scale=variants.coordinates.time.scale,
        ),
    )
    with pytest.raises(AssertionError):
        mixed.collapse_by_object_id()


def test_VariantOrbits_create_auto_falls_back_to_monte_carlo():
    # The legacy Python sampler picks the identical branch on this input
    # (sigma-point reconstruction misses the 1e-12 absolute tolerance).
    orbits = _covariance_orbits(_sigma_fallback_covariance())
    v1 = VariantOrbits.create(orbits, method="auto", num_samples=300, seed=11)
    assert len(v1) == 300
    # Improvement over legacy: the fallback honors the seed.
    v2 = VariantOrbits.create(orbits, method="auto", num_samples=300, seed=11)
    np.testing.assert_array_equal(v1.coordinates.values, v2.coordinates.values)
    # And stays nondeterministic without one.
    v3 = VariantOrbits.create(orbits, method="auto", num_samples=300)
    assert not np.array_equal(v1.coordinates.values, v3.coordinates.values)


def test_VariantOrbits_create_auto_well_conditioned_uses_sigma_points():
    orbits = _covariance_orbits(_well_conditioned_covariances())
    variants = VariantOrbits.create(orbits, method="auto")
    assert len(variants) == len(orbits) * 13


def test_VariantOrbits_create_unknown_method_raises():
    orbits = _covariance_orbits(_well_conditioned_covariances())
    with pytest.raises(ValueError, match="Unknown coordinate covariance sampling"):
        VariantOrbits.create(orbits, method="bogus")


def test_VariantOrbits():

    # Get a sample of real orbits
    orbits = make_real_orbits(10)

    # Create a variant orbits object (expands the covariance matrix)
    # around the mean state
    variant_orbits = VariantOrbits.create(orbits)

    # For these 10 orbits this will select sigma-points so lets
    # check that the number of sigma-points is correct
    assert len(variant_orbits) == len(orbits) * 13

    # Now lets collapse the sigma-points back and see if we can reconstruct
    # the input covairance matrix
    collapsed_orbits = variant_orbits.collapse(orbits)

    # Check that the covariance matrices are close
    np.testing.assert_allclose(
        collapsed_orbits.coordinates.covariance.to_matrix(),
        orbits.coordinates.covariance.to_matrix(),
        rtol=0,
        atol=1e-14,
    )

    # Check that the orbit ids are the same
    np.testing.assert_equal(
        collapsed_orbits.orbit_id.to_numpy(zero_copy_only=False),
        orbits.orbit_id.to_numpy(zero_copy_only=False),
    )


def test_VariantOrbits_collapse_by_object_id():
    """Test that VariantOrbits.collapse_by_object_id correctly collapses variants into mean orbits."""

    # Create variant orbits with multiple objects, each having multiple variants
    variant_orbits = VariantOrbits.from_kwargs(
        orbit_id=["obj1", "obj1", "obj1", "obj2", "obj2", "obj2"],
        object_id=["obj1", "obj1", "obj1", "obj2", "obj2", "obj2"],
        variant_id=["0", "1", "2", "0", "1", "2"],
        physical_parameters=PhysicalParameters.from_kwargs(
            H_v=[15.0, 15.0, 15.0, 17.5, 17.5, 17.5],
            G=[0.15, 0.15, 0.15, 0.25, 0.25, 0.25],
        ),
        coordinates=CartesianCoordinates.from_kwargs(
            x=[1.0, 1.1, 0.9, 2.0, 2.1, 1.9],
            y=[1.0, 1.1, 0.9, 2.0, 2.1, 1.9],
            z=[1.0, 1.1, 0.9, 2.0, 2.1, 1.9],
            vx=[0.1, 0.11, 0.09, 0.2, 0.21, 0.19],
            vy=[0.1, 0.11, 0.09, 0.2, 0.21, 0.19],
            vz=[0.1, 0.11, 0.09, 0.2, 0.21, 0.19],
            time=Timestamp.from_mjd([60000] * 6),
            origin=Origin.from_kwargs(code=["SUN"] * 6),
            frame="ecliptic",
        ),
    )

    # Collapse the variants
    collapsed = variant_orbits.collapse_by_object_id()

    # Check basic properties
    assert len(collapsed) == 2  # Should have one orbit per object
    assert set(collapsed.object_id.to_pylist()) == {"obj1", "obj2"}

    # Check that means are computed correctly for each object
    obj1 = collapsed.select("object_id", "obj1")
    obj2 = collapsed.select("object_id", "obj2")

    # Check means for obj1
    np.testing.assert_allclose(
        obj1.coordinates.values[0],
        np.array([1.0, 1.0, 1.0, 0.1, 0.1, 0.1]),  # Expected mean for obj1
        rtol=1e-14,
    )

    # Check means for obj2
    np.testing.assert_allclose(
        obj2.coordinates.values[0],
        np.array([2.0, 2.0, 2.0, 0.2, 0.2, 0.2]),  # Expected mean for obj2
        rtol=1e-14,
    )

    # Physical parameters should be preserved per object_id
    assert obj1.physical_parameters.H_v[0].as_py() == 15.0
    assert obj1.physical_parameters.G[0].as_py() == 0.15
    assert obj2.physical_parameters.H_v[0].as_py() == 17.5
    assert obj2.physical_parameters.G[0].as_py() == 0.25

    # Check that covariance matrices are computed correctly
    # For obj1, the variance should be approximately 0.00667 for each component
    obj1_cov = obj1.coordinates.covariance.to_matrix()[0]
    # The variance is sum((x - mean)^2) / n where n=3
    # For positions: (1.1 - 1.0)^2 + (0.9 - 1.0)^2 + (1.0 - 1.0)^2 = 0.02
    # So variance = 0.02/3 ≈ 0.00667
    expected_variance_obj1_pos = 0.02 / 3  # Population variance
    expected_variance_obj1_vel = 0.0002 / 3  # Population variance
    np.testing.assert_allclose(
        np.diag(obj1_cov),
        [expected_variance_obj1_pos] * 3 + [expected_variance_obj1_vel] * 3,
        rtol=1e-6,
    )

    # For obj2, the variance should also be approximately 0.00667
    obj2_cov = obj2.coordinates.covariance.to_matrix()[0]
    expected_variance_obj2_pos = (
        0.02 / 3
    )  # (2.1 - 2.0)^2 + (1.9 - 2.0)^2 + (2.0 - 2.0)^2 = 0.02/3
    expected_variance_obj2_vel = (
        0.0002 / 3
    )  # (0.21 - 0.2)^2 + (0.19 - 0.2)^2 + (0.2 - 0.2)^2 = 0.0002/3
    np.testing.assert_allclose(
        np.diag(obj2_cov),
        [expected_variance_obj2_pos] * 3 + [expected_variance_obj2_vel] * 3,
        rtol=1e-6,
    )

    # Test that time and origin are preserved
    assert all(t == 60000 for t in collapsed.coordinates.time.mjd().to_pylist())
    assert all(o == "SUN" for o in collapsed.coordinates.origin.code.to_pylist())
    assert collapsed.coordinates.frame == "ecliptic"

    # Test error cases
    # Test that variants with different times raise an error
    variant_orbits_diff_times = VariantOrbits.from_kwargs(
        orbit_id=["obj1", "obj1"],
        object_id=["obj1", "obj1"],
        variant_id=["0", "1"],
        physical_parameters=PhysicalParameters.from_kwargs(
            H_v=[15.0, 15.0], G=[0.15, 0.15]
        ),
        coordinates=CartesianCoordinates.from_kwargs(
            x=[1.0, 1.1],
            y=[1.0, 1.1],
            z=[1.0, 1.1],
            vx=[0.1, 0.11],
            vy=[0.1, 0.11],
            vz=[0.1, 0.11],
            time=Timestamp.from_mjd([60000, 60001]),  # Different times
            origin=Origin.from_kwargs(code=["SUN", "SUN"]),
            frame="ecliptic",
        ),
    )
    with pytest.raises(AssertionError):
        variant_orbits_diff_times.collapse_by_object_id()

    # Test that variants with different origins raise an error
    variant_orbits_diff_origins = VariantOrbits.from_kwargs(
        orbit_id=["obj1", "obj1"],
        object_id=["obj1", "obj1"],
        variant_id=["0", "1"],
        physical_parameters=PhysicalParameters.from_kwargs(
            H_v=[15.0, 15.0], G=[0.15, 0.15]
        ),
        coordinates=CartesianCoordinates.from_kwargs(
            x=[1.0, 1.1],
            y=[1.0, 1.1],
            z=[1.0, 1.1],
            vx=[0.1, 0.11],
            vy=[0.1, 0.11],
            vz=[0.1, 0.11],
            time=Timestamp.from_mjd([60000, 60000]),
            origin=Origin.from_kwargs(code=["SUN", "EARTH"]),  # Different origins
            frame="ecliptic",
        ),
    )
    with pytest.raises(AssertionError):
        variant_orbits_diff_origins.collapse_by_object_id()


def test_VariantEphemeris_collapse_wraps_ra_residuals_about_nominal():
    """RA covariance uses local angular residuals without changing other semantics."""
    nominal_values = np.array(
        [
            [1.0, 0.0, 2.0, 3.0, 4.0, 5.0],
            [2.0, 359.95, -1.0, 0.0, 0.0, 0.0],
            [5.0, 10.0, 1.0, 2.0, 3.0, 4.0],
            [9.0, 180.0, -2.0, -3.0, -4.0, -5.0],
        ]
    )
    orbit_ids = ["a", "a", "b", "b"]
    object_ids = ["obj-a", "obj-a", "obj-b", "obj-b"]
    days = [60000, 60001, 60000, 60001]
    origins = ["X05", "500", "X05", "500"]
    nominal_time = Timestamp.from_kwargs(days=days, nanos=[0] * 4, scale="utc")
    nominal_coordinates = SphericalCoordinates.from_kwargs(
        rho=nominal_values[:, 0],
        lon=nominal_values[:, 1],
        lat=nominal_values[:, 2],
        vrho=nominal_values[:, 3],
        vlon=nominal_values[:, 4],
        vlat=nominal_values[:, 5],
        time=nominal_time,
        origin=Origin.from_kwargs(code=origins),
        frame="equatorial",
    )
    nominal_aberrated = CartesianCoordinates.from_kwargs(
        x=nominal_values[:, 0],
        y=nominal_values[:, 1],
        z=nominal_values[:, 2],
        vx=nominal_values[:, 3],
        vy=nominal_values[:, 4],
        vz=nominal_values[:, 5],
        time=nominal_time,
        origin=Origin.from_kwargs(code=origins),
        frame="equatorial",
    )
    ephemeris = Ephemeris.from_kwargs(
        orbit_id=orbit_ids,
        object_id=object_ids,
        coordinates=nominal_coordinates,
        aberrated_coordinates=nominal_aberrated,
    )

    groups = {
        ("a", 60000): (
            [
                [3.0, 359.9, 3.0, 4.0, 6.0, 8.0],
                [-3.0, 0.2, 0.0, 1.0, 5.0, 4.0],
            ],
            [0.25, 0.75],
        ),
        ("a", 60001): (
            [
                [3.0, 0.05, 0.0, 1.0, 2.0, 3.0],
                [0.0, 359.75, -4.0, -1.0, -2.0, -3.0],
            ],
            [0.4, 0.6],
        ),
        ("b", 60000): (
            [
                [6.0, 10.3, 3.0, 4.0, 6.0, 8.0],
                [3.0, 9.8, -2.0, 1.0, 2.0, 3.0],
            ],
            [0.2, 0.8],
        ),
        ("b", 60001): (
            [
                [10.0, 180.4, -1.0, -2.0, -3.0, -4.0],
                [7.0, 179.9, -5.0, -6.0, -7.0, -8.0],
            ],
            [0.3, 0.7],
        ),
    }
    # Deliberately interleave objects and observers: collapse is keyed, not positional.
    order = [
        ("b", 60001, 1),
        ("a", 60000, 0),
        ("b", 60000, 1),
        ("a", 60001, 1),
        ("a", 60000, 1),
        ("b", 60001, 0),
        ("a", 60001, 0),
        ("b", 60000, 0),
    ]
    variant_values = np.array(
        [groups[(oid, day)][0][sample] for oid, day, sample in order]
    )
    variant_weights = [groups[(oid, day)][1][sample] for oid, day, sample in order]
    variant_origins = [
        origins[orbit_ids.index(oid) + (day == 60001)] for oid, day, _ in order
    ]
    variant_ephemeris = VariantEphemeris.from_kwargs(
        orbit_id=[oid for oid, _, _ in order],
        object_id=[f"obj-{oid}" for oid, _, _ in order],
        variant_id=[str(sample) for _, _, sample in order],
        weights_cov=variant_weights,
        coordinates=SphericalCoordinates.from_kwargs(
            rho=variant_values[:, 0],
            lon=variant_values[:, 1],
            lat=variant_values[:, 2],
            vrho=variant_values[:, 3],
            vlon=variant_values[:, 4],
            vlat=variant_values[:, 5],
            time=Timestamp.from_kwargs(
                days=[day for _, day, _ in order], nanos=[0] * 8, scale="utc"
            ),
            origin=Origin.from_kwargs(code=variant_origins),
            frame="equatorial",
        ),
        # Use the same numbers as Cartesian coordinates to prove that only
        # spherical longitude receives periodic residual handling.
        aberrated_coordinates=CartesianCoordinates.from_kwargs(
            x=variant_values[:, 0],
            y=variant_values[:, 1],
            z=variant_values[:, 2],
            vx=variant_values[:, 3],
            vy=variant_values[:, 4],
            vz=variant_values[:, 5],
            time=Timestamp.from_kwargs(
                days=[day for _, day, _ in order], nanos=[0] * 8, scale="utc"
            ),
            origin=Origin.from_kwargs(code=variant_origins),
            frame="equatorial",
        ),
    )

    collapsed = variant_ephemeris.collapse(ephemeris)
    np.testing.assert_array_equal(collapsed.coordinates.values, nominal_values)
    np.testing.assert_array_equal(
        collapsed.aberrated_coordinates.values, nominal_values
    )
    assert collapsed.orbit_id.to_pylist() == orbit_ids
    assert collapsed.object_id.to_pylist() == object_ids

    expected_spherical = []
    expected_cartesian = []
    for mean, orbit_id, day in zip(nominal_values, orbit_ids, days):
        samples, weights = groups[(orbit_id, day)]
        residuals = np.asarray(samples) - mean
        raw_residuals = residuals.copy()
        outside = np.abs(residuals[:, 1]) > 180.0
        residuals[outside, 1] = (residuals[outside, 1] + 180.0) % 360.0 - 180.0
        weights = np.asarray(weights)
        expected_spherical.append(
            np.sum(
                weights[:, None, None] * residuals[:, :, None] * residuals[:, None, :],
                axis=0,
            )
        )
        expected_cartesian.append(
            np.sum(
                weights[:, None, None]
                * raw_residuals[:, :, None]
                * raw_residuals[:, None, :],
                axis=0,
            )
        )
    expected_spherical = np.asarray(expected_spherical)
    expected_cartesian = np.asarray(expected_cartesian)
    np.testing.assert_allclose(
        collapsed.coordinates.covariance.to_matrix(),
        expected_spherical,
        rtol=0,
        atol=2e-13,
    )
    np.testing.assert_allclose(
        collapsed.aberrated_coordinates.covariance.to_matrix(),
        expected_cartesian,
        rtol=0,
        atol=2e-13,
    )
    # Both wrap directions and full RA cross terms are exercised.
    assert expected_spherical[0, 1, 2] != 0.0
    assert expected_spherical[1, 1, 2] != 0.0
    np.testing.assert_allclose(
        expected_spherical,
        np.swapaxes(expected_spherical, 1, 2),
        rtol=0,
        atol=1e-15,
    )


def test_VariantEphemeris_collapse_by_object_id_single_epoch():
    """Test that VariantEphemeris.collapse_by_object_id collapses by object_id for a single epoch."""
    variant_ephemeris = VariantEphemeris.from_kwargs(
        orbit_id=["obj1", "obj1", "obj1", "obj2", "obj2", "obj2"],
        object_id=["obj1", "obj1", "obj1", "obj2", "obj2", "obj2"],
        variant_id=["0", "1", "2", "0", "1", "2"],
        predicted_magnitude_v=[20.0, 21.0, 19.0, 18.0, 18.5, 17.5],
        coordinates=SphericalCoordinates.from_kwargs(
            rho=[1.0, 1.1, 0.9, 2.0, 2.1, 1.9],
            lon=[1.0, 1.1, 0.9, 2.0, 2.1, 1.9],
            lat=[1.0, 1.1, 0.9, 2.0, 2.1, 1.9],
            vrho=[0.1, 0.11, 0.09, 0.2, 0.21, 0.19],
            vlon=[0.1, 0.11, 0.09, 0.2, 0.21, 0.19],
            vlat=[0.1, 0.11, 0.09, 0.2, 0.21, 0.19],
            time=Timestamp.from_mjd([60000] * 6),
            origin=Origin.from_kwargs(code=["500"] * 6),
            frame="equatorial",
        ),
    )

    collapsed = variant_ephemeris.collapse_by_object_id()

    assert len(collapsed) == 2
    assert set(collapsed.object_id.to_pylist()) == {"obj1", "obj2"}

    obj1 = collapsed.select("object_id", "obj1")
    obj2 = collapsed.select("object_id", "obj2")

    np.testing.assert_allclose(
        obj1.coordinates.values[0],
        np.array([1.0, 1.0, 1.0, 0.1, 0.1, 0.1]),
        rtol=1e-14,
    )
    np.testing.assert_allclose(
        obj2.coordinates.values[0],
        np.array([2.0, 2.0, 2.0, 0.2, 0.2, 0.2]),
        rtol=1e-14,
    )

    # Mean magnitudes should be propagated.
    assert obj1.predicted_magnitude_v[0].as_py() == pytest.approx(20.0)
    assert obj2.predicted_magnitude_v[0].as_py() == pytest.approx(18.0)

    # Check covariance diagonals (population variance with n=3).
    obj1_cov = obj1.coordinates.covariance.to_matrix()[0]
    expected_variance_pos = 0.02 / 3
    expected_variance_vel = 0.0002 / 3
    np.testing.assert_allclose(
        np.diag(obj1_cov),
        [expected_variance_pos] * 3 + [expected_variance_vel] * 3,
        rtol=1e-6,
    )

    obj2_cov = obj2.coordinates.covariance.to_matrix()[0]
    np.testing.assert_allclose(
        np.diag(obj2_cov),
        [expected_variance_pos] * 3 + [expected_variance_vel] * 3,
        rtol=1e-6,
    )

    # Time, origin, and frame should be preserved.
    assert all(t == 60000 for t in collapsed.coordinates.time.mjd().to_pylist())
    assert all(o == "500" for o in collapsed.coordinates.origin.code.to_pylist())
    assert collapsed.coordinates.frame == "equatorial"


def test_VariantEphemeris_collapse_by_object_id_groups_by_time_and_origin():
    """Collapse should be performed per (object_id, time, origin_code) group."""
    variant_ephemeris = VariantEphemeris.from_kwargs(
        orbit_id=["obj1"] * 6,
        object_id=["obj1"] * 6,
        variant_id=["0", "1", "0", "1", "0", "1"],
        coordinates=SphericalCoordinates.from_kwargs(
            rho=[1.0, 1.2, 10.0, 10.2, 100.0, 100.2],
            lon=[1.0, 1.2, 10.0, 10.2, 100.0, 100.2],
            lat=[1.0, 1.2, 10.0, 10.2, 100.0, 100.2],
            vrho=[0.1, 0.12, 1.0, 1.02, 10.0, 10.02],
            vlon=[0.1, 0.12, 1.0, 1.02, 10.0, 10.02],
            vlat=[0.1, 0.12, 1.0, 1.02, 10.0, 10.02],
            time=Timestamp.from_mjd([60000, 60000, 60001, 60001, 60000, 60000]),
            origin=Origin.from_kwargs(code=["500", "500", "500", "500", "X05", "X05"]),
            frame="equatorial",
        ),
    )

    collapsed = variant_ephemeris.collapse_by_object_id()

    # Keys: (60000, "500"), (60001, "500"), (60000, "X05")
    assert len(collapsed) == 3
    assert set(collapsed.coordinates.origin.code.to_pylist()) == {"500", "X05"}
    assert set(collapsed.coordinates.time.mjd().to_pylist()) == {60000, 60001}

    # Validate one group: mjd=60000, origin=500 -> mean of [1.0, 1.2] => 1.1 etc.
    group = (
        collapsed.select("coordinates.origin.code", "500")
        .select("coordinates.time.days", 60000)
        .select("coordinates.time.nanos", 0)
    )
    assert len(group) == 1
    np.testing.assert_allclose(
        group.coordinates.values[0],
        np.array([1.1, 1.1, 1.1, 0.11, 0.11, 0.11]),
        rtol=0,
        atol=1e-12,
    )


def test_VariantEphemeris_collapse_by_object_id_wraps_longitude():
    """Longitude is circular in degrees; mean should respect wrap-around near 0/360."""
    variant_ephemeris = VariantEphemeris.from_kwargs(
        orbit_id=["obj1", "obj1", "obj1"],
        object_id=["obj1", "obj1", "obj1"],
        variant_id=["0", "1", "2"],
        coordinates=SphericalCoordinates.from_kwargs(
            rho=[1.0, 1.0, 1.0],
            lon=[359.0, 1.0, 0.0],
            lat=[0.0, 0.0, 0.0],
            vrho=[0.0, 0.0, 0.0],
            vlon=[0.0, 0.0, 0.0],
            vlat=[0.0, 0.0, 0.0],
            time=Timestamp.from_mjd([60000] * 3),
            origin=Origin.from_kwargs(code=["500"] * 3),
            frame="equatorial",
        ),
    )

    collapsed = variant_ephemeris.collapse_by_object_id()
    assert len(collapsed) == 1
    lon = collapsed.coordinates.values[0][1]
    assert lon == pytest.approx(0.0, abs=1e-12)
    assert 0.0 <= lon < 360.0


def test_VariantEphemeris_collapse_by_object_id_uses_weights_when_present():
    """UT mean should use `weights` and covariance should use `weights_cov` when provided."""
    variant_ephemeris = VariantEphemeris.from_kwargs(
        orbit_id=["obj1", "obj1"],
        object_id=["obj1", "obj1"],
        variant_id=["0", "1"],
        weights=[0.25, 0.75],
        weights_cov=[0.1, 0.9],
        coordinates=SphericalCoordinates.from_kwargs(
            rho=[0.0, 10.0],
            lon=[10.0, 20.0],
            lat=[0.0, 0.0],
            vrho=[0.0, 0.0],
            vlon=[0.0, 0.0],
            vlat=[0.0, 0.0],
            time=Timestamp.from_mjd([60000.0, 60000.0]),
            origin=Origin.from_kwargs(code=["500", "500"]),
            frame="equatorial",
        ),
    )

    collapsed = variant_ephemeris.collapse_by_object_id(aberration_mode="none")
    assert len(collapsed) == 1
    # Mean rho = 0*0.25 + 10*0.75 = 7.5
    assert collapsed.coordinates.values[0][0] == pytest.approx(7.5, abs=1e-12)
    # Longitude mean uses a circular weighted mean.
    lon = np.deg2rad(np.array([10.0, 20.0]))
    w = np.array([0.25, 0.75])
    lon_mean = (
        np.degrees(np.arctan2(np.sum(w * np.sin(lon)), np.sum(w * np.cos(lon)))) + 360.0
    ) % 360.0
    assert collapsed.coordinates.values[0][1] == pytest.approx(lon_mean, abs=1e-12)

    cov = collapsed.coordinates.covariance.to_matrix()[0]
    # Only rho varies; expected var(rho) = sum(w_cov*(x-mean)^2)
    # mean_rho = 7.5, residuals = [-7.5, 2.5]
    expected = 0.1 * (-7.5) ** 2 + 0.9 * (2.5) ** 2
    assert cov[0, 0] == pytest.approx(expected, abs=1e-12)


def test_VariantEphemeris_collapse_sigma_points_orbit_major_matches_generic():
    """Fast sigma-point collapse should match generic collapse (up to ordering)."""
    rng = np.random.default_rng(0)
    n_orbits = 3
    n_variants = 13
    n_times = 5

    orbit_ids = np.array([f"obj{i}" for i in range(n_orbits)], dtype=object)
    base_orbit_ids = np.repeat(orbit_ids, n_variants)  # (O*K,)

    variant_id_base = np.tile(
        np.arange(n_variants, dtype=np.int64).astype(str), n_orbits
    ).astype(
        object
    )  # (O*K,)

    weights_base = rng.random((n_orbits, n_variants))
    weights_base /= np.sum(weights_base, axis=1, keepdims=True)
    weights_cov_base = rng.random((n_orbits, n_variants))
    weights_cov_base /= np.sum(weights_cov_base, axis=1, keepdims=True)

    # Shared time+origin grid for one base variant (length n_times), repeated for all base variants.
    times = Timestamp.from_mjd(
        np.linspace(60000.0, 60000.1, n_times, dtype=np.float64), scale="tdb"
    )
    origin_codes = np.array(["500", "X05", "500", "X05", "500"][:n_times], dtype=object)
    time_rep_mjd = np.tile(
        times.mjd().to_numpy(zero_copy_only=False), n_orbits * n_variants
    )
    origin_rep = np.tile(origin_codes, n_orbits * n_variants)

    total = n_orbits * n_variants * n_times
    orbit_id_rows = np.repeat(base_orbit_ids, n_times)
    object_id_rows = orbit_id_rows
    variant_id_rows = np.repeat(variant_id_base, n_times)
    weights_rows = np.repeat(weights_base.reshape(-1), n_times)
    weights_cov_rows = np.repeat(weights_cov_base.reshape(-1), n_times)

    # Synthetic spherical values (deg for lon/lat); ensure wrap-around cases for longitude.
    rho = rng.normal(loc=1.0, scale=0.1, size=total)
    lon = rng.uniform(low=0.0, high=360.0, size=total)
    lon[::7] = 359.5
    lon[1::7] = 0.5
    lat = rng.normal(loc=0.0, scale=1.0, size=total)
    vrho = rng.normal(loc=0.0, scale=0.01, size=total)
    vlon = rng.normal(loc=0.0, scale=0.01, size=total)
    vlat = rng.normal(loc=0.0, scale=0.01, size=total)

    variant_ephemeris = VariantEphemeris.from_kwargs(
        orbit_id=orbit_id_rows,
        object_id=object_id_rows,
        variant_id=variant_id_rows,
        weights=weights_rows,
        weights_cov=weights_cov_rows,
        coordinates=SphericalCoordinates.from_kwargs(
            rho=rho,
            lon=lon,
            lat=lat,
            vrho=vrho,
            vlon=vlon,
            vlat=vlat,
            time=Timestamp.from_mjd(time_rep_mjd, scale="tdb"),
            origin=Origin.from_kwargs(code=origin_rep),
            frame="equatorial",
        ),
    )

    fast = variant_ephemeris.collapse_sigma_points_orbit_major(
        n_times=n_times, n_variants=n_variants
    )
    slow = variant_ephemeris.collapse_by_object_id(aberration_mode="none")

    # Compare after sorting to common order.
    sort_keys = [
        "object_id",
        "coordinates.time.days",
        "coordinates.time.nanos",
        "coordinates.origin.code",
    ]
    fast_s = fast.sort_by(sort_keys)
    slow_s = slow.sort_by(sort_keys)

    np.testing.assert_allclose(
        np.asarray(fast_s.coordinates.values, dtype=np.float64),
        np.asarray(slow_s.coordinates.values, dtype=np.float64),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        fast_s.coordinates.covariance.to_matrix().astype(np.float64, copy=False),
        slow_s.coordinates.covariance.to_matrix().astype(np.float64, copy=False),
        rtol=0,
        atol=1e-12,
    )


def test_VariantEphemeris_collapse_by_object_id_aberration_mode_none_leaves_nulls():
    variant_ephemeris = VariantEphemeris.from_kwargs(
        orbit_id=["obj1", "obj1"],
        object_id=["obj1", "obj1"],
        variant_id=["0", "1"],
        weights=[0.5, 0.5],
        weights_cov=[0.5, 0.5],
        coordinates=SphericalCoordinates.from_kwargs(
            rho=[1.0, 1.1],
            lon=[1.0, 1.1],
            lat=[1.0, 1.1],
            vrho=[0.1, 0.11],
            vlon=[0.1, 0.11],
            vlat=[0.1, 0.11],
            time=Timestamp.from_mjd([60000] * 2),
            origin=Origin.from_kwargs(code=["500"] * 2),
            frame="equatorial",
        ),
    )
    collapsed = variant_ephemeris.collapse_by_object_id(aberration_mode="none")
    assert len(collapsed) == 1
    assert pc.all(pc.is_null(collapsed.aberrated_coordinates.x)).as_py()
    assert pc.all(pc.is_null(collapsed.light_time)).as_py()


def test_VariantEphemeris_collapse_by_object_id_partial_aberrated_raises():
    """Aberrated coordinates are ignored/dropped and regenerated after collapse."""
    variant_ephemeris = VariantEphemeris.from_kwargs(
        orbit_id=["obj1", "obj1"],
        object_id=["obj1", "obj1"],
        variant_id=["0", "1"],
        coordinates=SphericalCoordinates.from_kwargs(
            rho=[1.0, 1.1],
            lon=[1.0, 1.1],
            lat=[1.0, 1.1],
            vrho=[0.1, 0.11],
            vlon=[0.1, 0.11],
            vlat=[0.1, 0.11],
            time=Timestamp.from_mjd([60000] * 2),
            origin=Origin.from_kwargs(code=["500"] * 2),
            frame="equatorial",
        ),
        aberrated_coordinates=CartesianCoordinates.from_kwargs(
            x=[1.0, None],
            y=[1.0, None],
            z=[1.0, None],
            vx=[0.1, None],
            vy=[0.1, None],
            vz=[0.1, None],
            time=Timestamp.from_mjd([60000] * 2),
            origin=Origin.from_kwargs(code=["SUN"] * 2),
            frame="ecliptic",
        ),
    )

    collapsed = variant_ephemeris.collapse_by_object_id()
    assert len(collapsed) == 1
    assert not pc.all(pc.is_null(collapsed.aberrated_coordinates.x)).as_py()
    assert not pc.all(pc.is_null(collapsed.light_time)).as_py()


def test_VariantEphemeris_collapse_by_object_id_aberrated_times_can_vary():
    """Collapsed aberrated emission times should be consistent with light_time."""
    variant_ephemeris = VariantEphemeris.from_kwargs(
        orbit_id=["obj1", "obj1", "obj1"],
        object_id=["obj1", "obj1", "obj1"],
        variant_id=["0", "1", "2"],
        coordinates=SphericalCoordinates.from_kwargs(
            rho=[1.0, 1.1, 0.9],
            lon=[1.0, 1.1, 0.9],
            lat=[1.0, 1.1, 0.9],
            vrho=[0.1, 0.11, 0.09],
            vlon=[0.1, 0.11, 0.09],
            vlat=[0.1, 0.11, 0.09],
            time=Timestamp.from_mjd([60000.0] * 3, scale="utc"),
            origin=Origin.from_kwargs(code=["500"] * 3),
            frame="equatorial",
        ),
    )

    collapsed = variant_ephemeris.collapse_by_object_id()
    assert len(collapsed) == 1

    coords_tdb = collapsed.coordinates.time.rescale("tdb")
    aberr_tdb = collapsed.aberrated_coordinates.time.rescale("tdb")
    delta_days, delta_nanos = coords_tdb.difference(aberr_tdb)
    fractional_days = pc.divide(delta_nanos, 86400 * 1e9)
    delta = pc.add(delta_days, fractional_days).to_numpy(zero_copy_only=False)
    lt = collapsed.light_time.to_numpy(zero_copy_only=False)
    np.testing.assert_allclose(delta, lt, atol=1e-6)
