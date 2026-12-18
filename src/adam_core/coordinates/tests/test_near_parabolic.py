"""Cometary state and covariance conversions through the parabolic limit."""

import numpy as np
import pytest

from ...time import Timestamp
from ..cometary import CometaryCoordinates
from ..covariances import CoordinateCovariances
from ..origin import Origin
from ..transform import cartesian_to_cometary, cometary_to_cartesian

_ECCENTRICITIES = [1.0 - 1e-10, 1.0, 1.0 + 1e-10]
_ANOMALIES = [-np.pi / 2, 0.0, np.pi / 2]


def _reference_state(
    e: float, nu: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    q = 1.1
    tp = 60_000.0
    mu = Origin.from_kwargs(code=["SUN"]).mu()
    p = q * (1.0 + e)

    # Integrate dt/dnu = r^2 / h directly. This works on either side of
    # perihelion without a Kepler solver or a finite semimajor axis.
    nodes, weights = np.polynomial.legendre.leggauss(24)
    radii = p / (1.0 + e * np.cos((nodes + 1.0) * nu / 2.0))
    dt = nu / 2.0 * np.dot(weights, radii**2) / np.sqrt(mu[0] * p)
    epochs = np.array([tp + dt])

    # With all three angles at 90 degrees, the perifocal axes P and Q
    # point along +z and -y respectively.
    elements = np.array([[q, e, 90.0, 90.0, 90.0, tp]])
    s, c = np.sin(nu), np.cos(nu)
    r = p / (1.0 + e * c)
    v = np.sqrt(mu[0] / p)
    state = np.array([[0.0, -r * s, r * c, 0.0, -v * (e + c), -v * s]])
    return elements, state, epochs, mu


@pytest.mark.parametrize("e", _ECCENTRICITIES)
@pytest.mark.parametrize("nu", _ANOMALIES)
def test_near_parabolic_cometary_to_cartesian(e: float, nu: float) -> None:
    elements, state, epochs, mu = _reference_state(e, nu)
    cart = cometary_to_cartesian(elements, epochs, mu)
    np.testing.assert_allclose(cart[:, :3], state[:, :3], rtol=0, atol=2e-12)
    np.testing.assert_allclose(cart[:, 3:], state[:, 3:], rtol=0, atol=5e-14)


@pytest.mark.parametrize("e", _ECCENTRICITIES)
@pytest.mark.parametrize("nu", _ANOMALIES)
def test_near_parabolic_cartesian_to_cometary(e: float, nu: float) -> None:
    # Supply the independent state so forward and inverse errors cannot cancel.
    elements, state, epochs, mu = _reference_state(e, nu)
    back = cartesian_to_cometary(state, epochs, mu)
    np.testing.assert_allclose(back[:, :2], elements[:, :2], rtol=0, atol=2e-12)
    np.testing.assert_allclose(back[:, 2:5], elements[:, 2:5], rtol=0, atol=2e-10)
    np.testing.assert_allclose(back[:, 5], elements[:, 5], rtol=0, atol=2e-9)


def test_near_parabolic_mixed_batch() -> None:
    # Batches of 64 rows or more take a separate inverse path on macOS.
    cases = [
        _reference_state(0.6, 0.5),
        _reference_state(1.0 - 1e-10, -np.pi / 2),
        _reference_state(1.0, 0.0),
        _reference_state(1.0 + 1e-10, np.pi / 2),
    ]
    elements, states, epochs, mu = (np.concatenate(rows * 16) for rows in zip(*cases))
    back = cartesian_to_cometary(states, epochs, mu)
    np.testing.assert_allclose(back, elements, rtol=0, atol=2e-9)


@pytest.mark.parametrize("e", _ECCENTRICITIES)
@pytest.mark.parametrize("dt", [-64.0, 0.0, 64.0])
def test_near_parabolic_jacobian_and_covariance(e: float, dt: float) -> None:
    tp = 60_000.0
    epoch = tp + dt
    origin = Origin.from_kwargs(code=["SUN"] * 2)

    # The three non-gravitational parameters are unchanged by this transform.
    # Their cross-covariances transform as J @ cross. Two rows with different
    # correlations expose all six signed Jacobian columns through the public API.
    sigma = np.array([1e-7, 2e-7, 3e-6, 1e-5, 2e-5, 1e-5, 1e-12, 1e-12, 1e-12])
    corr = np.tile(np.eye(9), (2, 1, 1))
    corr[0, :3, 6:] = corr[1, 3:6, 6:] = 0.5 * np.eye(3)
    corr[:, 6:, :6] = corr[:, :6, 6:].transpose(0, 2, 1)
    cov = corr * np.outer(sigma, sigma)
    comet = CometaryCoordinates.from_kwargs(
        q=[1.1] * 2,
        e=[e] * 2,
        i=[43.0] * 2,
        raan=[113.0] * 2,
        ap=[62.0] * 2,
        tp=[tp] * 2,
        time=Timestamp.from_mjd([epoch] * 2, scale="tdb"),
        origin=origin,
        frame="ecliptic",
        covariance=CoordinateCovariances.from_matrix(cov),
    )
    cart = comet.to_cartesian()
    plain = cometary_to_cartesian(comet.values, comet.time.to_numpy(), origin.mu())
    assert np.isfinite(cart.values).all()
    np.testing.assert_allclose(cart.values, plain, rtol=0, atol=2e-13)
    propagated = cart.covariance.to_full_matrix()
    jac = np.hstack(propagated[:, :6, 6:]) / (0.5 * sigma[6] * sigma[:6])
    assert np.isfinite(propagated).all()

    # Centered differences at fixed epoch, including perturbations across e=1.
    elements = comet.values[0]
    steps = np.diag([1e-6, 1e-6, 1e-4, 1e-4, 1e-4, 1e-3])
    plus, minus = elements + steps, elements - steps
    states = cometary_to_cartesian(
        np.vstack((plus, minus)), np.full(12, epoch), np.full(12, origin.mu()[0])
    )
    numeric = (states[:6] - states[6:]).T / np.diag(plus - minus)
    np.testing.assert_allclose(jac, numeric, rtol=1e-7, atol=1e-9)

    expected = numeric @ cov[:, :6, :6] @ numeric.T
    scales = np.sqrt(np.diag(expected[0]))
    error = (propagated[:, :6, :6] - expected) / np.outer(scales, scales)
    np.testing.assert_allclose(error, 0.0, atol=1e-7)

    back = cart.to_cometary()
    np.testing.assert_allclose(back.values, comet.values, rtol=0, atol=2e-9)
    recovered = back.covariance.to_full_matrix() / np.outer(sigma, sigma)
    np.testing.assert_allclose(recovered, corr, rtol=0, atol=1e-8)


@pytest.mark.parametrize(
    "e, raan, ap",
    [(np.nextafter(0.95, 1.0), 45.0, 40.0), (np.nextafter(1.05, 1.0), 30.0, 265.0)],
)
def test_near_parabolic_perihelion_at_solver_boundary(
    e: float, raan: float, ap: float
) -> None:
    # Roundoff in the rotated state can put the recovered eccentricity just
    # outside the forward solver's cutoff. Include the macOS batch path.
    elements = np.tile([1.0, e, 30.0, raan, ap, 60_000.0], (64, 1))
    epochs = elements[:, 5].copy()
    mu = np.full(64, 0.0002959122082855911)
    state = cometary_to_cartesian(elements, epochs, mu)
    back = cartesian_to_cometary(state, epochs, mu)
    np.testing.assert_allclose(back[:, 5], epochs, rtol=0, atol=2e-9)
    restored = cometary_to_cartesian(back, epochs, mu)
    np.testing.assert_allclose(restored[:, :3], state[:, :3], rtol=0, atol=2e-12)
    np.testing.assert_allclose(restored[:, 3:], state[:, 3:], rtol=0, atol=5e-14)
