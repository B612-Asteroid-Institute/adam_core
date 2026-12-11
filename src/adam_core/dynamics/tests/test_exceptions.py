import pickle

import pytest

from adam_core.dynamics.exceptions import DynamicsNumericalError


@pytest.mark.parametrize("context", [{}, {"output_row": 6000, "observer_index": 6000}])
def test_dynamics_numerical_error_pickle_roundtrip(context: dict[str, int]) -> None:
    original = DynamicsNumericalError(
        stage="ephemeris",
        reason="non_finite_light_time",
        context=context,
    )

    restored = pickle.loads(pickle.dumps(original))

    assert type(restored) is DynamicsNumericalError
    assert restored.stage == original.stage
    assert restored.reason == original.reason
    assert restored.context == original.context
    assert str(restored) == str(original)
