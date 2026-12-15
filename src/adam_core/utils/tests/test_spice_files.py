from __future__ import annotations

import numpy as np
import pytest

from adam_core.spice import spk_coverage, write_spk_type9


def _states(epochs: np.ndarray, offset: float = 0.0) -> np.ndarray:
    return np.column_stack(
        [
            epochs + offset,
            epochs * 2.0,
            epochs * -0.5,
            np.full_like(epochs, 1.0),
            np.full_like(epochs, 2.0),
            np.full_like(epochs, -0.5),
        ]
    )


def test_public_type9_writer_and_per_file_coverage(tmp_path):
    path = tmp_path / "type9.bsp"
    epochs = np.array([-20.0, 0.0, 20.0], dtype=np.float64)
    write_spk_type9(
        path,
        target=-95,
        center=0,
        frame="J2000",
        segment_id="TESS_TEST",
        degree=1,
        states=_states(epochs),
        epochs_et=epochs,
    )

    assert spk_coverage(path, -95) == [(-20.0, 20.0)]
    assert spk_coverage(path, -170) == []
    assert not (tmp_path / "type9.bsp.tmp").exists()


def test_public_type9_writer_rejects_invalid_inputs(tmp_path):
    path = tmp_path / "invalid.bsp"
    epochs = np.array([0.0, 1.0], dtype=np.float64)

    with pytest.raises(ValueError, match="shape"):
        write_spk_type9(
            path,
            target=-95,
            center=0,
            frame="J2000",
            segment_id="BAD",
            degree=1,
            states=np.zeros((2, 5)),
            epochs_et=epochs,
        )
    with pytest.raises(ValueError, match="finite"):
        write_spk_type9(
            path,
            target=-95,
            center=0,
            frame="J2000",
            segment_id="BAD",
            degree=1,
            states=_states(epochs),
            epochs_et=np.array([0.0, np.nan]),
        )
    assert not path.exists()
