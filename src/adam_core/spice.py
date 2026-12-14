"""Public Rust-backed SPICE file utilities.

These helpers intentionally keep SPK serialization and inspection on adam-core's
Rust path. They do not load kernels into the process-global state; lifecycle
registration remains in :mod:`adam_core.utils.spice`.
"""

from __future__ import annotations

from os import PathLike
from typing import Literal

import numpy as np
import numpy.typing as npt

from ._rust import naif_spk_open, naif_spk_writer

SpkFrame = Literal["J2000", "ECLIPJ2000"]
_FRAME_IDS: dict[SpkFrame, int] = {"J2000": 1, "ECLIPJ2000": 17}


def _checked_naif_id(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer NAIF ID")
    if not -(2**31) <= value < 2**31:
        raise ValueError(f"{name} must fit in a signed 32-bit integer")
    return value


def write_spk_type9(
    path: str | PathLike[str],
    *,
    target: int,
    center: int,
    frame: SpkFrame,
    segment_id: str,
    degree: int,
    states: npt.ArrayLike,
    epochs_et: npt.ArrayLike,
    internal_filename: str = "adam-core",
) -> None:
    """Write one Type-9 SPK segment with the pure-Rust atomic writer.

    ``states`` are kilometres and kilometres/second. ``epochs_et`` are TDB
    seconds past J2000. The segment frame is written explicitly into the DAF
    summary; callers must not pre-rotate data without changing ``frame``.
    """
    target = _checked_naif_id(target, "target")
    center = _checked_naif_id(center, "center")
    if frame not in _FRAME_IDS:
        raise ValueError("frame must be 'J2000' or 'ECLIPJ2000'")
    if not segment_id:
        raise ValueError("segment_id must not be empty")

    state_array = np.ascontiguousarray(states, dtype=np.float64)
    epoch_array = np.ascontiguousarray(epochs_et, dtype=np.float64)
    if state_array.ndim != 2 or state_array.shape[1] != 6:
        raise ValueError("states must have shape (N, 6)")
    if epoch_array.ndim != 1 or len(epoch_array) != len(state_array):
        raise ValueError("epochs_et must have shape (N,) matching states")
    if len(epoch_array) == 0:
        raise ValueError("epochs_et must not be empty")
    if not np.all(np.isfinite(state_array)) or not np.all(np.isfinite(epoch_array)):
        raise ValueError("states and epochs_et must be finite")

    writer = naif_spk_writer(internal_filename)
    writer.add_type9(
        target,
        center,
        _FRAME_IDS[frame],
        float(epoch_array[0]),
        float(epoch_array[-1]),
        segment_id,
        degree,
        state_array,
        epoch_array,
    )
    writer.write(str(path))


def spk_coverage(path: str | PathLike[str], target: int) -> list[tuple[float, float]]:
    """Return merged ET coverage intervals for ``target`` in one SPK file.

    The result contains TDB seconds past J2000. An absent target produces an
    empty list; malformed or unsupported files fail loudly.
    """
    target = _checked_naif_id(target, "target")
    return [
        (float(start), float(end))
        for start, end in naif_spk_open(str(path)).coverage(target)
    ]
