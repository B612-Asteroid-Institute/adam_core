from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DynamicsNumericalError(RuntimeError):
    """
    Raised when a dynamics computation produces numerically invalid output.
    """

    stage: str
    reason: str
    context: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Exception pickling reconstructs the instance from .args, which would
        # otherwise be empty when this dataclass is constructed with keywords.
        super().__init__(self.stage, self.reason, self.context)

    def __str__(self) -> str:
        details = ", ".join(f"{k}={v!r}" for k, v in sorted(self.context.items()))
        if details:
            return f"DynamicsNumericalError(stage={self.stage!r}, reason={self.reason!r}, {details})"
        return f"DynamicsNumericalError(stage={self.stage!r}, reason={self.reason!r})"
