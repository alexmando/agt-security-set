"""Common output contract for cover algorithms."""
from dataclasses import dataclass, field
import json
from typing import Any


@dataclass
class Result:
    """One solver run.

    S contains original node labels. iterations counts updates (>= 0).
    elapsed_time is wall-clock time in seconds (>= 0).
    potential_trace is empty when there is no potential to track.
    is_pne is None unless a pure equilibrium check was performed.
    metadata stores run-specific data such as seed, method and repair status.
    """
    S: set[Any]
    iterations: int
    elapsed_time: float
    potential_trace: list[float] = field(default_factory=list)
    is_pne: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """CSV row with deterministic JSON cells. Exotic labels use repr for display."""
        return dict(S=json.dumps(sorted(self.S, key=repr), default=repr),
                    iterations=self.iterations, elapsed_time=self.elapsed_time,
                    potential_trace=json.dumps(self.potential_trace),
                    is_pne=self.is_pne,
                    metadata=json.dumps(self.metadata, default=repr))
