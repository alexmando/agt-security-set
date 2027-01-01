"""Part 3: vendor assignment instances and exact matching solvers."""
from .instance import (
    UTILITY_KINDS,
    MatchingResult,
    VendorInstance,
    compute_utilities,
    generate_instance,
)
from .solvers import (
    solve_hungarian,
    solve_ilp_matching,
    solve_infinite_capacity,
    solve_min_cost_flow,
)

__all__ = [
    "UTILITY_KINDS",
    "VendorInstance",
    "MatchingResult",
    "generate_instance",
    "compute_utilities",
    "solve_infinite_capacity",
    "solve_hungarian",
    "solve_min_cost_flow",
    "solve_ilp_matching",
]
