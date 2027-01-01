"""Vendor assignment problem instances and utility functions (KAN-39)."""
from collections.abc import Iterable
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

UTILITY_KINDS = ("linear", "quasilinear", "multiplicative")

__all__ = [
    "UTILITY_KINDS",
    "VendorInstance",
    "MatchingResult",
    "generate_instance",
    "compute_utilities",
]


@dataclass
class VendorInstance:
    """Input instance for the minimal-security-set vendor assignment problem.

    players preserves the original graph node labels in index order 0..|S|-1.
    budgets has length |S|; prices, security_levels and capacities have length K.
    """

    players: list[Any]
    budgets: np.ndarray
    prices: np.ndarray
    security_levels: np.ndarray
    capacities: np.ndarray

    def __post_init__(self) -> None:
        self.players = list(self.players)
        if len(set(self.players)) != len(self.players):
            raise ValueError("players must not contain duplicates")

        self.budgets = np.asarray(self.budgets, dtype=float)
        self.prices = np.asarray(self.prices, dtype=float)
        self.security_levels = np.asarray(self.security_levels, dtype=float)
        self.capacities = np.asarray(self.capacities, dtype=int)

        if self.budgets.ndim != 1 or len(self.budgets) != len(self.players):
            raise ValueError("budgets must be a 1D array with one entry per player")
        if not (
            self.prices.ndim == self.security_levels.ndim == self.capacities.ndim == 1
            and len(self.prices) == len(self.security_levels) == len(self.capacities)
        ):
            raise ValueError(
                "prices, security_levels and capacities must be 1D arrays of equal length"
            )

        if not np.all(np.isfinite(self.budgets)) or np.any(self.budgets <= 0):
            raise ValueError("budgets must be finite and strictly positive")
        if not np.all(np.isfinite(self.prices)) or np.any(self.prices <= 0):
            raise ValueError("prices must be finite and strictly positive")
        if not np.all(np.isfinite(self.security_levels)) or np.any(self.security_levels <= 0):
            raise ValueError("security_levels must be finite and strictly positive")
        if np.any(self.capacities < 0):
            raise ValueError("capacities must be nonnegative integers")

    @property
    def num_players(self) -> int:
        return len(self.players)

    @property
    def num_vendors(self) -> int:
        return len(self.prices)

    @property
    def capacity_ratio(self) -> float:
        """Demand-to-capacity ratio |S| / sum(cap_k)."""
        total_capacity = int(np.sum(self.capacities))
        if total_capacity == 0:
            return 0.0 if len(self.players) == 0 else float("inf")
        return len(self.players) / total_capacity


@dataclass
class MatchingResult:
    """Common output contract for all Part 3 vendor-matching solvers."""

    assignment: dict[Any, int | None]
    welfare: float
    matched_count: int
    avg_security: float
    elapsed_time: float
    metadata: dict[str, Any] = field(default_factory=dict)


def _validate_range(name: str, bounds: tuple[int, int], min_low: int) -> None:
    low, high = bounds
    if low < min_low or low > high:
        raise ValueError(
            f"{name} must satisfy {min_low} <= low <= high, got ({low}, {high})"
        )


def generate_instance(
    players: Iterable[Any] | int,
    num_vendors: int,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    budget_range: tuple[int, int] = (1, 100),
    price_range: tuple[int, int] = (1, 100),
    security_range: tuple[int, int] = (1, 10),
    capacity_range: tuple[int, int] = (1, 5),
) -> VendorInstance:
    """Generate a reproducible VendorInstance using an explicit NumPy Generator."""
    if rng is not None and seed is not None:
        raise ValueError("Pass either rng or seed, not both")
    if num_vendors < 0:
        raise ValueError("num_vendors must be nonnegative")

    _validate_range("budget_range", budget_range, min_low=1)
    _validate_range("price_range", price_range, min_low=1)
    _validate_range("security_range", security_range, min_low=1)
    _validate_range("capacity_range", capacity_range, min_low=0)

    if isinstance(players, int):
        if players < 0:
            raise ValueError("players count must be nonnegative")
        player_list: list[Any] = list(range(players))
    elif isinstance(players, (set, frozenset)):
        player_list = sorted(players, key=repr)
    else:
        player_list = list(players)

    gen = rng if rng is not None else np.random.default_rng(seed)
    n = len(player_list)
    k = num_vendors

    budgets = gen.integers(budget_range[0], budget_range[1] + 1, size=n)
    prices = gen.integers(price_range[0], price_range[1] + 1, size=k)
    security_levels = gen.integers(security_range[0], security_range[1] + 1, size=k)
    capacities = gen.integers(capacity_range[0], capacity_range[1] + 1, size=k)

    return VendorInstance(
        players=player_list,
        budgets=budgets,
        prices=prices,
        security_levels=security_levels,
        capacities=capacities,
    )


def compute_utilities(
    instance: VendorInstance,
    kind: str = "linear",
    lam: float = 0.5,
    theta: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the (|S|, K) utility matrix U and compatibility mask (p_k <= b_i).

    Incompatible pairs are masked to 0.0 in U; solvers must always check the
    returned boolean compatibility mask.
    """
    if kind not in UTILITY_KINDS:
        raise ValueError(f"Unknown utility kind {kind!r}; expected one of {UTILITY_KINDS}")
    if not math.isfinite(lam) or not (0.0 <= lam <= 1.0):
        raise ValueError("lam must be finite and in [0, 1]")
    if not math.isfinite(theta) or theta < 0.0:
        raise ValueError("theta must be finite and nonnegative")

    n, k = instance.num_players, instance.num_vendors
    if n == 0 or k == 0:
        return np.empty((n, k), dtype=float), np.empty((n, k), dtype=bool)

    b = instance.budgets[:, None]
    p = instance.prices[None, :]
    q = instance.security_levels[None, :]
    compatible = p <= b

    if kind == "linear":
        raw = lam * (q / 10.0) + (1.0 - lam) * (1.0 - p / b)
    elif kind == "quasilinear":
        raw = theta * q - (p / b)
    else:
        raw = (q / 10.0) * (1.0 - p / b)

    utilities = np.where(compatible, raw, 0.0)
    return utilities, compatible
