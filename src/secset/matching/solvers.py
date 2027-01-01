from .instance import MatchingResult, VendorInstance
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
import networkx as nx
import pulp

from typing import Any

import time
import numpy as np

def solve_infinite_capacity(instance: VendorInstance, utilities: np.ndarray, compatible: np.ndarray) -> MatchingResult:
    start = time.perf_counter()
    if not _validate_inputs(instance, utilities, compatible):
        raise ValueError("Wrong inputs")

    assignment: dict[Any, int | None] = {}

    for i, player in enumerate(instance.players):
        best_vendor = None
        best_utilities = 0.0
        for vendor in range(instance.num_vendors):
            if compatible[i, vendor] and utilities[i, vendor] > best_utilities:
                best_vendor = vendor
                best_utilities = float(utilities[i, vendor])
        
        assignment[player] = best_vendor

    elapsed = time.perf_counter() - start
    metadata = {
        "solver": "infinite_capacity",
        "is_equilibrium": True,
        "capacity_ratio": instance.capacity_ratio
    }

    return _build_result(instance, utilities, assignment, elapsed, metadata)

def solve_hungarian(instance: VendorInstance, utilities: np.ndarray, compatible: np.ndarray) -> MatchingResult:
    """Solve Case 2 (limited capacities) via the Hungarian algorithm.

    Expands each vendor k into cap_k unit-capacity slots and appends |S| dummy
    unmatched columns with utility 0.0. Incompatible pairs receive a large
    negative penalty (-M). Unlike naively setting incompatible cells to 0.0
    (which breaks when compatible utilities can be negative, as in the
    quasilinear utility), dummy columns guarantee that no player is ever forced
    into an incompatible or negative-utility match.
    """

    start = time.perf_counter()
    if not _validate_inputs(instance, utilities, compatible):
        raise ValueError("Wrong inputs")

    metadata = {
        "solver": "hungarian",
        "total_slots": 0,
        "capacity_ratio": instance.capacity_ratio
    }
    n = instance.num_players

    if n == 0:
        return _build_result(instance, utilities, {}, time.perf_counter()-start, metadata)

    slot_to_vendor: list[int] = []
    for vendor in range(instance.num_vendors):
        for _ in range(int(instance.capacities[vendor])):
            slot_to_vendor.append(vendor)

    total_slots = len(slot_to_vendor)
    metadata["total_slots"] = total_slots
    assignment: dict[Any, int | None] = {}

    score = np.zeros((n, total_slots + n), dtype=float)
    min_u = float(np.min(utilities)) if utilities.size > 0 else 0.0
    penality = min(0.0, min_u) - 1e6

    for s, vendor in enumerate(slot_to_vendor):
        for i in range(n):
            if compatible[i, vendor]:
                score[i, s] = float(utilities[i, vendor])
            else:
                score[i,s] = penality

    row_ind, col_ind = linear_sum_assignment(-score)
    for i, col in zip(row_ind, col_ind):
        player = instance.players[i]
        assignment[player] = slot_to_vendor[col] if col < total_slots else None

    return _build_result(instance, utilities, assignment, time.perf_counter() - start, metadata)

def solve_min_cost_flow(instance: VendorInstance, utilities: np.ndarray, compatible: np.ndarray, scale=10**6) -> MatchingResult:
    
    start = time.perf_counter()
    if not (_validate_inputs(instance, utilities, compatible) and scale > 0):
        raise ValueError("Wrong inputs")

    n = instance.num_players
    metadata = {
        "solver": "min_cost_flow",
        "scale": scale,
        "capacity_ratio": instance.capacity_ratio
    }

    if n == 0:
        return _build_result(instance, utilities, {}, time.perf_counter()-start, metadata)

    G = _build_flow_graph(instance, utilities, compatible, scale)
    flow = nx.min_cost_flow(G)

    assignment: dict[Any, int | None] = {}
    for i, player in enumerate(instance.players):
        assigned_vendor: int | None = None
        for target, amount in flow[("p",i)].items():
            if amount > 0:
                assigned_vendor = target[1]
                break
        assignment[player] = assigned_vendor

    return _build_result(instance, utilities, assignment, time.perf_counter() - start, metadata)

def solve_ilp_matching(instance: VendorInstance, utilities: np.ndarray, compatible: np.ndarray, continuous=False) -> MatchingResult:
    start = time.perf_counter()
    if not (_validate_inputs(instance, utilities, compatible)):
        raise ValueError("Wrong inputs")

    metadata = {
        "solver": "lp_relaxation" if continuous else "ilp",
        "continuous": continuous,
        "status": "Optimal",
        "is_integral": True,
        "capacity_ratio": instance.capacity_ratio
    }

    pairs = [
        (i, k)
        for i in range(instance.num_players)
        for k in range(instance.num_vendors)
        if compatible[i, k]
    ]

    if instance.num_players == 0 or not pairs:
        return _build_result(
            instance,
            utilities,
            {p: None for p in instance.players},
            time.perf_counter() - start,
            metadata,
        )

    available = pulp.listSolvers(onlyAvailable=True)
    values: dict[tuple[int, int], float] | None = None
    status = "Optimal"
    backend = "scipy_highs"

    if available:
        try:
            cat = pulp.LpContinuous if continuous else pulp.LpBinary
            prob = pulp.LpProblem("vendor_matching", pulp.LpMaximize)
            add_var = getattr(prob, "add_variable", None)
            if callable(add_var):
                x = {(i, k): add_var(f"x_{i}_{k}", 0, 1, cat=cat) for i, k in pairs}
            else:
                x = {(i, k): pulp.LpVariable(f"x_{i}_{k}", 0, 1, cat=cat) for i, k in pairs}

            prob += pulp.lpSum(float(utilities[i, k]) * var for (i, k), var in x.items())

            for i in range(instance.num_players):
                row_vars = [x[(i, k)] for k in range(instance.num_vendors) if (i, k) in x]
                if row_vars:
                    prob += pulp.lpSum(row_vars) <= 1

            for k in range(instance.num_vendors):
                col_vars = [x[(i, k)] for i in range(instance.num_players) if (i, k) in x]
                if col_vars:
                    prob += pulp.lpSum(col_vars) <= int(instance.capacities[k])

            pulp_solver = pulp.getSolver(available[0], msg=False)
            prob.solve(pulp_solver)
            values = {(i, k): float(pulp.value(var) or 0.0) for (i, k), var in x.items()}
            status = pulp.LpStatus[prob.status]
            backend = "pulp"
        except (OSError, pulp.PulpSolverError, TypeError, AttributeError):
            values = None

    if values is None:
        values, status = _solve_ilp_scipy(instance, utilities, pairs, continuous)
        backend = "scipy_highs"

    assignment: dict[Any, int | None] = {p: None for p in instance.players}
    is_integral = True
    for (i, k), val in values.items():
        if abs(val - round(val)) > 1e-6:
            is_integral = False
        if val > 0.5:
            assignment[instance.players[i]] = k

    metadata["status"] = status
    metadata["is_integral"] = is_integral
    metadata["backend"] = backend
    return _build_result(instance, utilities, assignment, time.perf_counter() - start, metadata)


def _solve_ilp_scipy(
    instance: VendorInstance,
    utilities: np.ndarray,
    pairs: list[tuple[int, int]],
    continuous: bool,
) -> tuple[dict[tuple[int, int], float], str]:
    """Fallback MILP/LP solver via SciPy HiGHS (native ARM64 and PuLP 4.x safe)."""
    n = instance.num_players
    k_count = instance.num_vendors
    m = len(pairs)

    c = np.array([-float(utilities[i, k]) for i, k in pairs], dtype=float)
    A = np.zeros((n + k_count, m), dtype=float)
    ub = np.zeros(n + k_count, dtype=float)
    ub[:n] = 1.0
    ub[n:] = instance.capacities.astype(float)

    for col, (i, k) in enumerate(pairs):
        A[i, col] = 1.0
        A[n + k, col] = 1.0

    integrality = np.zeros(m, dtype=int) if continuous else np.ones(m, dtype=int)
    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb=0.0, ub=1.0),
        constraints=LinearConstraint(A, lb=-np.inf, ub=ub),
    )

    status = "Optimal" if res.status == 0 else f"Status{res.status}"
    if res.x is None:
        return {pair: 0.0 for pair in pairs}, status
    return {pair: float(res.x[col]) for col, pair in enumerate(pairs)}, status
    

def _build_flow_graph(instance: VendorInstance, utilities:np.ndarray, compatible:np.ndarray, scale: int) -> nx.DiGraph:
    players=instance.num_players
    vendors=instance.num_vendors

    G=nx.DiGraph()
    G.add_node("source", demand=-players)
    G.add_node("sink", demand=players)
    G.add_edge("source", "sink", capacity=players, weight=0)

    for player in range(players):
        G.add_edge("source", ("p", player), capacity=1, weight=0)
        for vendor in range(vendors):
            if compatible[player, vendor]:
                cost = int(round(-float(utilities[player, vendor]) * scale))
                G.add_edge(("p", player),("v", vendor), capacity=1, weight=cost)

    for vendor in range(vendors):
        cap = int(instance.capacities[vendor])
        if cap > 0:
            G.add_edge(("v", vendor), "sink", capacity=cap, weight=0)

    return G
            

def _validate_inputs(instance,  utilities, compatible):
    return utilities.shape == compatible.shape == (instance.num_players, instance.num_vendors)

def _build_result(instance: VendorInstance, utilities: np.ndarray, assignment, elapsed_time, metadata):
    welfare=0.0
    matched_count=0
    security_sum=0.0

    for i, player in enumerate(instance.players):
        k = assignment[player]
        if k is not None:
            welfare+=float(utilities[i, k])
            matched_count+=1
            security_sum+= float(instance.security_levels[k])

    avg_security = security_sum/matched_count if matched_count > 0 else 0.0

    return MatchingResult(
        assignment=assignment,
        welfare=welfare,
        matched_count=matched_count,
        avg_security=avg_security,
        elapsed_time=elapsed_time,
        metadata=metadata or {}
    )

