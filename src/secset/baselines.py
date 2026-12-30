"""Classical heuristic and exact baselines for minimum vertex cover (KAN-21, KAN-22)."""
import heapq
import math
import time
from typing import Any

import networkx as nx
import numpy as np
import pulp
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from .cover import is_cover, is_minimal, prune_to_minimal
from .graphs import relabel_to_int, restore_labels
from .types import Result

__all__ = [
    "two_approx_matching",
    "nx_two_approx_control",
    "greedy_max_degree",
    "random_minimal_cover",
    "exact_ilp_vc",
    "konig_bipartite_vc",
]


def _validate_undirected(G: nx.Graph) -> None:
    if G.is_directed():
        raise ValueError("Expected an undirected graph")


def _self_loops_and_adj(H: nx.Graph) -> tuple[set[int], list[list[int]]]:
    """Return self-loop node indices and simple adjacency lists on 0..n-1."""
    n = len(H)
    forced = {i for i in range(n) if H.has_edge(i, i)}
    adj = [[j for j in H[i] if j != i] for i in range(n)]
    return forced, adj


def nx_two_approx_control(G: nx.Graph, prune: bool = False) -> Result:
    """Reference 2-approximation using NetworkX min_weighted_vertex_cover.

    Self-loops are isolated before calling NetworkX so endpoints with loops are
    always included in the returned cover.
    """
    _validate_undirected(G)
    start = time.perf_counter()
    H, labels, _ = relabel_to_int(G)
    forced, adj = _self_loops_and_adj(H)

    H_simple = nx.empty_graph(len(H))
    H_simple.add_edges_from(
        (u, v) for u in range(len(H)) for v in adj[u] if u < v
    )
    nx_cover = nx.algorithms.approximation.min_weighted_vertex_cover(H_simple)
    S = restore_labels(forced | set(nx_cover), labels)
    pre_prune_size = len(S)
    if prune:
        S = prune_to_minimal(G, S)

    elapsed = time.perf_counter() - start
    return Result(
        S=S,
        iterations=H_simple.number_of_edges(),
        elapsed_time=elapsed,
        potential_trace=[],
        is_pne=None,
        metadata={
            "method": "nx_min_weighted_vertex_cover",
            "pruned": prune,
            "pre_prune_size": pre_prune_size,
        },
    )


def two_approx_matching(
    G: nx.Graph,
    prune: bool = True,
    compare_nx: bool = False,
) -> Result:
    """2-approximation via maximal matching endpoints (|S| <= 2 * OPT).

    Selects a maximal matching M on edges not incident to self-loop vertices,
    takes both endpoints of every edge in M together with all self-loop nodes,
    and optionally prunes redundant vertices in a single pass. When compare_nx
    is True, also evaluates nx_two_approx_control and records its size and
    validity in metadata without adding its runtime to elapsed_time.
    """
    _validate_undirected(G)
    start = time.perf_counter()
    H, labels, _ = relabel_to_int(G)
    forced, adj = _self_loops_and_adj(H)

    matched: set[int] = set()
    matching_size = 0
    for u in range(len(H)):
        if u in forced or u in matched:
            continue
        for v in adj[u]:
            if v > u and v not in forced and v not in matched:
                matched.add(u)
                matched.add(v)
                matching_size += 1
                break

    S = restore_labels(forced | matched, labels)
    pre_prune_size = len(S)
    if prune:
        S = prune_to_minimal(G, S)

    elapsed = time.perf_counter() - start
    metadata: dict[str, Any] = {
        "method": "two_approx_matching",
        "matching_size": matching_size,
        "pruned": prune,
        "pre_prune_size": pre_prune_size,
    }
    if compare_nx:
        ctrl = nx_two_approx_control(G, prune=False)
        metadata["nx_control_size"] = len(ctrl.S)
        metadata["nx_control_is_cover"] = is_cover(G, ctrl.S)

    return Result(
        S=S,
        iterations=matching_size,
        elapsed_time=elapsed,
        potential_trace=[],
        is_pne=None,
        metadata=metadata,
    )


def greedy_max_degree(G: nx.Graph, prune: bool = True) -> Result:
    """Greedy O(log n)-factor vertex cover by maximum residual degree.

    Maintains residual degrees in O((n + m) log n) using a lazy max-heap
    rather than rebuilding residual subgraphs. Optionally prunes redundant
    selections in one pass to guarantee inclusion-minimality.
    """
    _validate_undirected(G)
    start = time.perf_counter()
    H, labels, _ = relabel_to_int(G)
    n = len(H)
    forced, adj = _self_loops_and_adj(H)

    active = [True] * n
    deg = [len(adj[i]) for i in range(n)]
    uncovered = sum(deg) // 2
    S_int: set[int] = set()
    iterations = 0

    for i in sorted(forced):
        S_int.add(i)
        active[i] = False
        iterations += 1
        for j in adj[i]:
            if active[j]:
                deg[j] -= 1
                uncovered -= 1

    heap = [(-deg[i], i) for i in range(n) if active[i] and deg[i] > 0]
    heapq.heapify(heap)

    while uncovered > 0:
        neg_d, i = heapq.heappop(heap)
        if not active[i] or -neg_d != deg[i] or deg[i] == 0:
            continue
        S_int.add(i)
        active[i] = False
        iterations += 1
        for j in adj[i]:
            if active[j]:
                deg[j] -= 1
                uncovered -= 1
                if deg[j] > 0:
                    heapq.heappush(heap, (-deg[j], j))

    S = restore_labels(S_int, labels)
    pre_prune_size = len(S)
    if prune:
        S = prune_to_minimal(G, S)

    elapsed = time.perf_counter() - start
    return Result(
        S=S,
        iterations=iterations,
        elapsed_time=elapsed,
        potential_trace=[],
        is_pne=None,
        metadata={
            "method": "greedy_max_degree",
            "pruned": prune,
            "pre_prune_size": pre_prune_size,
        },
    )


def random_minimal_cover(
    G: nx.Graph,
    rng: np.random.Generator | None = None,
) -> Result:
    """Minimal vertex cover obtained by one-pass random-order pruning."""
    _validate_undirected(G)
    if rng is None:
        raise ValueError("random_minimal_cover requires rng")
    start = time.perf_counter()
    S = prune_to_minimal(G, set(G), rng=rng)
    elapsed = time.perf_counter() - start
    return Result(
        S=S,
        iterations=len(G),
        elapsed_time=elapsed,
        potential_trace=[],
        is_pne=None,
        metadata={
            "method": "random_minimal_cover",
            "pre_prune_size": len(G),
        },
    )


def _resolve_weights(
    labels: list[Any],
    weights: dict[Any, float] | None,
) -> tuple[np.ndarray, dict[Any, float]]:
    if weights is None:
        cost = np.ones(len(labels), dtype=float)
        return cost, {v: 1.0 for v in labels}
    missing = [v for v in labels if v not in weights]
    if missing:
        raise ValueError("weights must provide a value for every node in G")
    cost = np.empty(len(labels), dtype=float)
    cost_by_label: dict[Any, float] = {}
    for i, v in enumerate(labels):
        w = float(weights[v])
        if not math.isfinite(w) or w < 0.0:
            raise ValueError("weights must be finite and nonnegative")
        cost[i] = w
        cost_by_label[v] = w
    return cost, cost_by_label


def _prune_weighted(
    G: nx.Graph,
    S: set[Any],
    cost_by_label: dict[Any, float],
) -> set[Any]:
    if is_minimal(G, S):
        return S
    order = sorted(S, key=lambda v: cost_by_label[v], reverse=True)
    return prune_to_minimal(G, S, order=order)


def _lp_lower_bound(
    cost: np.ndarray,
    edges: list[tuple[int, int]],
    forced: set[int],
) -> float:
    n = len(cost)
    if not edges:
        return float(sum(cost[i] for i in forced))
    row_idx = np.repeat(np.arange(len(edges)), 2)
    col_idx = np.array([node for edge in edges for node in edge], dtype=int)
    A = sparse.csc_matrix(
        (np.ones(2 * len(edges), dtype=float), (row_idx, col_idx)),
        shape=(len(edges), n),
    )
    lb = np.array([1.0 if i in forced else 0.0 for i in range(n)], dtype=float)
    res = milp(
        c=cost,
        integrality=np.zeros(n, dtype=int),
        bounds=Bounds(lb, np.ones(n, dtype=float)),
        constraints=LinearConstraint(A, lb=1.0, ub=np.inf),
        options={"disp": False},
    )
    if res.fun is not None and math.isfinite(float(res.fun)):
        return float(res.fun)
    return float(sum(cost[i] for i in forced))


def _solve_ilp_scipy(
    G: nx.Graph,
    labels: list[Any],
    cost: np.ndarray,
    cost_by_label: dict[Any, float],
    edges: list[tuple[int, int]],
    forced: set[int],
    time_limit: float | None,
) -> tuple[set[Any], int, str, float, float, float]:
    n = len(labels)
    row_idx = np.repeat(np.arange(len(edges)), 2)
    col_idx = np.array([node for edge in edges for node in edge], dtype=int)
    A = sparse.csc_matrix(
        (np.ones(2 * len(edges), dtype=float), (row_idx, col_idx)),
        shape=(len(edges), n),
    )
    lb = np.array([1.0 if i in forced else 0.0 for i in range(n)], dtype=float)
    options: dict[str, Any] = {"disp": False}
    if time_limit is not None:
        options["time_limit"] = float(time_limit)

    res = milp(
        c=cost,
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(lb, np.ones(n, dtype=float)),
        constraints=LinearConstraint(A, lb=1.0, ub=np.inf),
        options=options,
    )
    node_count = int(res.get("mip_node_count") or 0)
    raw_lb = res.get("mip_dual_bound")
    lb_val = (
        float(raw_lb)
        if raw_lb is not None and math.isfinite(float(raw_lb))
        else None
    )

    if res.x is not None:
        candidate = restore_labels(
            {i for i in range(n) if res.x[i] > 0.5} | forced, labels
        )
        if is_cover(G, candidate):
            S = _prune_weighted(G, candidate, cost_by_label)
            obj = float(sum(cost_by_label[v] for v in S))
            if res.status == 0:
                final_lb = lb_val if lb_val is not None else obj
                return S, node_count, "Optimal", final_lb, 0.0, obj
            final_lb = lb_val if lb_val is not None else _lp_lower_bound(cost, edges, forced)
            raw_gap = res.get("mip_gap")
            gap_val = (
                float(raw_gap)
                if raw_gap is not None and math.isfinite(float(raw_gap))
                else max(0.0, obj - final_lb) / max(1.0, abs(obj))
            )
            status_name = "TimeLimit" if res.status == 1 else f"Status{res.status}"
            return S, node_count, status_name, final_lb, gap_val, obj

    fallback = _prune_weighted(
        G, two_approx_matching(G, prune=False).S, cost_by_label
    )
    obj = float(sum(cost_by_label[v] for v in fallback))
    final_lb = lb_val if lb_val is not None else _lp_lower_bound(cost, edges, forced)
    gap_val = max(0.0, obj - final_lb) / max(1.0, abs(obj))
    return fallback, node_count, "TimeLimitFallback", final_lb, gap_val, obj


def _solve_ilp_pulp(
    G: nx.Graph,
    labels: list[Any],
    cost: np.ndarray,
    cost_by_label: dict[Any, float],
    edges: list[tuple[int, int]],
    forced: set[int],
    time_limit: float | None,
) -> tuple[set[Any], int, str, float, float, float]:
    available = pulp.listSolvers(onlyAvailable=True)
    if not available:
        raise RuntimeError(
            "No external PuLP solver is available; install a solver or use solver='auto'"
        )
    solver_kwargs: dict[str, Any] = {"msg": False}
    if time_limit is not None:
        solver_kwargs["timeLimit"] = float(time_limit)
    pulp_solver = pulp.getSolver(available[0], **solver_kwargs)

    n = len(labels)
    prob = pulp.LpProblem("min_vertex_cover", pulp.LpMinimize)
    x = [pulp.LpVariable(f"x_{i}", cat=pulp.LpBinary) for i in range(n)]
    prob += pulp.lpSum(float(cost[i]) * x[i] for i in range(n))
    for i in forced:
        prob += x[i] == 1
    for u, v in edges:
        prob += x[u] + x[v] >= 1

    prob.solve(pulp_solver)
    raw_vals = [pulp.value(var) for var in x]
    if all(v is not None for v in raw_vals):
        candidate = restore_labels(
            {i for i, v in enumerate(raw_vals) if float(v) > 0.5} | forced,
            labels,
        )
        if is_cover(G, candidate):
            S = _prune_weighted(G, candidate, cost_by_label)
            obj = float(sum(cost_by_label[v] for v in S))
            if prob.status == pulp.LpStatusOptimal:
                return S, 0, "Optimal", obj, 0.0, obj
            lb_val = _lp_lower_bound(cost, edges, forced)
            gap_val = max(0.0, obj - lb_val) / max(1.0, abs(obj))
            return S, 0, pulp.LpStatus.get(prob.status, "TimeLimit"), lb_val, gap_val, obj

    fallback = _prune_weighted(
        G, two_approx_matching(G, prune=False).S, cost_by_label
    )
    obj = float(sum(cost_by_label[v] for v in fallback))
    lb_val = _lp_lower_bound(cost, edges, forced)
    gap_val = max(0.0, obj - lb_val) / max(1.0, abs(obj))
    return fallback, 0, "TimeLimitFallback", lb_val, gap_val, obj


def exact_ilp_vc(
    G: nx.Graph,
    time_limit: float | None = 60.0,
    weights: dict[Any, float] | None = None,
    solver: str = "auto",
) -> Result:
    """Exact minimum (weighted) vertex cover via MILP with time-limit fallback.

    Uses SciPy's bundled HiGHS MILP solver when solver is 'auto' or 'scipy',
    since PuLP 4.x does not bundle CBC binaries by default. Pass solver='pulp'
    to require an external PuLP solver backend. Always returns a valid minimal
    cover and records opt_status, lower_bound, and gap in metadata.
    """
    _validate_undirected(G)
    if time_limit is not None and (not math.isfinite(time_limit) or time_limit <= 0):
        raise ValueError("time_limit must be positive or None")
    if solver not in {"auto", "scipy", "pulp"}:
        raise ValueError(f"Unknown solver: {solver}")

    start = time.perf_counter()
    H, labels, _ = relabel_to_int(G)
    cost, cost_by_label = _resolve_weights(labels, weights)
    forced, adj = _self_loops_and_adj(H)
    edges = [
        (u, v)
        for u in range(len(H))
        for v in adj[u]
        if u < v and u not in forced and v not in forced
    ]

    backend = "scipy_highs" if solver in {"auto", "scipy"} else "pulp"
    if not edges:
        S = restore_labels(forced, labels)
        obj = float(sum(cost_by_label[v] for v in S))
        iterations, opt_status, lb_val, gap_val = 0, "Optimal", obj, 0.0
    elif backend == "scipy_highs":
        S, iterations, opt_status, lb_val, gap_val, obj = _solve_ilp_scipy(
            G, labels, cost, cost_by_label, edges, forced, time_limit
        )
    else:
        S, iterations, opt_status, lb_val, gap_val, obj = _solve_ilp_pulp(
            G, labels, cost, cost_by_label, edges, forced, time_limit
        )

    elapsed = time.perf_counter() - start
    return Result(
        S=S,
        iterations=iterations,
        elapsed_time=elapsed,
        potential_trace=[],
        is_pne=None,
        metadata={
            "method": "exact_ilp_vc",
            "backend": backend,
            "opt_status": opt_status,
            "lower_bound": lb_val,
            "gap": gap_val,
            "objective": obj,
            "weighted": weights is not None,
        },
    )


def konig_bipartite_vc(G: nx.Graph) -> Result:
    """Exact minimum vertex cover on bipartite graphs via Konig's theorem.

    Handles disconnected bipartite graphs by computing a global 2-coloring
    with nx.bipartite.color before calling maximum_matching and to_vertex_cover.
    Raises ValueError if G is directed or not bipartite (including self-loops).
    """
    _validate_undirected(G)
    start = time.perf_counter()
    H, labels, _ = relabel_to_int(G)
    if not nx.is_bipartite(H):
        raise ValueError("Expected a bipartite graph")

    if H.number_of_edges() == 0:
        elapsed = time.perf_counter() - start
        return Result(
            S=set(),
            iterations=0,
            elapsed_time=elapsed,
            potential_trace=[],
            is_pne=None,
            metadata={
                "method": "konig_bipartite_vc",
                "matching_size": 0,
                "opt_status": "Optimal",
                "lower_bound": 0.0,
                "gap": 0.0,
            },
        )

    colors = nx.bipartite.color(H)
    top_nodes = {u for u, col in colors.items() if col == 0}
    matching = nx.bipartite.maximum_matching(H, top_nodes=top_nodes)
    cover_int = nx.bipartite.to_vertex_cover(H, matching, top_nodes=top_nodes)
    S = restore_labels(cover_int, labels)
    matching_size = len(matching) // 2

    elapsed = time.perf_counter() - start
    return Result(
        S=S,
        iterations=matching_size,
        elapsed_time=elapsed,
        potential_trace=[],
        is_pne=None,
        metadata={
            "method": "konig_bipartite_vc",
            "matching_size": matching_size,
            "opt_status": "Optimal",
            "lower_bound": float(len(S)),
            "gap": 0.0,
        },
    )
