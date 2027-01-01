"""Unit and property tests for Part 3 vendor matching (KAN-39..KAN-44)."""
from collections import Counter
import math

from hypothesis import given, settings, strategies as st
import networkx as nx
import numpy as np
import pytest

from secset.matching import (
    UTILITY_KINDS,
    MatchingResult,
    VendorInstance,
    compute_utilities,
    generate_instance,
    solve_hungarian,
    solve_ilp_matching,
    solve_infinite_capacity,
    solve_min_cost_flow,
)
from secset.strategic.brd import best_response_dynamics

CASE2_SOLVERS = (
    solve_hungarian,
    solve_min_cost_flow,
    solve_ilp_matching,
)


def _assert_valid_result(
    instance: VendorInstance,
    utilities: np.ndarray,
    compatible: np.ndarray,
    result: MatchingResult,
    *,
    check_capacities: bool = True,
) -> None:
    assert isinstance(result, MatchingResult)
    assert result.elapsed_time >= 0.0
    assert set(result.assignment.keys()) == set(instance.players)

    counts: Counter[int] = Counter()
    expected_welfare = 0.0
    expected_matched = 0
    security_sum = 0.0

    for i, player in enumerate(instance.players):
        k = result.assignment[player]
        if k is not None:
            assert 0 <= k < instance.num_vendors
            assert compatible[i, k], f"Assigned incompatible vendor {k} to player {player!r}"
            assert instance.prices[k] <= instance.budgets[i]
            counts[k] += 1
            expected_welfare += float(utilities[i, k])
            expected_matched += 1
            security_sum += float(instance.security_levels[k])

    if check_capacities:
        for k, used in counts.items():
            assert used <= int(instance.capacities[k]), (
                f"Vendor {k} capacity exceeded: {used} > {instance.capacities[k]}"
            )

    expected_avg_sec = security_sum / expected_matched if expected_matched > 0 else 0.0
    assert result.matched_count == expected_matched
    assert result.welfare == pytest.approx(expected_welfare, abs=1e-9)
    assert result.avg_security == pytest.approx(expected_avg_sec, abs=1e-9)


def test_generate_instance_reproducible_and_ranges():
    inst1 = generate_instance({"b", "a", "c"}, num_vendors=5, seed=123)
    inst2 = generate_instance({"c", "a", "b"}, num_vendors=5, seed=123)
    assert inst1.players == ["a", "b", "c"]
    assert inst1.players == inst2.players
    assert np.array_equal(inst1.budgets, inst2.budgets)
    assert np.array_equal(inst1.prices, inst2.prices)
    assert np.array_equal(inst1.security_levels, inst2.security_levels)
    assert np.array_equal(inst1.capacities, inst2.capacities)

    assert np.all((1 <= inst1.budgets) & (inst1.budgets <= 100))
    assert np.all((1 <= inst1.prices) & (inst1.prices <= 100))
    assert np.all((1 <= inst1.security_levels) & (inst1.security_levels <= 10))
    assert np.all((1 <= inst1.capacities) & (inst1.capacities <= 5))
    assert inst1.capacity_ratio == pytest.approx(3 / np.sum(inst1.capacities))

    rng = np.random.default_rng(7)
    inst_rng = generate_instance(4, num_vendors=3, rng=rng)
    assert inst_rng.players == [0, 1, 2, 3]


def test_instance_and_utility_validation():
    with pytest.raises(ValueError):
        generate_instance(3, 2, rng=np.random.default_rng(0), seed=0)
    with pytest.raises(ValueError):
        VendorInstance(["a", "a"], np.array([10, 20]), np.array([5]), np.array([5]), np.array([1]))
    with pytest.raises(ValueError):
        VendorInstance(["a"], np.array([10, 20]), np.array([5]), np.array([5]), np.array([1]))
    with pytest.raises(ValueError):
        VendorInstance(["a"], np.array([0]), np.array([5]), np.array([5]), np.array([1]))
    with pytest.raises(ValueError):
        VendorInstance(["a"], np.array([10]), np.array([5]), np.array([5]), np.array([-1]))

    inst = generate_instance(2, 2, seed=1)
    with pytest.raises(ValueError):
        compute_utilities(inst, kind="unknown")
    with pytest.raises(ValueError):
        compute_utilities(inst, kind="linear", lam=1.5)
    with pytest.raises(ValueError):
        compute_utilities(inst, kind="quasilinear", theta=-0.1)


def test_utility_formulas_exact_values():
    inst = VendorInstance(
        players=["p0", "p1"],
        budgets=np.array([50, 20]),
        prices=np.array([25, 40]),
        security_levels=np.array([8, 10]),
        capacities=np.array([2, 1]),
    )
    U_lin, comp = compute_utilities(inst, kind="linear", lam=0.5)
    assert comp.tolist() == [[True, True], [False, False]]
    assert U_lin[0, 0] == pytest.approx(0.5 * 0.8 + 0.5 * (1 - 25 / 50))
    assert U_lin[0, 1] == pytest.approx(0.5 * 1.0 + 0.5 * (1 - 40 / 50))
    assert U_lin[1, 0] == 0.0 and U_lin[1, 1] == 0.0

    U_ql, _ = compute_utilities(inst, kind="quasilinear", theta=0.2)
    assert U_ql[0, 0] == pytest.approx(0.2 * 8 - 25 / 50)
    assert U_ql[0, 1] == pytest.approx(0.2 * 10 - 40 / 50)

    U_mul, _ = compute_utilities(inst, kind="multiplicative")
    assert U_mul[0, 0] == pytest.approx(0.8 * (1 - 25 / 50))
    assert U_mul[0, 1] == pytest.approx(1.0 * (1 - 40 / 50))


@pytest.mark.parametrize("kind", UTILITY_KINDS)
def test_solver_equivalence_and_lp_integrality(kind: str):
    """Hungarian, Min-Cost Flow, ILP and continuous LP agree across seeds and utilities."""
    for seed in range(20):
        inst = generate_instance(14, num_vendors=6, seed=seed)
        U, comp = compute_utilities(inst, kind=kind, lam=0.6, theta=0.25)

        r_inf = solve_infinite_capacity(inst, U, comp)
        r_hun = solve_hungarian(inst, U, comp)
        r_mcf = solve_min_cost_flow(inst, U, comp)
        r_ilp = solve_ilp_matching(inst, U, comp, continuous=False)
        r_lp = solve_ilp_matching(inst, U, comp, continuous=True)

        assert r_inf.metadata["is_equilibrium"] is True
        _assert_valid_result(inst, U, comp, r_inf, check_capacities=False)
        for res in (r_hun, r_mcf, r_ilp, r_lp):
            _assert_valid_result(inst, U, comp, res, check_capacities=True)

        assert r_hun.welfare == pytest.approx(r_mcf.welfare, abs=1e-5)
        assert r_hun.welfare == pytest.approx(r_ilp.welfare, abs=1e-5)
        assert r_ilp.welfare == pytest.approx(r_lp.welfare, abs=1e-5)
        assert r_lp.metadata["is_integral"] is True
        assert r_inf.welfare >= r_ilp.welfare - 1e-9


def test_negative_quasilinear_utilities_leave_players_unmatched():
    """When all compatible utilities are negative, optimal matching leaves everyone unmatched."""
    inst = VendorInstance(
        players=["x", "y", "z"],
        budgets=np.array([10, 12, 15]),
        prices=np.array([8, 9]),
        security_levels=np.array([1, 2]),
        capacities=np.array([3, 3]),
    )
    U, comp = compute_utilities(inst, kind="quasilinear", theta=0.05)
    assert np.all(comp)
    assert np.all(U < 0.0)

    for solver in (solve_infinite_capacity, *CASE2_SOLVERS):
        res = solver(inst, U, comp)
        _assert_valid_result(inst, U, comp, res, check_capacities=(solver is not solve_infinite_capacity))
        assert res.matched_count == 0
        assert res.welfare == 0.0
        assert res.avg_security == 0.0
        assert all(v is None for v in res.assignment.values())


def test_mixed_positive_and_negative_quasilinear_utilities():
    """Negative compatible options must never be chosen over remaining unmatched."""
    inst = VendorInstance(
        players=["p0", "p1"],
        budgets=np.array([10, 10]),
        prices=np.array([9, 10]),
        security_levels=np.array([1, 10]),
        capacities=np.array([1, 1]),
    )
    # theta=0.2 -> vendor 0 has u = 0.2 - 0.9 = -0.7 < 0; vendor 1 has u = 2.0 - 1.0 = +1.0 > 0
    U, comp = compute_utilities(inst, kind="quasilinear", theta=0.2)
    r_inf = solve_infinite_capacity(inst, U, comp)
    assert r_inf.matched_count == 2
    assert r_inf.welfare == pytest.approx(2.0)

    for solver in CASE2_SOLVERS:
        res = solver(inst, U, comp)
        _assert_valid_result(inst, U, comp, res)
        assert res.matched_count == 1
        assert res.welfare == pytest.approx(1.0, abs=1e-5)


def test_all_incompatible_and_zero_capacities():
    inst_incomp = VendorInstance(
        players=[("node", 1), ("node", 2)],
        budgets=np.array([5, 10]),
        prices=np.array([50, 80]),
        security_levels=np.array([5, 9]),
        capacities=np.array([2, 2]),
    )
    U, comp = compute_utilities(inst_incomp)
    assert not np.any(comp)
    for solver in (solve_infinite_capacity, *CASE2_SOLVERS):
        res = solver(inst_incomp, U, comp)
        _assert_valid_result(inst_incomp, U, comp, res, check_capacities=(solver is not solve_infinite_capacity))
        assert res.matched_count == 0
        assert res.welfare == 0.0

    inst_zero_cap = VendorInstance(
        players=["a", "b"],
        budgets=np.array([100, 100]),
        prices=np.array([10, 20]),
        security_levels=np.array([8, 9]),
        capacities=np.array([0, 0]),
    )
    assert math.isinf(inst_zero_cap.capacity_ratio)
    Uz, cz = compute_utilities(inst_zero_cap)
    for solver in CASE2_SOLVERS:
        res = solver(inst_zero_cap, Uz, cz)
        _assert_valid_result(inst_zero_cap, Uz, cz, res)
        assert res.matched_count == 0
        assert res.welfare == 0.0


def test_empty_players_and_zero_vendors():
    inst_no_players = generate_instance([], num_vendors=3, seed=0)
    U0, c0 = compute_utilities(inst_no_players)
    for solver in (solve_infinite_capacity, *CASE2_SOLVERS):
        res = solver(inst_no_players, U0, c0)
        assert res.assignment == {}
        assert res.matched_count == 0
        assert res.welfare == 0.0
        assert res.avg_security == 0.0

    inst_no_vendors = generate_instance(["a", "b"], num_vendors=0, seed=0)
    assert math.isinf(inst_no_vendors.capacity_ratio)
    Uv, cv = compute_utilities(inst_no_vendors)
    for solver in (solve_infinite_capacity, *CASE2_SOLVERS):
        res = solver(inst_no_vendors, Uv, cv)
        assert res.assignment == {"a": None, "b": None}
        assert res.matched_count == 0
        assert res.welfare == 0.0


@settings(max_examples=30, deadline=None)
@given(
    n=st.integers(min_value=1, max_value=10),
    k=st.integers(min_value=1, max_value=6),
    seed=st.integers(min_value=0, max_value=10_000),
    kind=st.sampled_from(UTILITY_KINDS),
    zero_cap=st.booleans(),
)
def test_hypothesis_equivalence_and_invariants(n, k, seed, kind, zero_cap):
    cap_range = (0, 3) if zero_cap else (1, 4)
    inst = generate_instance(n, num_vendors=k, seed=seed, capacity_range=cap_range)
    U, comp = compute_utilities(inst, kind=kind, lam=0.5, theta=0.2)

    r_inf = solve_infinite_capacity(inst, U, comp)
    r_hun = solve_hungarian(inst, U, comp)
    r_mcf = solve_min_cost_flow(inst, U, comp)
    r_ilp = solve_ilp_matching(inst, U, comp)

    _assert_valid_result(inst, U, comp, r_inf, check_capacities=False)
    for res in (r_hun, r_mcf, r_ilp):
        _assert_valid_result(inst, U, comp, res, check_capacities=True)

    assert r_hun.welfare == pytest.approx(r_mcf.welfare, abs=1e-5)
    assert r_hun.welfare == pytest.approx(r_ilp.welfare, abs=1e-5)
    assert r_inf.welfare >= r_ilp.welfare - 1e-9


def test_integration_with_strategic_minimal_security_set():
    """Verify Part 3 seamlessly consumes a minimal security set S from Part 1."""
    G = nx.petersen_graph()
    G = nx.relabel_nodes(G, {i: f"v{i}" for i in G})
    cover_res = best_response_dynamics(G, rng=np.random.default_rng(42))

    inst = generate_instance(cover_res.S, num_vendors=5, seed=42)
    U, comp = compute_utilities(inst, kind="linear")
    r_inf = solve_infinite_capacity(inst, U, comp)
    r_hun = solve_hungarian(inst, U, comp)
    r_mcf = solve_min_cost_flow(inst, U, comp)
    r_ilp = solve_ilp_matching(inst, U, comp)

    assert set(r_hun.assignment.keys()) == cover_res.S
    assert r_hun.welfare == pytest.approx(r_mcf.welfare, abs=1e-5)
    assert r_hun.welfare == pytest.approx(r_ilp.welfare, abs=1e-5)
    assert r_inf.welfare >= r_ilp.welfare - 1e-9
