import numpy as np

from experiments.method_equivalence import (
    SCENARIOS,
    graph_no_self_loops_no_dangling,
    run_scenario,
)
from src.pagerank import build_transition_matrix


def test_no_dangling_graph_has_zero_diagonal():
    G = graph_no_self_loops_no_dangling()
    P = build_transition_matrix(G)

    assert np.allclose(np.diag(P), 0.0)
    assert np.allclose(P.sum(axis=0), 1.0)


def test_equivalence_holds_without_self_loops_or_dangling():
    name, G, keep = SCENARIOS[0]
    assert name == "sem_autolacos_sem_dangling"

    row, h_power, h_jacobi = run_scenario(name, G, keep)

    assert row["equivalentes"] is True
    assert row["norma_l1_diagonal_P"] == 0.0
    np.testing.assert_allclose(h_power, h_jacobi, atol=1e-14)


def test_scenarios_with_nonzero_diagonal_can_differ():
    differences = []
    for name, G, keep in SCENARIOS[1:]:
        row, _, _ = run_scenario(name, G, keep)
        differences.append(row["max_diff_historico"])
        assert row["norma_l1_diagonal_P"] > 0.0

    assert any(diff > 1e-12 for diff in differences)
