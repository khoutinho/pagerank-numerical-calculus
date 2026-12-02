import networkx as nx
import numpy as np
import pytest

from src.graphs import example_graph, load_email_eu_core, random_graph
from src.methods import power
from src.pagerank import build_linear_system, build_transition_matrix, residual

GRAPHS = {
    "example": example_graph(),
    "random": random_graph(300, 5, seed=3),
}


@pytest.mark.parametrize("name", GRAPHS)
def test_matches_direct_solution_and_networkx(name):
    G = GRAPHS[name]
    P = build_transition_matrix(G)
    A, b = build_linear_system(P, 0.85)
    expected_nx = nx.pagerank(G, alpha=0.85, tol=1e-12)

    result = power.solve(P, alpha=0.85, tolerance=1e-12)

    assert result.converged
    np.testing.assert_allclose(result.solution, np.linalg.solve(A, b), atol=1e-11)
    np.testing.assert_allclose(
        result.solution, [expected_nx[i] for i in range(len(G))], atol=1e-10
    )


@pytest.mark.parametrize("name", GRAPHS)
def test_reported_residual_matches_shared_residual(name):
    P = build_transition_matrix(GRAPHS[name])

    result = power.solve(P, alpha=0.85)

    assert result.residual == pytest.approx(residual(P, result.solution, 0.85))


@pytest.mark.parametrize("alpha", [0.5, 0.85, 0.99])
def test_residual_contracts_at_least_by_alpha(alpha):
    P = build_transition_matrix(GRAPHS["random"])

    history = power.solve(P, alpha=alpha, tolerance=1e-12).residual_history

    ratios = np.array(history[1:]) / np.array(history[:-1])
    assert np.all(ratios <= alpha + 1e-9)


def test_history_starts_at_uniform_vector():
    P = build_transition_matrix(example_graph())
    uniform = np.full(5, 1 / 5)

    result = power.solve(P)

    assert result.residual_history[0] == pytest.approx(residual(P, uniform, 0.85))
    assert len(result.residual_history) == result.iterations + 1


def test_does_not_renormalize_but_sum_stays_one():
    P = build_transition_matrix(GRAPHS["random"])

    result = power.solve(P, tolerance=1e-12)

    assert result.solution.sum() == pytest.approx(1.0, abs=1e-12)


def test_stops_without_exception_when_not_converged():
    P = build_transition_matrix(example_graph())

    result = power.solve(P, max_iterations=1)

    assert result.converged is False
    assert result.iterations == 1
    assert len(result.residual_history) == 2
    assert result.residual == result.residual_history[-1] > 1e-8


def test_zero_iterations_returns_uniform_vector():
    P = build_transition_matrix(example_graph())

    result = power.solve(P, max_iterations=0)

    np.testing.assert_array_equal(result.solution, np.full(5, 1 / 5))
    assert result.iterations == 0
    assert result.converged is False


def test_converges_on_email_eu_core():
    G = load_email_eu_core()
    P = build_transition_matrix(G)
    A, b = build_linear_system(P, 0.85)

    result = power.solve(P)

    assert result.converged
    assert result.residual < 1e-8
    np.testing.assert_allclose(result.solution, np.linalg.solve(A, b), atol=1e-8)
