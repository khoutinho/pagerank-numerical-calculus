import numpy as np
import pytest

from src.graphs import example_graph, random_graph
from src.methods import gauss_seidel, jacobi
from src.pagerank import build_linear_system, build_transition_matrix, residual

GRAPHS = {
    "example": example_graph(),
    "random": random_graph(80, 5, seed=17),
}


@pytest.mark.parametrize("name", GRAPHS)
def test_matches_direct_solution(name):
    P = build_transition_matrix(GRAPHS[name])
    A, b = build_linear_system(P, 0.85)

    result = gauss_seidel.solve(P, alpha=0.85, tolerance=1e-12)

    assert result.converged is True
    np.testing.assert_allclose(result.solution, np.linalg.solve(A, b), atol=1e-10)


@pytest.mark.parametrize("name", GRAPHS)
def test_reported_residual_matches_shared_residual(name):
    P = build_transition_matrix(GRAPHS[name])

    result = gauss_seidel.solve(P, alpha=0.85)

    assert result.residual == pytest.approx(residual(P, result.solution, 0.85))


def test_history_starts_at_uniform_vector():
    P = build_transition_matrix(example_graph())
    uniform = np.full(5, 1 / 5)

    result = gauss_seidel.solve(P)

    assert result.residual_history[0] == pytest.approx(residual(P, uniform, 0.85))
    assert len(result.residual_history) == result.iterations + 1


def test_stops_without_exception_when_not_converged():
    P = build_transition_matrix(example_graph())

    result = gauss_seidel.solve(P, max_iterations=1)

    assert result.converged is False
    assert result.iterations == 1
    assert len(result.residual_history) == 2
    assert result.residual == result.residual_history[-1] > 1e-8


def test_zero_iterations_returns_uniform_vector():
    P = build_transition_matrix(example_graph())

    result = gauss_seidel.solve(P, max_iterations=0)

    np.testing.assert_array_equal(result.solution, np.full(5, 1 / 5))
    assert result.iterations == 0
    assert result.converged is False


@pytest.mark.parametrize("tolerance", [1e-4, 1e-8, 1e-10])
def test_respects_different_tolerances(tolerance):
    P = build_transition_matrix(GRAPHS["random"])

    result = gauss_seidel.solve(P, tolerance=tolerance)

    assert result.converged is True
    assert result.residual < tolerance


def test_does_not_modify_input_matrix():
    P = build_transition_matrix(example_graph())
    original = P.copy()

    gauss_seidel.solve(P)

    np.testing.assert_array_equal(P, original)


def test_typically_needs_fewer_or_equal_iterations_than_jacobi():
    P = build_transition_matrix(GRAPHS["random"])

    jacobi_result = jacobi.solve(P, tolerance=1e-10)
    gs_result = gauss_seidel.solve(P, tolerance=1e-10)

    assert gs_result.converged and jacobi_result.converged
    assert gs_result.iterations <= jacobi_result.iterations
