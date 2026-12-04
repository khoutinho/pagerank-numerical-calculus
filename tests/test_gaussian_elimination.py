import networkx as nx
import numpy as np
import pytest

from src.graphs import example_graph, load_email_eu_core, random_graph
from src.methods import gaussian_elimination
from src.methods.gaussian_elimination import solve_linear_system
from src.pagerank import build_linear_system, build_transition_matrix, residual

GRAPHS = {
    "example": example_graph(),
    "random": random_graph(300, 5, seed=3),
}


def test_zero_pivot_requires_row_swap():
    A = np.array([[0.0, 1.0], [1.0, 0.0]])
    b = np.array([2.0, 3.0])

    np.testing.assert_allclose(solve_linear_system(A, b), [3.0, 2.0])


def test_small_pivot_keeps_accuracy():
    # Sem pivoteamento, o multiplicador 1e20 apaga o 1 da segunda linha e
    # a solução sai x = [0, 1].
    A = np.array([[1e-20, 1.0], [1.0, 1.0]])
    b = np.array([1.0, 2.0])

    np.testing.assert_allclose(solve_linear_system(A, b), [1.0, 1.0])


@pytest.mark.parametrize("seed", range(5))
def test_matches_numpy_on_random_systems(seed):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((50, 50))
    b = rng.standard_normal(50)

    np.testing.assert_allclose(
        solve_linear_system(A, b), np.linalg.solve(A, b), atol=1e-10
    )


def test_does_not_modify_inputs():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((10, 10))
    b = rng.standard_normal(10)
    A_copy, b_copy = A.copy(), b.copy()

    solve_linear_system(A, b)

    np.testing.assert_array_equal(A, A_copy)
    np.testing.assert_array_equal(b, b_copy)


def test_singular_matrix_raises():
    A = np.array([[1.0, 2.0], [2.0, 4.0]])

    with pytest.raises(np.linalg.LinAlgError):
        solve_linear_system(A, np.array([1.0, 1.0]))


@pytest.mark.parametrize("name", GRAPHS)
def test_matches_direct_solution_and_networkx(name):
    G = GRAPHS[name]
    P = build_transition_matrix(G)
    A, b = build_linear_system(P, 0.85)
    expected_nx = nx.pagerank(G, alpha=0.85, tol=1e-12)

    result = gaussian_elimination.solve(P, alpha=0.85)

    np.testing.assert_allclose(result.solution, np.linalg.solve(A, b), atol=1e-12)
    np.testing.assert_allclose(
        result.solution, [expected_nx[i] for i in range(len(G))], atol=1e-10
    )


def test_follows_direct_method_contract():
    P = build_transition_matrix(example_graph())

    result = gaussian_elimination.solve(P, tolerance=1e-1, max_iterations=0)

    assert result.iterations is None
    assert result.residual_history == []
    assert result.converged is None
    assert result.residual == pytest.approx(residual(P, result.solution, 0.85))


def test_solves_email_eu_core():
    P = build_transition_matrix(load_email_eu_core())
    A, b = build_linear_system(P, 0.85)

    result = gaussian_elimination.solve(P)

    assert result.residual < 1e-12
    np.testing.assert_allclose(result.solution, np.linalg.solve(A, b), atol=1e-12)
