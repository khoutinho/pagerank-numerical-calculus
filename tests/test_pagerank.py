import numpy as np

from src.pagerank import build_linear_system, residual


def test_build_linear_system(small_P):
    A, b = build_linear_system(small_P, alpha=0.85)

    np.testing.assert_allclose(A, np.eye(4) - 0.85 * small_P)
    np.testing.assert_allclose(b, np.full(4, 0.15 / 4))


def test_residual_matches_definition(small_P):
    alpha = 0.85
    A, b = build_linear_system(small_P, alpha)
    r = np.array([0.1, 0.2, 0.3, 0.4])

    assert np.isclose(residual(small_P, r, alpha), np.abs(A @ r - b).sum())


def test_residual_is_zero_at_exact_solution(small_P):
    alpha = 0.85
    A, b = build_linear_system(small_P, alpha)
    r = np.linalg.solve(A, b)

    assert residual(small_P, r, alpha) < 1e-14
    assert np.isclose(r.sum(), 1.0)
