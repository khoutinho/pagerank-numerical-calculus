"""Testes que todo método registrado em ``SOLVERS`` deve satisfazer."""

import numpy as np
import pytest

from src.methods import SOLVERS, SolverResult
from src.pagerank import build_linear_system


@pytest.mark.parametrize("name", SOLVERS)
def test_solver_honours_contract(name, small_P):
    alpha, tolerance = 0.85, 1e-8
    result = SOLVERS[name](small_P, alpha=alpha, tolerance=tolerance)

    assert isinstance(result, SolverResult)
    assert result.solution.shape == (4,)
    assert result.solution.dtype == np.float64
    assert result.residual < tolerance
    assert result.converged in (True, None)
    if result.iterations is not None:
        assert len(result.residual_history) == result.iterations + 1
        assert result.residual_history[-1] == result.residual


@pytest.mark.parametrize("name", SOLVERS)
def test_solver_finds_pagerank(name, small_P):
    alpha = 0.85
    A, b = build_linear_system(small_P, alpha)
    expected = np.linalg.solve(A, b)

    result = SOLVERS[name](small_P, alpha=alpha, tolerance=1e-10)

    np.testing.assert_allclose(result.solution, expected, atol=1e-8)
    assert np.all(result.solution >= 0)
    assert np.isclose(result.solution.sum(), 1.0)
