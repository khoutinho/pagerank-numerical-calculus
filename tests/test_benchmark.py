import numpy as np
import pandas as pd
import pytest

from src.benchmark import benchmark, measure
from src.methods import SOLVERS
from src.methods.base import SolverResult


def test_measure_repeats_and_reports_times(small_P):
    m = measure(SOLVERS["power"], small_P, repeats=4)

    assert len(m.times) == 4
    assert all(t > 0 for t in m.times)
    assert m.min_time <= m.median_time
    assert m.result.converged


def test_measure_detects_modified_input(small_P):
    def bad_solver(P, alpha=0.85, tolerance=1e-8, max_iterations=10_000):
        P[0, 0] = 1.0
        return SolverResult(np.zeros(len(P)), None, 0.0)

    with pytest.raises(AssertionError):
        measure(bad_solver, small_P, repeats=1)
    assert small_P[0, 0] == 0.0


def test_measure_rejects_zero_repeats(small_P):
    with pytest.raises(ValueError):
        measure(SOLVERS["power"], small_P, repeats=0)


def test_benchmark_covers_all_methods(small_P):
    table = benchmark(small_P, repeats=1)

    assert list(table["metodo"]) == list(SOLVERS)
    direct = table.set_index("metodo").loc["gaussian_elimination"]
    assert pd.isna(direct["iteracoes"])
    assert pd.isna(direct["tempo_por_iteracao_s"])
    iterative = table[table["metodo"] != "gaussian_elimination"]
    assert (iterative["tempo_por_iteracao_s"] > 0).all()
    assert (table["residuo"] < 1e-8).all()
