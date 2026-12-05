"""Infraestrutura de benchmark dos métodos (responsável: Pessoa 4).

O tempo de execução não faz parte de ``SolverResult``: ele é medido aqui, em
volta da chamada a ``solve``. Cada medição roda o método ``repeats`` vezes
sobre uma cópia de ``P`` e guarda a **mediana** e o mínimo dos tempos; a
mediana é menos sensível a interferências do sistema operacional.
"""

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.methods import SOLVERS
from src.methods.base import Solver, SolverResult


@dataclass
class Measurement:
    result: SolverResult
    times: list[float]

    @property
    def median_time(self) -> float:
        return float(np.median(self.times))

    @property
    def min_time(self) -> float:
        return min(self.times)


def measure(
    solve: Solver,
    P: np.ndarray,
    alpha: float = 0.85,
    tolerance: float = 1e-8,
    max_iterations: int = 10_000,
    repeats: int = 3,
) -> Measurement:
    """Roda ``solve`` ``repeats`` vezes e devolve o último resultado e os tempos.

    Cada execução recebe uma cópia de ``P``; lança ``AssertionError`` se o
    método alterar a matriz de entrada.
    """
    if repeats < 1:
        raise ValueError("repeats deve ser ≥ 1")
    times = []
    for _ in range(repeats):
        P_copy = P.copy()
        started = time.perf_counter()
        result = solve(
            P_copy, alpha=alpha, tolerance=tolerance, max_iterations=max_iterations
        )
        times.append(time.perf_counter() - started)
        assert np.array_equal(P_copy, P), "o método modificou a matriz de entrada"
    return Measurement(result, times)


def benchmark(
    P: np.ndarray,
    methods: list[str] | None = None,
    alpha: float = 0.85,
    tolerance: float = 1e-8,
    max_iterations: int = 10_000,
    repeats: int = 3,
) -> pd.DataFrame:
    """Mede os métodos de ``SOLVERS`` (todos, por padrão) sobre a mesma ``P``.

    Uma linha por método, com tempos, iterações, resíduo e convergência.
    ``tempo_por_iteracao_s`` fica vazio para métodos diretos.
    """
    rows = []
    for name in methods or list(SOLVERS):
        m = measure(SOLVERS[name], P, alpha, tolerance, max_iterations, repeats)
        iterations = m.result.iterations
        rows.append(
            {
                "metodo": name,
                "tempo_mediano_s": m.median_time,
                "tempo_minimo_s": m.min_time,
                "repeticoes": repeats,
                "iteracoes": iterations,
                "tempo_por_iteracao_s": (
                    m.median_time / iterations if iterations else None
                ),
                "residuo": m.result.residual,
                "convergiu": m.result.converged,
            }
        )
    return pd.DataFrame(rows).astype({"iteracoes": "Int64"})
