"""Implementação provisória usada enquanto os métodos reais não existem.

Resolve ``Ar = b`` com ``np.linalg.solve`` para que a infraestrutura de
benchmark e os experimentos possam ser desenvolvidos em paralelo. Cada método
deixa de usar este módulo quando for implementado; quando nenhum usar mais,
ele deve ser apagado.
"""

import numpy as np

from src.methods.base import SolverResult
from src.pagerank import build_linear_system, residual


def solve_with_numpy(P: np.ndarray, alpha: float) -> SolverResult:
    A, b = build_linear_system(P, alpha)
    r = np.linalg.solve(A, b)
    return SolverResult(solution=r, iterations=None, residual=residual(P, r, alpha))
