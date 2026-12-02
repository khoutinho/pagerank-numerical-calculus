"""Eliminação de Gauss com pivoteamento parcial (responsável: Pessoa 3).

STUB: ainda resolve o sistema com ``np.linalg.solve``. Substituir pela
implementação real seguindo o contrato de ``src.methods.base``.
"""

import numpy as np

from src.methods._stub import solve_with_numpy
from src.methods.base import SolverResult


def solve(
    P: np.ndarray,
    alpha: float = 0.85,
    tolerance: float = 1e-8,
    max_iterations: int = 10_000,
) -> SolverResult:
    return solve_with_numpy(P, alpha)
