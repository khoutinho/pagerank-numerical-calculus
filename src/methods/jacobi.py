"""Método de Jacobi (responsável: Pessoa 2).

Resolve ``Ar = b`` com ``A = I − αP`` e ``b = (1 − α)v`` pela iteração

    rᵢ⁽ᵏ⁺¹⁾ = (bᵢ − ∑ⱼ≠ᵢ aᵢⱼ rⱼ⁽ᵏ⁾) / aᵢᵢ.

Em forma vetorial, com ``D = diag(A)``:

    r⁽ᵏ⁺¹⁾ = D⁻¹ (b − (A − D) r⁽ᵏ⁾)
           = (b + α (P r⁽ᵏ⁾ − diag(P) ⊙ r⁽ᵏ⁾)) / (1 − α diag(P)).

Quando a diagonal de ``P`` é nula, ``D = I`` e a atualização coincide com a
do Método das Potências: ``r⁽ᵏ⁺¹⁾ = α P r⁽ᵏ⁾ + (1 − α) v``.
"""

import numpy as np

from src.methods.base import SolverResult
from src.pagerank import residual


def solve(
    P: np.ndarray,
    alpha: float = 0.85,
    tolerance: float = 1e-8,
    max_iterations: int = 10_000,
) -> SolverResult:
    n = P.shape[0]
    diag_P = np.diag(P).copy()
    diag_A = 1.0 - alpha * diag_P
    b = np.full(n, (1.0 - alpha) / n)
    r = np.full(n, 1.0 / n)
    history: list[float] = []

    for k in range(max_iterations + 1):
        res = residual(P, r, alpha)
        history.append(res)
        if res < tolerance:
            return SolverResult(r, k, res, history, converged=True)
        if k < max_iterations:
            Pr = P @ r
            r = (b + alpha * (Pr - diag_P * r)) / diag_A

    return SolverResult(r, max_iterations, history[-1], history, converged=False)
