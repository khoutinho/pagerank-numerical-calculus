"""Método de Gauss-Seidel (responsável: Pessoa 2).

Resolve ``Ar = b`` com ``A = I − αP`` e ``b = (1 − α)v`` pela iteração

    rᵢ⁽ᵏ⁺¹⁾ = (1 / aᵢᵢ) (bᵢ − ∑ⱼ<ᵢ aᵢⱼ rⱼ⁽ᵏ⁺¹⁾ − ∑ⱼ>ᵢ aᵢⱼ rⱼ⁽ᵏ⁾),

isto é, usa imediatamente os componentes já atualizados na mesma varredura.
Como ``aᵢⱼ = −α Pᵢⱼ`` (i ≠ j) e ``aᵢᵢ = 1 − α Pᵢᵢ``,

    rᵢ⁽ᵏ⁺¹⁾ = (bᵢ + α ∑ⱼ≠ᵢ Pᵢⱼ rⱼ) / (1 − α Pᵢᵢ),

onde ``rⱼ`` já é o valor novo para ``j < i``.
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
            return SolverResult(r.copy(), k, res, history, converged=True)
        if k < max_iterations:
            for i in range(n):
                s = alpha * (P[i] @ r - diag_P[i] * r[i])
                r[i] = (b[i] + s) / diag_A[i]

    return SolverResult(r.copy(), max_iterations, history[-1], history, converged=False)
