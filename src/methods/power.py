"""Método das Potências (responsável: Pessoa 1).

Itera ``r⁽ᵏ⁺¹⁾ = αPr⁽ᵏ⁾ + (1 − α)v`` a partir do vetor uniforme.

O passo da iteração é exatamente o resíduo do sistema linear:
``r⁽ᵏ⁺¹⁾ − r⁽ᵏ⁾ = −(Ar⁽ᵏ⁾ − b)``. Por isso, ``‖Ar⁽ᵏ⁾ − b‖₁`` sai da própria
iteração, sem uma multiplicação matriz-vetor extra; o valor coincide (até o
arredondamento) com ``src.pagerank.residual``.

Como ``P`` é coluna-estocástica, a soma de ``r`` se mantém igual a 1 até o
arredondamento, e o vetor **não** é renormalizado. Renormalizar quebraria a
equivalência exata com Jacobi quando a diagonal de ``P`` é nula.

Como ``‖Px‖₁ ≤ ‖x‖₁`` para ``P`` coluna-estocástica, o resíduo cai pelo menos
por um fator ``α`` a cada iteração.
"""

import numpy as np

from src.methods.base import SolverResult


def solve(
    P: np.ndarray,
    alpha: float = 0.85,
    tolerance: float = 1e-8,
    max_iterations: int = 10_000,
) -> SolverResult:
    n = P.shape[0]
    teleport = (1.0 - alpha) / n
    r = np.full(n, 1.0 / n)
    history: list[float] = []

    for k in range(max_iterations + 1):
        r_next = alpha * (P @ r) + teleport
        res = float(np.abs(r_next - r).sum())  # ‖Ar⁽ᵏ⁾ − b‖₁
        history.append(res)
        if res < tolerance:
            return SolverResult(r, k, res, history, converged=True)
        if k < max_iterations:
            r = r_next

    return SolverResult(r, max_iterations, history[-1], history, converged=False)
