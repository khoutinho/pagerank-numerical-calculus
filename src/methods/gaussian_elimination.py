"""Eliminação de Gauss com pivoteamento parcial (responsável: Pessoa 3).

Resolve ``Ar = b`` diretamente: a eliminação leva ``A`` à forma triangular
superior e a substituição regressiva calcula ``r``. O custo é ``O(n³)``.

Na coluna ``k``, o pivô é o elemento de maior módulo entre as linhas
``k..n-1``. Para ``A = I − αP`` com ``P`` coluna-estocástica, ``A`` é
estritamente diagonal dominante por colunas (``1 − αP[j, j] > α(1 − P[j, j])``),
propriedade preservada pela eliminação; por isso o pivô já está na diagonal e
nenhuma troca de linhas acontece. O pivoteamento continua necessário em
:func:`solve_linear_system`, que serve para qualquer matriz.

Como método direto, segue o contrato de ``src.methods.base``:
``iterations=None``, ``residual_history=[]`` e ``converged=None``, ignorando
``tolerance`` e ``max_iterations``.
"""

import numpy as np

from src.methods.base import SolverResult
from src.pagerank import build_linear_system, residual


def solve_linear_system(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Resolve ``Ax = b`` por eliminação de Gauss com pivoteamento parcial.

    Não altera ``A`` nem ``b``. Lança ``np.linalg.LinAlgError`` se ``A`` for
    singular (pivô nulo).
    """
    n = A.shape[0]
    # Matriz aumentada [A | b]: as trocas e as operações de linha valem para os dois.
    M = np.hstack([A.astype(np.float64), b.astype(np.float64).reshape(-1, 1)])

    for k in range(n):
        pivot_row = k + int(np.argmax(np.abs(M[k:, k])))
        if M[pivot_row, k] == 0.0:
            raise np.linalg.LinAlgError("matriz singular")
        if pivot_row != k:
            M[[k, pivot_row]] = M[[pivot_row, k]]

        multipliers = M[k + 1 :, k] / M[k, k]
        M[k + 1 :, k:] -= np.outer(multipliers, M[k, k:])

    x = np.empty(n)
    for i in range(n - 1, -1, -1):
        x[i] = (M[i, n] - M[i, i + 1 : n] @ x[i + 1 :]) / M[i, i]
    return x


def solve(
    P: np.ndarray,
    alpha: float = 0.85,
    tolerance: float = 1e-8,
    max_iterations: int = 10_000,
) -> SolverResult:
    A, b = build_linear_system(P, alpha)
    r = solve_linear_system(A, b)
    return SolverResult(solution=r, iterations=None, residual=residual(P, r, alpha))
