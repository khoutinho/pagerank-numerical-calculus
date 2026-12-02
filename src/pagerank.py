"""Formulação do PageRank como sistema linear.

Convenção do projeto: ``P`` é **coluna-estocástica**, isto é,
``P[i, j] = 1/d_j`` se existe link ``j → i``, e cada coluna soma 1.
Páginas sem links de saída já chegam aqui com a coluna uniforme ``1/n``.
O vetor de teleportação ``v`` é sempre uniforme (``1/n``).

O PageRank ``r`` satisfaz ``r = αPr + (1 − α)v``, ou seja, ``Ar = b`` com
``A = I − αP`` e ``b = (1 − α)v``.
"""

import numpy as np


def build_linear_system(P: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Monta ``A = I − αP`` e ``b = (1 − α)v`` a partir da matriz de transição."""
    n = P.shape[0]
    A = np.eye(n) - alpha * P
    b = np.full(n, (1.0 - alpha) / n)
    return A, b


def residual(P: np.ndarray, r: np.ndarray, alpha: float) -> float:
    """Resíduo ``‖Ar − b‖₁``, calculado sem montar ``A``.

    É o critério de parada comum a todos os métodos: todo solver deve usar
    esta função para que a comparação entre eles seja justa.
    """
    n = P.shape[0]
    return float(np.abs(r - alpha * (P @ r) - (1.0 - alpha) / n).sum())
