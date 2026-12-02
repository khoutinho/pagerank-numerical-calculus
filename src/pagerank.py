"""Formulação do PageRank como sistema linear.

Convenção do projeto: ``P`` é **coluna-estocástica**, isto é,
``P[i, j] = 1/d_j`` se existe link ``j → i``, e cada coluna soma 1.
Páginas sem links de saída já chegam aqui com a coluna uniforme ``1/n``.
O vetor de teleportação ``v`` é sempre uniforme (``1/n``).

O PageRank ``r`` satisfaz ``r = αPr + (1 − α)v``, ou seja, ``Ar = b`` com
``A = I − αP`` e ``b = (1 − α)v``.
"""

import networkx as nx
import numpy as np


def build_transition_matrix(G: nx.DiGraph, keep_self_loops: bool = False) -> np.ndarray:
    """Matriz de transição coluna-estocástica ``P`` (densa, float64) do grafo.

    ``G`` deve ter nós ``0..n-1`` (como os grafos de ``src.graphs``).
    Autolaços são descartados, a menos que ``keep_self_loops=True``.
    Páginas sem links de saída recebem a coluna uniforme ``1/n``; por isso,
    a diagonal de ``P`` pode ser não nula mesmo sem autolaços.
    """
    n = G.number_of_nodes()
    if set(G.nodes) != set(range(n)):
        raise ValueError("os nós de G devem ser 0..n-1; use src.graphs.relabel")

    # adjacency[j, i] = 1 se j → i; transpor dá a convenção coluna-estocástica.
    adjacency = nx.to_numpy_array(G, nodelist=range(n), weight=None, dtype=np.float64)
    if not keep_self_loops:
        np.fill_diagonal(adjacency, 0.0)
    P = np.ascontiguousarray(adjacency.T)

    out_degree = P.sum(axis=0)
    dangling = out_degree == 0
    P[:, ~dangling] /= out_degree[~dangling]
    P[:, dangling] = 1.0 / n
    return P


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
