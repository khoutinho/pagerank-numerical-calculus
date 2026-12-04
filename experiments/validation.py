"""E01 — Validação numérica dos quatro métodos. Responsável: Pessoa 3.

Pergunta: os quatro métodos calculam o mesmo PageRank que as referências
externas? Cada método é comparado com ``np.linalg.solve`` aplicado a
``Ar = b`` e com ``nx.pagerank``.

O ``nx.pagerank`` recebe o grafo **sem autolaços**, porque a matriz de
transição do projeto os descarta; com eles, a diferença no Email-Eu-core
passa de 0,1 em norma 1. A diferença que resta para o NetworkX vem do seu
critério de parada próprio.

Executar a partir da raiz do repositório::

    python -m experiments.validation

Saída:

- ``results/tables/e01_validation.csv``: para cada grafo e método, erros
  em relação às duas referências, resíduo, iterações, soma e mínimo do vetor
  e se o top-10 coincide com o da referência NumPy.
"""

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from experiments.real_network import ranking
from src.graphs import example_graph, load_email_eu_core, random_graph
from src.methods import SOLVERS
from src.pagerank import build_linear_system, build_transition_matrix

ALPHA = 0.85
TOLERANCE = 1e-10
NETWORKX_TOLERANCE = 1e-12
TOP_K = 10
TABLES_DIR = Path(__file__).resolve().parent.parent / "results" / "tables"


def validation_graphs() -> dict[str, nx.DiGraph]:
    return {
        "exemplo": example_graph(),
        "aleatorio_n100": random_graph(100, 5, seed=1),
        "aleatorio_n500": random_graph(500, 5, seed=2),
        "email_eu_core": load_email_eu_core(),
    }


def networkx_pagerank(G: nx.DiGraph, alpha: float = ALPHA) -> np.ndarray:
    """PageRank do NetworkX como vetor, com o grafo sem autolaços."""
    H = G.copy()
    H.remove_edges_from(list(nx.selfloop_edges(H)))
    pr = nx.pagerank(H, alpha=alpha, tol=NETWORKX_TOLERANCE)
    return np.array([pr[i] for i in range(len(H))])


def validate(
    G: nx.DiGraph, alpha: float = ALPHA, tolerance: float = TOLERANCE, k: int = TOP_K
) -> list[dict]:
    """Uma linha por método registrado, comparando-o com NumPy e NetworkX."""
    P = build_transition_matrix(G)
    A, b = build_linear_system(P, alpha)
    reference = np.linalg.solve(A, b)
    reference_nx = networkx_pagerank(G, alpha)
    top_reference = ranking(reference)[:k]

    rows = []
    for name, solve in SOLVERS.items():
        result = solve(P, alpha=alpha, tolerance=tolerance)
        r = result.solution
        rows.append(
            {
                "metodo": name,
                "erro_l1_numpy": np.abs(r - reference).sum(),
                "erro_max_numpy": np.abs(r - reference).max(),
                "erro_l1_networkx": np.abs(r - reference_nx).sum(),
                "erro_max_networkx": np.abs(r - reference_nx).max(),
                "residuo": result.residual,
                "iteracoes": result.iterations,
                "convergiu": result.converged,
                "soma": r.sum(),
                "minimo": r.min(),
                f"mesmo_top{k}": bool(np.array_equal(ranking(r)[:k], top_reference)),
            }
        )
    return rows


def main() -> None:
    rows = []
    for graph_name, G in validation_graphs().items():
        for row in validate(G):
            rows.append({"grafo": graph_name, "nos": len(G), **row})
    table = pd.DataFrame(rows).astype({"iteracoes": "Int64"})

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES_DIR / "e01_validation.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
