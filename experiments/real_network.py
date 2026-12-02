"""E06 — Aplicação em uma rede real (Email-Eu-core). Responsável: Pessoa 1.

Pergunta: o ranking por PageRank difere do ranking por número de links
recebidos? Se sim, contar links não basta para medir importância.

O PageRank é calculado pelo Método das Potências. O grau de entrada ignora
autolaços, para ser coerente com a matriz de transição, que também os descarta.
Empates nos rankings são desfeitos pelo menor índice de nó.

Executar a partir da raiz do repositório::

    python -m experiments.real_network

Saídas:

- ``results/tables/e06_top10.csv``: top-10 pelos dois critérios, lado a lado.
- ``results/tables/e06_summary.csv``: dados da rede, convergência,
  Kendall tau-b (todos os nós) e interseção dos dois top-10.

Pendente (depende da infraestrutura da Pessoa 4): tabela comparando os quatro
métodos e figura do subgrafo dos top-20.
"""

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from src.graphs import load_email_eu_core
from src.methods import SOLVERS
from src.pagerank import build_transition_matrix

ALPHA = 0.85
TOP_K = 10
TABLES_DIR = Path(__file__).resolve().parent.parent / "results" / "tables"


def in_degree_without_self_loops(G: nx.DiGraph) -> np.ndarray:
    degree = np.zeros(G.number_of_nodes(), dtype=int)
    for u, v in G.edges:
        if u != v:
            degree[v] += 1
    return degree


def ranking(scores: np.ndarray) -> np.ndarray:
    """Índices dos nós em ordem decrescente de ``scores``; empate → menor índice."""
    return np.lexsort((np.arange(len(scores)), -scores))


def positions(order: np.ndarray) -> np.ndarray:
    """Posição (a partir de 1) de cada nó no ranking ``order``."""
    pos = np.empty_like(order)
    pos[order] = np.arange(1, len(order) + 1)
    return pos


def compare_rankings(
    G: nx.DiGraph, alpha: float = ALPHA, k: int = TOP_K
) -> tuple[pd.DataFrame, dict]:
    """Compara o ranking por PageRank com o ranking por grau de entrada."""
    P = build_transition_matrix(G)
    result = SOLVERS["power"](P, alpha=alpha)
    pagerank = result.solution
    in_degree = in_degree_without_self_loops(G)

    by_pagerank, by_in_degree = ranking(pagerank), ranking(in_degree)
    pos_pagerank, pos_in_degree = positions(by_pagerank), positions(by_in_degree)
    labels = np.array([G.nodes[i]["label"] for i in range(len(G))])

    top_pr, top_in = by_pagerank[:k], by_in_degree[:k]
    top = pd.DataFrame(
        {
            "posicao": np.arange(1, k + 1),
            "pagerank_no": labels[top_pr],
            "pagerank": pagerank[top_pr],
            "pagerank_no_grau_entrada": in_degree[top_pr],
            "pagerank_no_posicao_por_grau": pos_in_degree[top_pr],
            "grau_no": labels[top_in],
            "grau_entrada": in_degree[top_in],
            "grau_no_posicao_por_pagerank": pos_pagerank[top_in],
        }
    )

    tau = kendalltau(pagerank, in_degree)  # variante tau-b (trata empates)
    summary = {
        "nos": G.number_of_nodes(),
        "arestas": G.number_of_edges(),
        "autolacos": nx.number_of_selfloops(G),
        "sem_links_de_saida": sum(
            all(v == u for v in G.successors(u)) for u in G.nodes
        ),
        "alpha": alpha,
        "iteracoes": result.iterations,
        "residuo": result.residual,
        "convergiu": result.converged,
        "kendall_tau_b": tau.statistic,
        "kendall_p_valor": tau.pvalue,
        f"intersecao_top{k}": len(set(top_pr) & set(top_in)),
    }
    return top, summary


def main() -> None:
    top, summary = compare_rankings(load_email_eu_core())

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    top.to_csv(TABLES_DIR / "e06_top10.csv", index=False)
    pd.DataFrame([summary]).to_csv(TABLES_DIR / "e06_summary.csv", index=False)

    print(top.to_string(index=False))
    print()
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
