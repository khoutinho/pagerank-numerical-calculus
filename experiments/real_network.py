"""E06 — Aplicação em uma rede real (Email-Eu-core). Responsável: Pessoa 1.

Pergunta: o ranking por PageRank difere do ranking por número de links
recebidos? Se sim, contar links não basta para medir importância.

O PageRank de referência é calculado pelo Método das Potências. O grau de
entrada ignora autolaços, para ser coerente com a matriz de transição, que
também os descarta. Empates nos rankings são desfeitos pelo menor índice de nó.

Além da comparação PageRank × grau, este experimento:

- mede os quatro métodos registrados em ``SOLVERS`` sobre a rede real;
- gera o subgrafo induzido pelos 20 nós de maior PageRank.

Executar a partir da raiz do repositório::

    python -m experiments.real_network

Saídas:

- ``results/tables/e06_top10.csv``: top-10 pelos dois critérios, lado a lado.
- ``results/tables/e06_summary.csv``: dados da rede, convergência,
  Kendall tau-b (todos os nós) e interseção dos dois top-10.
- ``results/tables/e06_methods.csv``: comparação dos quatro métodos.
- ``results/figures/e06_top20_subgraph.png``: subgrafo dos top-20.
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from src.graphs import load_email_eu_core
from src.methods import SOLVERS
from src.pagerank import build_transition_matrix, residual

ALPHA = 0.85
TOP_K = 10
TOP_SUBGRAPH = 20
ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"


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


def compare_methods(
    G: nx.DiGraph, alpha: float = ALPHA, reference: str = "power"
) -> pd.DataFrame:
    """Compara todos os métodos em ``SOLVERS`` sobre a mesma matriz ``P``.

    O tempo é medido externamente (fora de ``solve``), conforme o contrato.
    A solução de ``reference`` serve de referência para o erro L1.
    """
    P = build_transition_matrix(G)
    ref_result = SOLVERS[reference](P, alpha=alpha)
    ref = ref_result.solution

    rows: list[dict] = []
    for name, solver in SOLVERS.items():
        P_copy = P.copy()
        started = time.perf_counter()
        result = solver(P_copy, alpha=alpha)
        elapsed = time.perf_counter() - started

        rows.append(
            {
                "metodo": name,
                "tempo_s": elapsed,
                "iteracoes": result.iterations,
                "residuo": result.residual,
                "residuo_compartilhado": residual(P, result.solution, alpha),
                "convergiu": result.converged,
                "erro_l1_vs_referencia": float(np.abs(result.solution - ref).sum()),
                "soma": float(result.solution.sum()),
                "historico_len": len(result.residual_history),
            }
        )
        assert np.array_equal(P_copy, P), f"{name} modificou a matriz de entrada"

    return pd.DataFrame(rows)


def top_nodes_subgraph(
    G: nx.DiGraph, scores: np.ndarray, k: int = TOP_SUBGRAPH
) -> nx.DiGraph:
    """Subgrafo induzido pelos ``k`` nós de maior pontuação, com labels originais."""
    nodes = ranking(scores)[:k]
    H = G.subgraph(nodes).copy()
    return H


def plot_top_subgraph(
    G: nx.DiGraph,
    scores: np.ndarray,
    path: Path,
    k: int = TOP_SUBGRAPH,
) -> nx.DiGraph:
    """Desenha o subgrafo dos ``k`` nós mais relevantes e grava ``path``."""
    H = top_nodes_subgraph(G, scores, k=k)
    labels = {n: str(G.nodes[n]["label"]) for n in H.nodes}
    node_sizes = [2_500 * scores[n] / scores.max() + 200 for n in H.nodes]

    pos = nx.spring_layout(H, seed=42, k=1.4 / max(np.sqrt(H.number_of_nodes()), 1))
    fig, ax = plt.subplots(figsize=(10, 8))
    nx.draw_networkx_nodes(
        H, pos, ax=ax, node_size=node_sizes, node_color="#2a6f97", alpha=0.9
    )
    nx.draw_networkx_edges(
        H,
        pos,
        ax=ax,
        arrows=True,
        arrowsize=12,
        edge_color="#89b0c4",
        alpha=0.55,
        width=0.8,
        node_size=node_sizes,
    )
    nx.draw_networkx_labels(
        H, pos, labels=labels, ax=ax, font_size=8, font_color="white"
    )
    ax.set_title(f"E06 — Subgrafo dos {k} nós com maior PageRank (Email-Eu-core)")
    ax.axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return H


def main() -> None:
    G = load_email_eu_core()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    top, summary = compare_rankings(G)
    top.to_csv(TABLES_DIR / "e06_top10.csv", index=False)
    pd.DataFrame([summary]).to_csv(TABLES_DIR / "e06_summary.csv", index=False)

    print(top.to_string(index=False))
    print()
    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nComparando métodos...")
    methods = compare_methods(G)
    methods.to_csv(TABLES_DIR / "e06_methods.csv", index=False)
    print(methods.to_string(index=False))

    P = build_transition_matrix(G)
    pagerank = SOLVERS["power"](P, alpha=ALPHA).solution
    figure_path = FIGURES_DIR / "e06_top20_subgraph.png"
    H = plot_top_subgraph(G, pagerank, figure_path)
    print(
        f"\nSubgrafo top-{TOP_SUBGRAPH}: "
        f"{H.number_of_nodes()} nós, {H.number_of_edges()} arestas"
    )
    print(f"Figura: {figure_path}")
    print(f"Tabela métodos: {TABLES_DIR / 'e06_methods.csv'}")


if __name__ == "__main__":
    main()
