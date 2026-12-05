"""E05 — Influência da tolerância na precisão. Responsável: Pessoa 3.

Pergunta: quanto a tolerância do critério de parada controla o erro
verdadeiro dos métodos iterativos, e a partir de qual tolerância o ranking
deixa de mudar?

O critério de parada mede o resíduo ``‖Ar − b‖₁``, não o erro
``‖r − r*‖₁``. Os dois se relacionam por ``r − r* = A⁻¹(Ar − b)`` e, como
``‖A⁻¹‖₁ ≤ 1/(1 − α)`` para ``P`` coluna-estocástica, o erro fica abaixo de
``resíduo/(1 − α)``. A coluna ``cota_erro`` registra esse limite. A solução
de referência ``r*`` vem de ``np.linalg.solve``; abaixo de ~1e-15 o próprio
arredondamento domina e a cota deixa de ser verificável.

A Eliminação de Gauss não entra: como método direto, ignora a tolerância.

Executar a partir da raiz do repositório::

    python -m experiments.tolerance

Saída:

- ``results/tables/e05_tolerance.csv``: para cada grafo, método iterativo e
  tolerância, iterações, convergência, resíduo, erro verdadeiro, cota do erro
  e se o top-10 coincide com o da referência.
- ``results/figures/e05_tolerance.png``: erro verdadeiro × tolerância e
  iterações × tolerância no Email-Eu-core.

O Kendall tau sobre todos os nós não é usado: há nós com PageRank
exatamente igual (por exemplo, todos os que não recebem links), e ruídos de
arredondamento desfazem esses empates em ordens diferentes, de modo que o
tau nunca chega a 1 mesmo com a solução correta.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from experiments.real_network import ranking
from src.graphs import load_email_eu_core, random_graph
from src.methods import SOLVERS
from src.pagerank import build_linear_system, build_transition_matrix
from src.visualization import plot_by_method, save_figure, save_table

ALPHA = 0.85
TOLERANCES = [10.0**-e for e in range(2, 19)]
ITERATIVE_METHODS = ["power", "jacobi", "gauss_seidel"]
TOP_K = 10
ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"


def tolerance_graphs() -> dict[str, nx.DiGraph]:
    return {
        "aleatorio_n1000": random_graph(1000, 5, seed=5),
        "email_eu_core": load_email_eu_core(),
    }


def tolerance_sweep(
    G: nx.DiGraph,
    tolerances: list[float] = TOLERANCES,
    methods: list[str] = ITERATIVE_METHODS,
    alpha: float = ALPHA,
    k: int = TOP_K,
) -> list[dict]:
    """Uma linha por método e tolerância, comparando com a solução direta."""
    P = build_transition_matrix(G)
    A, b = build_linear_system(P, alpha)
    reference = np.linalg.solve(A, b)
    top_reference = ranking(reference)[:k]

    rows = []
    for name in methods:
        for tolerance in tolerances:
            result = SOLVERS[name](P, alpha=alpha, tolerance=tolerance)
            r = result.solution
            rows.append(
                {
                    "metodo": name,
                    "tolerancia": tolerance,
                    "iteracoes": result.iterations,
                    "convergiu": result.converged,
                    "residuo": result.residual,
                    "erro_l1": np.abs(r - reference).sum(),
                    "cota_erro": result.residual / (1.0 - alpha),
                    f"mesmo_top{k}": bool(
                        np.array_equal(ranking(r)[:k], top_reference)
                    ),
                }
            )
    return rows


def plot_tolerance(table: pd.DataFrame, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    plot_by_method(
        table,
        "tolerancia",
        "erro_l1",
        axes[0],
        xlabel="tolerância",
        ylabel="erro verdadeiro ‖r − r*‖₁",
        title="Erro verdadeiro",
        logx=True,
        logy=True,
    )
    axes[0].plot(TOLERANCES, TOLERANCES, color="gray", linestyle=":", label="y = x")
    axes[0].invert_xaxis()
    axes[0].legend(fontsize=8)
    plot_by_method(
        table,
        "tolerancia",
        "iteracoes",
        axes[1],
        xlabel="tolerância",
        ylabel="iterações",
        title="Custo",
        logx=True,
        logy=True,
    )
    axes[1].invert_xaxis()
    fig.suptitle("E05 — Influência da tolerância (Email-Eu-core)")
    return save_figure(fig, path)


def main() -> None:
    rows = []
    for graph_name, G in tolerance_graphs().items():
        for row in tolerance_sweep(G):
            rows.append({"grafo": graph_name, **row})
    table = pd.DataFrame(rows).astype({"iteracoes": "Int64"})

    save_table(table, TABLES_DIR / "e05_tolerance.csv")
    plot_tolerance(
        table[table["grafo"] == "email_eu_core"], FIGURES_DIR / "e05_tolerance.png"
    )

    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
