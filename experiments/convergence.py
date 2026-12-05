"""E03 — Convergência e influência do fator de amortecimento. Responsável: Pessoa 4.

Pergunta: como ``α`` afeta a velocidade de convergência dos métodos
iterativos e o próprio ranking?

Para o Método das Potências, o resíduo cai pelo menos por um fator ``α`` a
cada iteração, então o número de iterações fica abaixo de
``log(tolerância/resíduo_inicial)/log(α)`` (``cota_iteracoes_potencias``):
com ``α → 1`` a convergência fica muito lenta.
A ``taxa_observada`` é a razão média entre resíduos consecutivos na segunda
metade do histórico, comparável com ``α``.

Com ``α`` alto, o Método das Potências converge bem mais rápido que Jacobi e
Gauss-Seidel: como ``P`` é coluna-estocástica, ele mantém a soma de ``r`` em
1, e o erro não tem componente na direção que decai só com taxa ``α``. Jacobi
e Gauss-Seidel não preservam a soma, e a taxa deles fica presa em ``α``.

O ranking também depende de ``α``: ``intersecao_top10_vs_085`` conta quantos
nós do top-10 de cada ``α`` também estão no top-10 de ``α = 0,85``.

Executar a partir da raiz do repositório::

    python -m experiments.convergence

Saídas:

- ``results/tables/e03_convergence.csv``: uma linha por ``α`` e método.
- ``results/figures/e03_convergence.png``: resíduo por iteração com
  ``α = 0,85``, iterações × ``α`` e taxa observada × ``α``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from experiments.real_network import ranking
from src.graphs import load_email_eu_core
from src.methods import SOLVERS
from src.pagerank import build_transition_matrix, residual
from src.visualization import (
    plot_by_method,
    plot_residual_histories,
    save_figure,
    save_table,
)

ALPHAS = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99]
REFERENCE_ALPHA = 0.85
ITERATIVE_METHODS = ["power", "jacobi", "gauss_seidel"]
TOLERANCE = 1e-8
TOP_K = 10
ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"


def observed_rate(history: list[float]) -> float:
    """Razão média (geométrica) entre resíduos consecutivos na segunda metade
    do histórico. ``nan`` se houver menos de duas iterações nessa metade."""
    start = len(history) // 2
    steps = len(history) - 1 - start
    if steps < 2 or history[start] == 0:
        return float("nan")
    return (history[-1] / history[start]) ** (1 / steps)


def convergence_sweep(
    G: nx.DiGraph,
    alphas: list[float] = ALPHAS,
    methods: list[str] = ITERATIVE_METHODS,
    tolerance: float = TOLERANCE,
    k: int = TOP_K,
) -> tuple[pd.DataFrame, dict[str, list[float]]]:
    """Tabela por ``α`` e método e os históricos de resíduo com ``α = 0,85``."""
    P = build_transition_matrix(G)
    reference = SOLVERS["power"](P, alpha=REFERENCE_ALPHA, tolerance=1e-12)
    top_reference = set(ranking(reference.solution)[:k])

    uniform = np.full(P.shape[0], 1.0 / P.shape[0])

    rows = []
    histories = {}
    for alpha in alphas:
        initial_residual = residual(P, uniform, alpha)
        iteration_bound = int(
            np.ceil(np.log(tolerance / initial_residual) / np.log(alpha))
        )
        for name in methods:
            result = SOLVERS[name](P, alpha=alpha, tolerance=tolerance)
            if alpha == REFERENCE_ALPHA:
                histories[name] = result.residual_history
            top = set(ranking(result.solution)[:k])
            rows.append(
                {
                    "alpha": alpha,
                    "metodo": name,
                    "iteracoes": result.iterations,
                    "convergiu": result.converged,
                    "residuo": result.residual,
                    "taxa_observada": observed_rate(result.residual_history),
                    "cota_iteracoes_potencias": iteration_bound,
                    f"intersecao_top{k}_vs_085": len(top & top_reference),
                }
            )
    return pd.DataFrame(rows), histories


def plot_convergence(
    table: pd.DataFrame, histories: dict[str, list[float]], path: Path
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    plot_residual_histories(histories, axes[0], title=f"α = {REFERENCE_ALPHA}")
    plot_by_method(
        table,
        "alpha",
        "iteracoes",
        axes[1],
        xlabel="α",
        ylabel="iterações",
        title="Iterações até tolerância 1e-8",
        logy=True,
    )
    plot_by_method(
        table,
        "alpha",
        "taxa_observada",
        axes[2],
        xlabel="α",
        ylabel="razão entre resíduos consecutivos",
        title="Taxa de convergência observada",
    )
    axes[2].plot(ALPHAS, ALPHAS, color="gray", linestyle=":", label="y = α")
    axes[2].legend(fontsize=8)
    fig.suptitle("E03 — Convergência e fator de amortecimento (Email-Eu-core)")
    return save_figure(fig, path)


def main() -> None:
    table, histories = convergence_sweep(load_email_eu_core())
    table = table.astype({"iteracoes": "Int64"})

    save_table(table, TABLES_DIR / "e03_convergence.csv")
    plot_convergence(table, histories, FIGURES_DIR / "e03_convergence.png")

    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
