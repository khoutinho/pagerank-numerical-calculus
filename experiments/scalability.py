"""E04 — Escalabilidade e desempenho dos métodos. Responsável: Pessoa 4.

Pergunta: como o tempo de cada método cresce com o número de páginas ``n``?

Com ``P`` densa, a Eliminação de Gauss custa ``O(n³)`` e cada iteração dos
métodos iterativos custa ``O(n²)`` (uma multiplicação matriz-vetor). Em grafos
de Erdős–Rényi com grau médio fixo, o número de iterações quase não depende
de ``n``, então os iterativos crescem como ``O(n²)``. O expoente observado é a
inclinação da reta ``log(tempo) × log(n)``, ajustada para ``n ≥ 500`` (abaixo
disso o tempo é dominado por custos fixos do Python).

Executar a partir da raiz do repositório::

    python -m experiments.scalability

Leva alguns minutos: a Eliminação de Gauss com ``n = 3000`` leva ~20 s por
repetição.

Saídas:

- ``results/tables/e04_scalability.csv``: uma linha por ``n`` e método.
- ``results/tables/e04_exponents.csv``: expoente observado por método.
- ``results/figures/e04_scalability.png``: tempo × ``n`` e tempo por
  iteração × ``n``, em escala log-log.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.benchmark import benchmark
from src.graphs import random_graph
from src.pagerank import build_transition_matrix
from src.visualization import plot_by_method, save_figure, save_table

SIZES = [100, 200, 500, 1000, 2000, 3000]
AVG_OUT_DEGREE = 5
SEED = 0
REPEATS = 3
FIT_MIN_N = 500
ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"


def scalability_sweep(sizes: list[int] = SIZES, repeats: int = REPEATS) -> pd.DataFrame:
    """Benchmark de todos os métodos em grafos aleatórios de cada tamanho."""
    tables = []
    for n in sizes:
        P = build_transition_matrix(random_graph(n, AVG_OUT_DEGREE, seed=SEED))
        table = benchmark(P, repeats=repeats)
        table.insert(0, "n", n)
        tables.append(table)
        print(f"n = {n} concluído")
    return pd.concat(tables, ignore_index=True)


def fit_exponents(table: pd.DataFrame, min_n: int = FIT_MIN_N) -> pd.DataFrame:
    """Inclinação de ``log(tempo_mediano_s) × log(n)`` por método, com ``n ≥ min_n``."""
    rows = []
    for name, group in table[table["n"] >= min_n].groupby("metodo", sort=False):
        slope, _ = np.polyfit(np.log(group["n"]), np.log(group["tempo_mediano_s"]), 1)
        rows.append({"metodo": name, "expoente_observado": slope, "n_minimo": min_n})
    return pd.DataFrame(rows)


def plot_scalability(table: pd.DataFrame, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    plot_by_method(
        table,
        "n",
        "tempo_mediano_s",
        axes[0],
        xlabel="n (páginas)",
        ylabel="tempo mediano (s)",
        title="Tempo total",
        logx=True,
        logy=True,
    )
    plot_by_method(
        table,
        "n",
        "tempo_por_iteracao_s",
        axes[1],
        xlabel="n (páginas)",
        ylabel="tempo por iteração (s)",
        title="Tempo por iteração (métodos iterativos)",
        logx=True,
        logy=True,
    )
    fig.suptitle(
        f"E04 — Escalabilidade (Erdős–Rényi, grau médio {AVG_OUT_DEGREE}, P densa)"
    )
    return save_figure(fig, path)


def main() -> None:
    table = scalability_sweep()
    exponents = fit_exponents(table)

    save_table(table, TABLES_DIR / "e04_scalability.csv")
    save_table(exponents, TABLES_DIR / "e04_exponents.csv")
    plot_scalability(table, FIGURES_DIR / "e04_scalability.png")

    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table.to_string(index=False))
        print()
        print(exponents.to_string(index=False))


if __name__ == "__main__":
    main()
