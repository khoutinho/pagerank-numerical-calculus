"""E02 — Equivalência entre Jacobi e o Método das Potências. Responsável: Pessoa 2.

Pergunta: quando a diagonal da matriz de transição é nula, Jacobi e Potências
produzem as mesmas aproximações a cada iteração (mesmo vetor inicial)?

Quatro cenários:

1. Sem autolaços e sem dangling nodes → equivalência esperada (diag(P) = 0).
2. Com autolaços preservados → diferença possível.
3. Com dangling nodes → diferença possível (coluna uniforme preenche a diagonal).
4. Com ambos → diferença possível.

Executar a partir da raiz do repositório::

    python -m experiments.method_equivalence

Saídas:

- ``results/tables/e02_equivalence.csv``
- ``results/figures/e02_equivalence.png``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from src.graphs import relabel
from src.methods import jacobi, power
from src.pagerank import build_transition_matrix

ALPHA = 0.85
TOLERANCE = 1e-12
MAX_ITERATIONS = 200
SEED = 42

ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"


def graph_no_self_loops_no_dangling(n: int = 20, seed: int = SEED) -> nx.DiGraph:
    """Grafo dirigido regular o suficiente para que todo nó tenha saída ≥ 1."""
    rng = np.random.default_rng(seed)
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    # Ciclo hamiltoniano garante grau de saída ≥ 1 e ausência de dangling.
    for i in range(n):
        G.add_edge(i, (i + 1) % n)
    # Arestas extras sem autolaços.
    for _ in range(3 * n):
        u, v = rng.integers(0, n, size=2)
        if u != v:
            G.add_edge(int(u), int(v))
    return relabel(G)


def graph_with_self_loops(n: int = 20, seed: int = SEED) -> nx.DiGraph:
    G = graph_no_self_loops_no_dangling(n, seed=seed)
    # Autolaços em metade dos nós.
    for i in range(0, n, 2):
        G.add_edge(i, i)
    return G


def graph_with_dangling(n: int = 20, seed: int = SEED) -> nx.DiGraph:
    rng = np.random.default_rng(seed + 1)
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    for i in range(n - 3):
        G.add_edge(i, (i + 1) % (n - 3))
    for _ in range(2 * n):
        u = int(rng.integers(0, n - 3))
        v = int(rng.integers(0, n))
        if u != v:
            G.add_edge(u, v)
    # Nós n-3, n-2, n-1 ficam sem saída.
    return relabel(G)


def graph_with_both(n: int = 20, seed: int = SEED) -> nx.DiGraph:
    G = graph_with_dangling(n, seed=seed)
    for i in range(0, n // 2, 2):
        G.add_edge(i, i)
    return G


SCENARIOS: list[tuple[str, nx.DiGraph, bool]] = [
    ("sem_autolacos_sem_dangling", graph_no_self_loops_no_dangling(), False),
    ("com_autolacos", graph_with_self_loops(), True),
    ("com_dangling", graph_with_dangling(), False),
    ("com_ambos", graph_with_both(), True),
]


def run_scenario(
    name: str, G: nx.DiGraph, keep_self_loops: bool
) -> tuple[dict, list[float], list[float]]:
    P = build_transition_matrix(G, keep_self_loops=keep_self_loops)
    diag_norm = float(np.linalg.norm(np.diag(P), ord=1))
    dangling = int(np.sum(np.isclose(P, 1.0 / P.shape[0]).all(axis=0)))

    power_result = power.solve(
        P, alpha=ALPHA, tolerance=TOLERANCE, max_iterations=MAX_ITERATIONS
    )
    jacobi_result = jacobi.solve(
        P, alpha=ALPHA, tolerance=TOLERANCE, max_iterations=MAX_ITERATIONS
    )

    min_len = min(
        len(power_result.residual_history), len(jacobi_result.residual_history)
    )
    hist_power = power_result.residual_history[:min_len]
    hist_jacobi = jacobi_result.residual_history[:min_len]
    max_hist_diff = float(np.max(np.abs(np.array(hist_power) - np.array(hist_jacobi))))
    solution_diff = float(np.abs(power_result.solution - jacobi_result.solution).sum())
    equivalent = (
        power_result.iterations == jacobi_result.iterations
        and max_hist_diff < 1e-12
        and solution_diff < 1e-12
    )

    row = {
        "cenario": name,
        "nos": G.number_of_nodes(),
        "arestas": G.number_of_edges(),
        "keep_self_loops": keep_self_loops,
        "norma_l1_diagonal_P": diag_norm,
        "colunas_dangling_aproximadas": dangling,
        "iteracoes_potencias": power_result.iterations,
        "iteracoes_jacobi": jacobi_result.iterations,
        "residuo_potencias": power_result.residual,
        "residuo_jacobi": jacobi_result.residual,
        "max_diff_historico": max_hist_diff,
        "diff_solucao_l1": solution_diff,
        "equivalentes": equivalent,
    }
    return row, power_result.residual_history, jacobi_result.residual_history


def plot_histories(
    histories: dict[str, tuple[list[float], list[float]]], path: Path
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharey=False)
    axes = axes.ravel()
    for ax, (name, (h_power, h_jacobi)) in zip(axes, histories.items(), strict=True):
        ax.semilogy(h_power, label="Potências", marker="o", markersize=3)
        ax.semilogy(h_jacobi, label="Jacobi", marker="x", markersize=3, linestyle="--")
        ax.set_title(name.replace("_", " "))
        ax.set_xlabel("iteração")
        ax.set_ylabel("‖Ar − b‖₁")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("E02 — Resíduo por iteração: Potências vs Jacobi")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    rows: list[dict] = []
    histories: dict[str, tuple[list[float], list[float]]] = {}

    for name, G, keep_self_loops in SCENARIOS:
        row, h_power, h_jacobi = run_scenario(name, G, keep_self_loops)
        rows.append(row)
        histories[name] = (h_power, h_jacobi)
        status = "EQUIVALENTES" if row["equivalentes"] else "DIFERENTES"
        print(
            f"{name}: {status} | "
            f"diag‖P‖₁={row['norma_l1_diagonal_P']:.3e} | "
            f"max|Δhist|={row['max_diff_historico']:.3e}"
        )

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "e02_equivalence.csv", index=False)
    plot_histories(histories, FIGURES_DIR / "e02_equivalence.png")
    print()
    print(df.to_string(index=False))
    print(f"\nTabela: {TABLES_DIR / 'e02_equivalence.csv'}")
    print(f"Figura: {FIGURES_DIR / 'e02_equivalence.png'}")


if __name__ == "__main__":
    main()
