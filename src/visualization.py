"""Gráficos e tabelas dos experimentos (responsável: Pessoa 4).

Todas as figuras seguem o mesmo padrão: uma cor e um marcador fixos por
método, para que o mesmo método seja reconhecível em todas as figuras, e
gravação em PNG com 150 dpi por :func:`save_figure`. As tabelas são gravadas
em CSV por :func:`save_table`.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

METHOD_LABELS = {
    "power": "Potências",
    "jacobi": "Jacobi",
    "gauss_seidel": "Gauss-Seidel",
    "gaussian_elimination": "Eliminação de Gauss",
}
METHOD_STYLES = {
    "power": {"color": "#2a6f97", "marker": "o"},
    "jacobi": {"color": "#e07a1f", "marker": "s", "linestyle": "--"},
    "gauss_seidel": {"color": "#3a9d5d", "marker": "^"},
    "gaussian_elimination": {"color": "#b23a48", "marker": "D"},
}
RESIDUAL_LABEL = "resíduo ‖Ar − b‖₁"


def method_label(name: str) -> str:
    return METHOD_LABELS.get(name, name)


def method_style(name: str) -> dict:
    return METHOD_STYLES.get(name, {"marker": "o"})


def save_figure(fig: Figure, path: Path) -> Path:
    """Grava ``fig`` em ``path`` (criando a pasta) e fecha a figura."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def save_table(table: pd.DataFrame, path: Path) -> Path:
    """Grava ``table`` em CSV em ``path`` (criando a pasta)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return path


def plot_residual_histories(
    histories: Mapping[str, Sequence[float]],
    ax: Axes,
    title: str = "",
) -> Axes:
    """Resíduo por iteração (escala log), uma curva por método."""
    for name, history in histories.items():
        ax.semilogy(
            history, label=method_label(name), markersize=3, **method_style(name)
        )
    ax.set_xlabel("iteração")
    ax.set_ylabel(RESIDUAL_LABEL)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    return ax


def plot_by_method(
    table: pd.DataFrame,
    x: str,
    y: str,
    ax: Axes,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str = "",
    logx: bool = False,
    logy: bool = False,
) -> Axes:
    """Uma curva ``y × x`` por método, a partir da coluna ``metodo`` de ``table``.

    Linhas com ``y`` vazio (por exemplo, iterações de método direto) são
    ignoradas.
    """
    for name, group in table.groupby("metodo", sort=False):
        group = group.dropna(subset=[y]).sort_values(x)
        if group.empty:
            continue
        ax.plot(
            group[x],
            group[y].astype(float),
            label=method_label(name),
            markersize=4,
            **method_style(name),
        )
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    return ax
