import matplotlib.pyplot as plt
import pandas as pd

from src.visualization import (
    method_label,
    plot_by_method,
    plot_residual_histories,
    save_figure,
    save_table,
)


def test_plot_residual_histories_one_curve_per_method(tmp_path):
    fig, ax = plt.subplots()

    plot_residual_histories({"power": [1, 0.1, 0.01], "jacobi": [1, 0.2]}, ax)
    path = save_figure(fig, tmp_path / "sub" / "fig.png")

    assert [line.get_label() for line in ax.get_lines()] == ["Potências", "Jacobi"]
    assert path.exists() and path.stat().st_size > 0


def test_plot_by_method_skips_missing_values():
    table = pd.DataFrame(
        {
            "metodo": ["power", "power", "gaussian_elimination"],
            "n": [10, 20, 10],
            "iteracoes": pd.array([5, 6, pd.NA], dtype="Int64"),
        }
    )
    fig, ax = plt.subplots()

    plot_by_method(table, "n", "iteracoes", ax, logy=True)

    assert [line.get_label() for line in ax.get_lines()] == ["Potências"]
    assert ax.get_yscale() == "log"
    plt.close(fig)


def test_save_table_writes_csv(tmp_path):
    table = pd.DataFrame({"metodo": ["power"], "tempo": [0.1]})

    path = save_table(table, tmp_path / "t" / "tabela.csv")

    pd.testing.assert_frame_equal(pd.read_csv(path), table)


def test_unknown_method_label_falls_back_to_name():
    assert method_label("outro") == "outro"
