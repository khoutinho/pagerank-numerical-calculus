import pandas as pd

from experiments.scalability import fit_exponents, scalability_sweep
from src.methods import SOLVERS


def test_scalability_sweep_has_one_row_per_size_and_method():
    table = scalability_sweep(sizes=[30, 60], repeats=1)

    assert len(table) == 2 * len(SOLVERS)
    assert set(table["n"]) == {30, 60}
    assert (table["tempo_mediano_s"] > 0).all()


def test_fit_exponents_recovers_power_law():
    n = [500, 1000, 2000, 4000]
    table = pd.DataFrame(
        {
            "n": n * 2,
            "metodo": ["a"] * 4 + ["b"] * 4,
            "tempo_mediano_s": [x**2 * 1e-9 for x in n] + [x**3 * 1e-9 for x in n],
        }
    )

    exponents = fit_exponents(table).set_index("metodo")["expoente_observado"]

    assert abs(exponents["a"] - 2) < 1e-9
    assert abs(exponents["b"] - 3) < 1e-9
