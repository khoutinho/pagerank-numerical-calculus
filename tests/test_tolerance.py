from experiments.tolerance import tolerance_sweep
from src.graphs import random_graph


def test_tighter_tolerance_costs_iterations_and_reduces_error():
    G = random_graph(200, 5, seed=4)
    tolerances = [1e-2, 1e-5, 1e-8, 1e-11]

    rows = tolerance_sweep(G, tolerances, methods=["power"], k=5)

    assert [row["tolerancia"] for row in rows] == tolerances
    iterations = [row["iteracoes"] for row in rows]
    errors = [row["erro_l1"] for row in rows]
    assert iterations == sorted(iterations)
    assert errors == sorted(errors, reverse=True)
    for row in rows:
        assert row["convergiu"]
        assert row["residuo"] < row["tolerancia"]
        assert row["erro_l1"] <= row["cota_erro"]
    assert rows[-1]["mesmo_top5"]
