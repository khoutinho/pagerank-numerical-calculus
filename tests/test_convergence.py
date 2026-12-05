import math

from experiments.convergence import convergence_sweep, observed_rate
from src.graphs import random_graph


def test_observed_rate_of_geometric_sequence():
    assert observed_rate([0.5**k for k in range(20)]) == 0.5


def test_observed_rate_needs_enough_iterations():
    assert math.isnan(observed_rate([1.0, 0.5]))


def test_larger_alpha_needs_more_iterations():
    G = random_graph(150, 5, seed=6)

    table, histories = convergence_sweep(G, alphas=[0.5, 0.85, 0.95], k=5)

    assert set(histories) == {"power", "jacobi", "gauss_seidel"}
    for _, group in table.groupby("metodo"):
        assert list(group["iteracoes"]) == sorted(group["iteracoes"])
        assert group["convergiu"].all()
    power = table[table["metodo"] == "power"]
    assert (power["iteracoes"] <= power["cota_iteracoes_potencias"]).all()
    assert (power["taxa_observada"] <= power["alpha"] + 1e-9).all()
    reference = table[table["alpha"] == 0.85]
    assert (reference["intersecao_top5_vs_085"] == 5).all()
