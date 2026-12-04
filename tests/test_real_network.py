import networkx as nx
import numpy as np

from experiments.real_network import (
    compare_methods,
    compare_rankings,
    in_degree_without_self_loops,
    plot_top_subgraph,
    positions,
    ranking,
    top_nodes_subgraph,
)
from src.graphs import example_graph
from src.methods import SOLVERS
from src.pagerank import build_transition_matrix


def test_in_degree_ignores_self_loops():
    G = nx.DiGraph([(0, 0), (1, 0), (0, 1)])

    np.testing.assert_array_equal(in_degree_without_self_loops(G), [1, 1])


def test_ranking_breaks_ties_by_lowest_index():
    order = ranking(np.array([1.0, 3.0, 3.0, 2.0]))

    np.testing.assert_array_equal(order, [1, 2, 3, 0])
    np.testing.assert_array_equal(positions(order), [4, 1, 2, 3])


def test_compare_rankings_on_example_graph():
    top, summary = compare_rankings(example_graph(), k=3)

    assert list(top["pagerank_no"]) == ["E", "A", "B"]
    assert list(top["grau_no"]) == ["A", "B", "E"]
    assert summary["sem_links_de_saida"] == 1
    assert summary["intersecao_top3"] == 3
    assert summary["convergiu"]
    assert -1 <= summary["kendall_tau_b"] <= 1


def test_compare_methods_on_example_graph():
    methods = compare_methods(example_graph())

    assert set(methods["metodo"]) == set(SOLVERS)
    # Métodos iterativos param com residual < 1e-8; o erro em r pode ser ~1e-8.
    assert (methods["erro_l1_vs_referencia"] < 1e-7).all()
    assert (methods["residuo"] < 1e-8).all()


def test_top_subgraph_and_plot(tmp_path):
    G = example_graph()
    P = build_transition_matrix(G)
    scores = SOLVERS["power"](P).solution
    path = tmp_path / "top.png"

    H = top_nodes_subgraph(G, scores, k=3)
    assert H.number_of_nodes() == 3

    plotted = plot_top_subgraph(G, scores, path, k=3)
    assert path.exists()
    assert plotted.number_of_nodes() == 3
