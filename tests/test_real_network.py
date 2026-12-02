import networkx as nx
import numpy as np

from experiments.real_network import (
    compare_rankings,
    in_degree_without_self_loops,
    positions,
    ranking,
)
from src.graphs import example_graph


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
