import networkx as nx
import numpy as np
import pytest

from experiments.validation import networkx_pagerank, validate
from src.graphs import example_graph
from src.methods import SOLVERS


def test_networkx_pagerank_ignores_self_loops():
    G = nx.DiGraph([(0, 1), (1, 0), (1, 2), (2, 2)])
    H = nx.DiGraph([(0, 1), (1, 0), (1, 2)])
    H.add_node(2)

    np.testing.assert_allclose(networkx_pagerank(G), networkx_pagerank(H))


def test_validate_on_example_graph():
    rows = validate(example_graph(), k=3)

    assert [row["metodo"] for row in rows] == list(SOLVERS)
    for row in rows:
        assert row["erro_l1_numpy"] < 1e-9
        assert row["erro_l1_networkx"] < 1e-9
        assert row["soma"] == pytest.approx(1.0)
        assert row["minimo"] > 0
        assert row["mesmo_top3"]
