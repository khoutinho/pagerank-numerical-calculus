import networkx as nx
import numpy as np
import pytest

from src.graphs import example_graph, load_email_eu_core, random_graph, relabel
from src.pagerank import build_linear_system, build_transition_matrix


def pagerank_exact(G: nx.DiGraph, alpha: float = 0.85) -> np.ndarray:
    A, b = build_linear_system(build_transition_matrix(G), alpha)
    return np.linalg.solve(A, b)


# --- matriz de transição ---------------------------------------------------


@pytest.mark.parametrize(
    "G",
    [example_graph(), random_graph(200, 5, seed=1)],
    ids=["example", "random"],
)
def test_transition_matrix_is_column_stochastic(G):
    P = build_transition_matrix(G)

    assert P.dtype == np.float64
    assert np.all(P >= 0)
    np.testing.assert_allclose(P.sum(axis=0), 1.0)


def test_transition_matrix_orientation():
    G = nx.DiGraph([(0, 1), (0, 2), (1, 2), (2, 0)])
    P = build_transition_matrix(G)

    # P[i, j] = 1/d_j se j → i
    assert P[1, 0] == P[2, 0] == 0.5
    assert P[2, 1] == 1.0
    assert P[0, 2] == 1.0


def test_dangling_column_is_uniform():
    G = example_graph()
    e = next(i for i, label in G.nodes(data="label") if label == "E")

    P = build_transition_matrix(G)

    np.testing.assert_array_equal(P[:, e], np.full(5, 1 / 5))


def test_self_loops_removed_by_default():
    G = nx.DiGraph([(0, 0), (0, 1), (1, 0)])

    P = build_transition_matrix(G)

    np.testing.assert_array_equal(P, [[0.0, 1.0], [1.0, 0.0]])


def test_self_loops_kept_when_requested():
    G = nx.DiGraph([(0, 0), (0, 1), (1, 0)])

    P = build_transition_matrix(G, keep_self_loops=True)

    np.testing.assert_array_equal(P, [[0.5, 1.0], [0.5, 0.0]])


def test_node_whose_only_link_is_a_self_loop_becomes_dangling():
    G = nx.DiGraph([(0, 0), (1, 0)])

    P = build_transition_matrix(G)

    np.testing.assert_array_equal(P[:, 0], [0.5, 0.5])


def test_transition_matrix_rejects_non_contiguous_nodes():
    with pytest.raises(ValueError):
        build_transition_matrix(nx.DiGraph([(10, 20)]))


# --- grafos ----------------------------------------------------------------


def test_relabel_preserves_original_ids():
    G = relabel(nx.DiGraph([(30, 10), (10, 20)]))

    assert sorted(G.nodes) == [0, 1, 2]
    assert dict(G.nodes(data="label")) == {0: 10, 1: 20, 2: 30}
    assert set(G.edges) == {(2, 0), (0, 1)}


def test_random_graph_is_reproducible():
    a = random_graph(100, 5, seed=42)
    b = random_graph(100, 5, seed=42)
    c = random_graph(100, 5, seed=43)

    assert set(a.edges) == set(b.edges)
    assert set(a.edges) != set(c.edges)


def test_random_graph_average_out_degree():
    G = random_graph(2000, 5, seed=0)

    assert G.number_of_edges() / G.number_of_nodes() == pytest.approx(5, rel=0.05)
    assert nx.number_of_selfloops(G) == 0


@pytest.mark.parametrize("k", [0, 10])
def test_random_graph_rejects_invalid_degree(k):
    with pytest.raises(ValueError):
        random_graph(10, k, seed=0)


def test_example_graph_in_links_are_not_enough():
    G = example_graph()
    labels = dict(G.nodes(data="label"))
    node = {label: i for i, label in labels.items()}
    r = pagerank_exact(G)

    assert G.out_degree(node["E"]) == 0
    assert G.in_degree(node["E"]) < G.in_degree(node["B"])
    assert r[node["E"]] > r[node["B"]]


def test_directed_cycle_has_uniform_pagerank():
    G = nx.cycle_graph(7, create_using=nx.DiGraph)

    np.testing.assert_allclose(pagerank_exact(G), np.full(7, 1 / 7))


@pytest.mark.parametrize("G", [example_graph(), random_graph(100, 5, seed=7)])
def test_matches_networkx_pagerank(G):
    expected = nx.pagerank(G, alpha=0.85, tol=1e-12)

    np.testing.assert_allclose(
        pagerank_exact(G), [expected[i] for i in range(len(G))], atol=1e-10
    )


def test_load_email_eu_core():
    G = load_email_eu_core()

    assert G.number_of_nodes() == 1005
    assert G.number_of_edges() == 25571
    assert nx.number_of_selfloops(G) == 642
    assert all(G.nodes[i]["label"] == i for i in G.nodes)
