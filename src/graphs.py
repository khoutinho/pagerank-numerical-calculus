"""Grafos usados no projeto: exemplo manual, grafos sintéticos e a rede real.

Todo grafo devolvido aqui é um ``nx.DiGraph`` com nós ``0..n-1``; o nó ``i``
corresponde à linha e à coluna ``i`` da matriz de transição. O identificador
original de cada nó fica no atributo ``label``.

Autolaços **não** são removidos aqui: a remoção acontece em
``src.pagerank.build_transition_matrix``, controlada por ``keep_self_loops``.
"""

from pathlib import Path

import networkx as nx

EMAIL_EU_CORE_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "real" / "email-Eu-core.txt.gz"
)


def relabel(G: nx.DiGraph) -> nx.DiGraph:
    """Renumera os nós para ``0..n-1`` em ordem crescente do identificador
    original, que fica guardado no atributo ``label``."""
    mapping = {node: i for i, node in enumerate(sorted(G.nodes))}
    H = nx.relabel_nodes(G, mapping, copy=True)
    nx.set_node_attributes(H, {i: node for node, i in mapping.items()}, "label")
    return H


def example_graph() -> nx.DiGraph:
    """Rede de 5 páginas (``A``–``E``) usada no documento e na validação (E01).

    Construída para ilustrar dois pontos:

    - ``E`` não tem links de saída (*dangling node*);
    - ``E`` recebe 1 link e ``B`` recebe 2, mas ``E`` tem PageRank maior,
      porque o seu único link vem de ``A``, a página mais importante.
      Contar links não basta.
    """
    G = nx.DiGraph()
    G.add_nodes_from("ABCDE")
    G.add_edges_from(
        [
            ("A", "E"),
            ("B", "A"),
            ("C", "A"),
            ("C", "B"),
            ("D", "A"),
            ("D", "B"),
        ]
    )
    return relabel(G)


def random_graph(n: int, avg_out_degree: float, seed: int) -> nx.DiGraph:
    """Grafo de Erdős–Rényi dirigido com grau de saída médio ``avg_out_degree``.

    Cada uma das ``n(n-1)`` arestas possíveis existe com probabilidade
    ``p = avg_out_degree / (n - 1)``. Não gera autolaços. Páginas sem links
    de saída surgem naturalmente (fração ≈ ``e^(-avg_out_degree)``).
    """
    if not 0 < avg_out_degree <= n - 1:
        raise ValueError(f"avg_out_degree deve estar em (0, {n - 1}] para n={n}")
    p = avg_out_degree / (n - 1)
    return relabel(nx.gnp_random_graph(n, p, seed=seed, directed=True))


def load_email_eu_core(path: Path = EMAIL_EU_CORE_PATH) -> nx.DiGraph:
    """Rede de e-mails Email-Eu-core (SNAP): 1.005 nós e 25.571 arestas,
    das quais 642 são autolaços. ``u → v`` significa que ``u`` enviou e-mail
    para ``v``."""
    G = nx.read_edgelist(path, create_using=nx.DiGraph, nodetype=int)
    return relabel(G)
