import networkx as nx
from src.sequential_mst import sequential_mst
from src.parallel_mst import parallel_boruvka

def make_triangle():
    G = nx.Graph()
    G.add_edge(0,1,weight=1.0)
    G.add_edge(1,2,weight=2.0)
    G.add_edge(0,2,weight=3.0)
    return G

def test_triangle():
    G = make_triangle()
    seq_t, seq_edges, seq_w = sequential_mst(G)
    edges = [(u,v,d['weight']) for u,v,d in G.edges(data=True)]
    par_t, par_edges, par_w = parallel_boruvka(edges, G.number_of_nodes(), n_workers=2)
    assert abs(seq_w - par_w) < 1e-6