import networkx as nx
from typing import Tuple
import time

def sequential_mst(G: nx.Graph):
    """Compute MST using networkx and return (elapsed_seconds, edge_list, total_weight)."""
    t0 = time.perf_counter()
    T = nx.minimum_spanning_tree(G, weight='weight')
    elapsed = time.perf_counter() - t0
    total_weight = sum(d.get('weight', 0.0) for _,_,d in T.edges(data=True))
    edge_list = [(u,v,d.get('weight',0.0)) for u,v,d in T.edges(data=True)]
    return elapsed, edge_list, total_weight
