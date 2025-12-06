import argparse
from .graph_utils import load_edge_list, edges_to_list
from .parallel_mst_mpi import mpi_boruvka  # Ensure parallel_mst_mpi.py exists in the same directory
import sys

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--edgelist', required=True)
    args = parser.parse_args()
    G, mapping = load_edge_list(args.edgelist)
    edges = edges_to_list(G)
    res = mpi_boruvka(edges, G.number_of_nodes())
    if res[0] is not None:
        print('Elapsed:', res[0], 'edges in MST:', len(res[1]), 'total_weight:', res[2])
    else:
        # worker ranks may return None
        pass
