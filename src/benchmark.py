import time
import argparse
import os
import json
import psutil
from typing import Optional
from .graph_utils import load_edge_list, edges_to_list
from .sequential_mst import sequential_mst
from .parallel_mst import parallel_boruvka

def system_info():
    return {
        'cpu_count_logical': psutil.cpu_count(logical=True),
        'cpu_count_physical': psutil.cpu_count(logical=False),
        'memory_total_gb': round(psutil.virtual_memory().total / (1024**3), 2),
    }
def run_single(path: str, workers: Optional[int]=None, outdir: str = "results"):
    os.makedirs(outdir, exist_ok=True)
    G, mapping = load_edge_list(path)
    n = G.number_of_nodes()
    edges = edges_to_list(G)
    print(f"Graph loaded: n={n}, m={len(edges)}")
    seq_time, seq_edges, seq_w = sequential_mst(G)
    print(f"Sequential MST: time={seq_time:.4f}s weight={seq_w:.4f} edges={len(seq_edges)}")
    n_workers = workers if workers is not None else os.cpu_count()
    if n_workers is None:
        n_workers = 1
    p_time, p_edges, p_w = parallel_boruvka(edges, n, n_workers=n_workers)
    print(f"Parallel MST: time={p_time:.4f}s weight={p_w:.4f} edges={len(p_edges)}")
    same_weight = abs(seq_w - p_w) < 1e-6
    res = {
        "graph": os.path.basename(path),
        "n": n,
        "m": len(edges),
        "seq_time": seq_time,
        "par_time": p_time,
        "seq_weight": seq_w,
        "par_weight": p_w,
        "workers": workers,
        "weights_match": same_weight,
        'sys_info': system_info(),
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S')
    }
    outpath = os.path.join(outdir, os.path.basename(path) + ".json")
    with open(outpath, 'w') as f:
        json.dump(res, f, indent=2)
    print("Saved results to", outpath)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--edgelist", required=True, help="path to edge list file")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--outdir", default="results")
    args = parser.parse_args()
    run_single(args.edgelist, workers=args.workers, outdir=args.outdir)
