from typing import List, Tuple, Dict, Optional
import multiprocessing as mp
import time
from .unionfind import UnionFind

Edge = Tuple[int,int,float]

def _worker_find_min_edges(args):
    edges, parent_snapshot = args
    local_min = {}
    def find_root(a):
        while parent_snapshot[a] != a:
            a = parent_snapshot[a]
        return a
    for u,v,w in edges:
        ru = find_root(u)
        rv = find_root(v)
        if ru == rv:
            continue
        cur = local_min.get(ru)
        if cur is None or w < cur[0]:
            local_min[ru] = (w, u, v)
        cur = local_min.get(rv)
        if cur is None or w < cur[0]:
            local_min[rv] = (w, u, v)
    return local_min

def parallel_boruvka(edges: List[Edge], n_vertices: int, n_workers: Optional[int] = None):
    if n_workers is None:
        n_workers = max(1, mp.cpu_count() - 1)
    uf = UnionFind(n_vertices)
    mst_edges = []
    total_weight = 0.0
    pool = mp.Pool(n_workers)
    round_no = 0
    t0 = time.perf_counter()
    while uf.count > 1:
        round_no += 1
        parent_snapshot = uf.parent.copy()
        # chunk size tuned to create multiple tasks
        chunk_size = max(1, len(edges)//(n_workers*4))
        chunks = [edges[i:i+chunk_size] for i in range(0, len(edges), chunk_size)]
        tasks = [(chunk, parent_snapshot) for chunk in chunks]
        results = pool.map(_worker_find_min_edges, tasks)
        global_min = {}
        for loc in results:
            for comp, (w,u,v) in loc.items():
                cur = global_min.get(comp)
                if cur is None or w < cur[0]:
                    global_min[comp] = (w,u,v)
        added = 0
        for comp, (w,u,v) in global_min.items():
            if uf.union(u, v):
                mst_edges.append((u,v,w))
                total_weight += w
                added += 1
        if added == 0:
            break
    elapsed = time.perf_counter() - t0
    pool.close()
    pool.join()
    return elapsed, mst_edges, total_weight
