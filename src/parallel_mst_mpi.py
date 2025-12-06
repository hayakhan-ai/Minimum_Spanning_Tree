from mpi4py import MPI
from typing import List, Tuple, Dict
from .unionfind import UnionFind
import time

Edge = Tuple[int,int,float]

def mpi_boruvka(edges: List[Edge], n_vertices: int):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    mst_edges = []
    total_weight = 0.0
    elapsed = None
    start_time = None
    if rank == 0:
        start_time = time.perf_counter()
    # broadcast n_vertices
    n_vertices = comm.bcast(n_vertices if rank==0 else None, root=0)
    parent = None
    uf = None
    if rank == 0:
        uf = UnionFind(n_vertices)
        parent = uf.parent
    # partition edges
    if rank == 0:
        parts = [[] for _ in range(size)]
        for i,e in enumerate(edges):
            parts[i % size].append(e)
    else:
        parts = None
    local_edges = comm.scatter(parts, root=0)
    while True:
        parent = comm.bcast(parent, root=0)
        def find_root_local(a, parent_arr):
            while parent_arr[a] != a:
                a = parent_arr[a]
            return a
        local_min = {}
        for u,v,w in local_edges:
            ru = find_root_local(u, parent)
            rv = find_root_local(v, parent)
            if ru == rv: continue
            cur = local_min.get(ru)
            if cur is None or w < cur[0]:
                local_min[ru] = (w,u,v)
            cur = local_min.get(rv)
            if cur is None or w < cur[0]:
                local_min[rv] = (w,u,v)
        gathered = comm.gather(local_min, root=0)
        if rank == 0 and gathered is not None:
            global_min = {}
            for loc in gathered:
                for comp, (w,u,v) in loc.items():
                    cur = global_min.get(comp)
                    if cur is None or w < cur[0]:
                        global_min[comp] = (w,u,v)
            added = 0
            if uf is not None:
                for comp,(w,u,v) in global_min.items():
                    if uf.union(u,v):
                        mst_edges.append((u,v,w))
                        total_weight += w
                        added += 1
                parent = uf.parent
                stop = (uf.count <= 1) or (added == 0)
                comm.bcast((parent, stop), root=0)
            else:
                # Should not happen, but for safety
                parent = None
                stop = True
        else:
            parent, stop = comm.bcast(None, root=0)
        if stop:
            break
    if rank == 0:
        if start_time is not None:
            elapsed = time.perf_counter() - start_time
        else:
            elapsed = None
        return elapsed, mst_edges, total_weight
    else:
        return None, None, None
