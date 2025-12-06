import networkx as nx
import random
import os
from typing import Tuple, List, Optional
import numpy as np

def load_edge_list(path: str, directed: bool=False, reindex: bool=True):
    """Load an edge list file (u v [w]) skipping # comments.
    If reindex=True, remap node ids to 0..n-1 and return mapping.
    Returns: G, orig_to_idx (or None)
    """
    G = nx.Graph() if not directed else nx.DiGraph()
    orig_to_idx = {}
    idx = 0
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            u_raw, v_raw = parts[0], parts[1]
            try:
                u_raw = int(u_raw)
                v_raw = int(v_raw)
            except ValueError:
                # try float then cast
                u_raw = int(float(u_raw))
                v_raw = int(float(v_raw))
            if reindex:
                if u_raw not in orig_to_idx:
                    orig_to_idx[u_raw] = idx; idx += 1
                if v_raw not in orig_to_idx:
                    orig_to_idx[v_raw] = idx; idx += 1
                u, v = orig_to_idx[u_raw], orig_to_idx[v_raw]
            else:
                u, v = u_raw, v_raw
            # weight if present else deterministic pseudo-weight
            if len(parts) >= 3:
                try:
                    w = float(parts[2])
                except:
                    w = random.random()
            else:
                # deterministic hash-based weight for reproducibility
                w = (abs(hash((u_raw, v_raw))) % 100000) / 100000.0
            G.add_edge(u, v, weight=w)
    if reindex:
        return G, orig_to_idx
    else:
        return G, None

def save_edge_list(G: nx.Graph, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        for u,v,d in G.edges(data=True):
            w = d.get('weight', 1.0)
            f.write(f"{u} {v} {w}\n")

def generate_er_graph(n:int, p:float, weighted:bool=True, seed:Optional[int]=None) -> nx.Graph:
    G = nx.fast_gnp_random_graph(n, p, seed=seed)
    if weighted:
        for u,v in G.edges():
            G[u][v]['weight'] = random.random()
    return G

def generate_powerlaw_graph(n:int, m:int, weighted:bool=True, seed:Optional[int]=None) -> nx.Graph:
    G = nx.barabasi_albert_graph(n, m, seed=seed)
    if weighted:
        for u,v in G.edges():
            G[u][v]['weight'] = random.random()
    return G

def edges_to_list(G: nx.Graph):
    return [(u, v, G[u][v].get('weight', 1.0)) for u,v in G.edges()]
