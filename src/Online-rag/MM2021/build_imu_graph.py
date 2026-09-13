"""
Build the IMU-IMU similarity graph over the top-K retrieved candidates of each query.

Input:
    --match_results  JSON from retrieval: {query_key: [top-K candidate keys..., top-K sims...]}
    --val_index      text file, one query key per line
    --imu_dir        directory of IMU tensors; key `a/b/c.txt` is read from `<imu_dir>/a/b/c.pt`,
                     a dict with field "data" holding the 6-channel signal

Output:
    --output  JSON: {query_key: {center_node, neighbors, connections, query_sims}}
              (all indices are 0-based positions in the candidate list)

Usage:
    python build_imu_graph.py \
        --match_results match_results.json \
        --val_index val_index.txt \
        --imu_dir /path/to/imu \
        --output imu_graph.json \
        --alpha 0.6 --sim_threshold 0.3 --top_neighbors 5 --workers 8
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from scipy.spatial.distance import cosine
from fastdtw import fastdtw
from tqdm import tqdm


def key_to_imu_path(key, imu_dir):
    """Map a query / candidate key to its IMU tensor: <imu_dir>/<key with .pt suffix>."""
    return os.path.join(imu_dir, str(Path(key).with_suffix('.pt')))


def load_imu(key, imu_dir):
    """Load the IMU signal for a key as a (6, T) array."""
    imu_path = key_to_imu_path(key, imu_dir)
    try:
        data = torch.load(imu_path, map_location='cpu')
        return data['data'].reshape(6, -1).numpy()
    except Exception as e:
        print(f"[WARN] Failed to load {imu_path}: {e}")
        return None


def compute_edge_weight(seq1, seq2, alpha=0.6):
    """Compute edge weight combining cosine similarity and DTW distance."""
    dtw_dist, _ = fastdtw(seq1, seq2)
    cos_sim = 1 - cosine(seq1.flatten(), seq2.flatten())
    return alpha * cos_sim + (1 - alpha) * (1 / (1 + dtw_dist))


def build_graph_for_query(imu_list, sim_threshold=0.3, top_neighbors=5, alpha=0.6):
    """
    Build a graph from a list of IMU arrays.

    imu_list[0]  = query IMU
    imu_list[1:] = candidate IMUs (indices 0..N-1 in rank_paths)

    Center node = candidate most similar to the query in IMU space.
    Neighbors   = candidates most similar to the center (from candidate-candidate graph).

    Returns dict with keys center_node, neighbors, connections (all using
    candidate indices 0-based, i.e. offset by 1 from imu_list).
    """
    import networkx as nx

    query_imu = imu_list[0]
    candidates = imu_list[1:]
    n = len(candidates)

    if n < 2:
        return None

    # Select center: candidate with highest similarity to query
    query_sims = []
    for i, cand in enumerate(candidates):
        w = compute_edge_weight(query_imu, cand, alpha)
        query_sims.append((i, w))
    query_sims.sort(key=lambda x: x[1], reverse=True)
    center = query_sims[0][0]

    # Build candidate-candidate graph to find neighbors of center
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            w = compute_edge_weight(candidates[i], candidates[j], alpha)
            if w > sim_threshold:
                G.add_edge(i, j, weight=w)

    neighbors_raw = list(G.neighbors(center))
    neighbor_weights = sorted(
        [(nb, G[center][nb]['weight']) for nb in neighbors_raw],
        key=lambda x: x[1], reverse=True
    )
    top_n = neighbor_weights[:top_neighbors]

    connections = [
        {"source": center, "target": nb, "weight": round(float(w), 3)}
        for nb, w in top_n
    ]
    return {
        "center_node": center,
        "neighbors": [nb for nb, _ in top_n],
        "connections": connections,
        "query_sims": [(i, round(float(s), 3)) for i, s in query_sims],
    }


def process_one_query(args_tuple):
    """Process a single query: load IMU data (query + candidates), build graph."""
    key, cand_keys, imu_dir, sim_threshold, top_neighbors, alpha = args_tuple

    query_imu = load_imu(key, imu_dir)
    if query_imu is None:
        return key, None

    imu_list = [query_imu]
    for cand in cand_keys:
        imu = load_imu(cand, imu_dir)
        if imu is not None:
            imu_list.append(imu)

    if len(imu_list) < 3:  # need query + at least 2 candidates
        return key, None

    result = build_graph_for_query(imu_list, sim_threshold, top_neighbors, alpha)
    return key, result


def main():
    parser = argparse.ArgumentParser(description="Build IMU-IMU similarity graph")
    parser.add_argument("--match_results", required=True, help="Path to match_results.json")
    parser.add_argument("--val_index", required=True, help="Path to val_index.txt")
    parser.add_argument("--imu_dir", required=True, help="Root directory of IMU .pt tensors")
    parser.add_argument("--output", required=True, help="Output imu_graph.json path")
    parser.add_argument("--sim_threshold", type=float, default=0.3, help="Edge weight threshold")
    parser.add_argument("--top_neighbors", type=int, default=5, help="Max neighbors per center")
    parser.add_argument("--alpha", type=float, default=0.6, help="Cos-DTW weight lambda: w = lambda*cos + (1-lambda)/(1+dtw)")
    parser.add_argument("--workers", type=int, default=8, help="Number of parallel workers")
    args = parser.parse_args()

    with open(args.match_results, 'r') as f:
        data_dicts = json.load(f)

    with open(args.val_index, 'r') as f:
        data_paths = [line.strip() for line in f if line.strip()]

    tasks = []
    for key in sorted(data_paths):
        if key not in data_dicts:
            continue
        cand_keys = data_dicts[key][:10]
        tasks.append((key, cand_keys, args.imu_dir, args.sim_threshold, args.top_neighbors, args.alpha))

    # Process in parallel
    graphs = {}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for key, result in tqdm(
            executor.map(process_one_query, tasks),
            total=len(tasks), desc="Building IMU graphs"
        ):
            if result is not None:
                graphs[key] = result

    with open(args.output, 'w') as f:
        json.dump(graphs, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(graphs)} graphs to {args.output}")


if __name__ == "__main__":
    main()
