# -*- coding: utf-8 -*-
"""Generate question / answer CSV files for llmHG hypergraph nodes."""
from __future__ import annotations

import argparse
import os.path as osp
import pickle
from pathlib import Path
from typing import Any, List

import numpy as np
import pandas as pd
import torch

from llmHG.centrality_survey import (
    build_cooccurrence_graph,
    precompute_global_scores,
    rank_select_neighbors,
    row_normalize_features,
)
from llmHG.dhg_hypergraph_io import (
    features_to_float_tensor,
    load_trad_hypergraph_bundle,
    node_incident_hyperedges,
)
from llmHG.paths import (
    ensure_dir,
    property_one_hop_path,
    property_topo_path,
    response_dir,
    trad_subdir,
)
from llmHG.prompts import (
    SUPPORTED_DATASET_NAMES,
    normalize_dataset,
    render_question,
    uses_text,
)

PICKLE_TRAD_DATASETS = frozenset({"cora", "pubmed", "citeseer", "coauthor_cora", "coauthor_dblp"})
HETE_DATASETS = frozenset({"actor", "amazon", "pokec", "twitch"})
LE_DATASETS = frozenset({"NTU2012", "ModelNet40"})
CORNELL_DATASETS = frozenset({"walmart-trips", "walmart-trips-100"})
LARGE_PT_DATASETS = frozenset({"trivago"})

TOPO_LABELS = {
    "m1": "Hyperedge Incidence (M1)",
    "m2": "Co-occurrence Neighborhood Size (M2)",
    "m6": "Co-occurrence Betweenness (M6)",
    "m31": "PageRank Diffusion Proxy (not survey M31)",
    "m34": "Mean Feature Cosine Context Proxy (not survey M34)",
}

APPROX_TOPO_LABELS = {
    "m1": "Hyperedge Incidence (M1)",
    "m2": "Approx. Co-occurrence Neighborhood Size (M2)",
    "m6": "Approx. Bridge Centrality Proxy (M6)",
    "m31": "Approx. PageRank Diffusion Proxy (not survey M31)",
    "m34": "Approx. Mean Feature Cosine Context Proxy (not survey M34)",
}
LEGACY_TOPO_LABELS = {
    "PageRank Proxy (M31)": "PageRank Diffusion Proxy (not survey M31)",
    "Mean Feature Cosine to Neighbors (M34)": "Mean Feature Cosine Context Proxy (not survey M34)",
    "Approx. PageRank Proxy (M31)": "Approx. PageRank Diffusion Proxy (not survey M31)",
    "Approx. Mean Feature Cosine to Neighbors (M34)": "Approx. Mean Feature Cosine Context Proxy (not survey M34)",
}


def normalize_topo_property_labels(
    topo: dict[int, dict[str, tuple[float, int]]],
) -> dict[int, dict[str, tuple[float, int]]]:
    """Relabel legacy cached proxies in memory without rewriting cache files."""
    return {
        node: {
            LEGACY_TOPO_LABELS.get(name, name): value
            for name, value in properties.items()
        }
        for node, properties in topo.items()
    }


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    supported = ", ".join(sorted(SUPPORTED_DATASET_NAMES))
    p = argparse.ArgumentParser(description="Generate LLM prompts for DHG hypergraph nodes")
    p.add_argument(
        "--dataset",
        type=str,
        default="cora",
        help=f"Dataset name or alias. Supported: {supported}",
    )
    p.add_argument(
        "--setting",
        type=str,
        default="text_limit",
        choices=["text_limit", "text_rich", "text_free"],
    )
    p.add_argument("--model", type=str, default="gpt-4o-mini", help="LLM model name recorded in answer filename")
    p.add_argument("--without_neigh", action="store_true")
    p.add_argument("--num_neighbor", type=int, default=5)
    p.add_argument(
        "--max_title_len",
        type=int,
        default=256,
        help="Max characters kept for title fields in prompts.",
    )
    p.add_argument(
        "--max_desc_len",
        type=int,
        default=512,
        help="Max characters kept for abstract/description fields in prompts.",
    )
    p.add_argument(
        "--trad_subdir",
        type=str,
        default=None,
        help="``data/trad_data`` subdir; default inferred from --dataset when applicable",
    )
    return p.parse_args()


def sanitize_text(value, *, max_len: int, fallback: str = "na") -> str:
    """Strip, collapse whitespace, and truncate prompt text."""
    if value is None:
        return fallback
    if isinstance(value, float) and np.isnan(value):
        return fallback
    text = str(value).strip()
    text = " ".join(text.split())
    if not text:
        return fallback
    if len(text) > max_len:
        return text[: max_len - 3].rstrip() + "..."
    return text


def torch_load_cpu(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def read_pickle(path: Path) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def hypergraph_from_incidence(node_ids: np.ndarray, he_ids: np.ndarray) -> dict[int, list[int]]:
    node_ids = np.asarray(node_ids, dtype=np.int64).reshape(-1)
    he_ids = np.asarray(he_ids, dtype=np.int64).reshape(-1)
    if node_ids.shape[0] != he_ids.shape[0]:
        raise ValueError("node_ids and he_ids have different lengths")
    if node_ids.size == 0:
        return {}

    order = np.argsort(he_ids, kind="stable")
    he_sorted = he_ids[order]
    node_sorted = node_ids[order]
    unique_he, starts = np.unique(he_sorted, return_index=True)
    ends = np.r_[starts[1:], he_sorted.shape[0]]
    return {
        int(he): node_sorted[start:end].astype(np.int64).tolist()
        for he, start, end in zip(unique_he, starts, ends)
    }


def validate_hypergraph(hypergraph: dict[Any, list[int]], num_nodes: int, *, dataset: str) -> None:
    for key, nodes in hypergraph.items():
        for raw_v in nodes:
            v = int(raw_v)
            if v < 0 or v >= num_nodes:
                raise ValueError(f"{dataset}: illegal node id {v} in hyperedge {key}; N={num_nodes}")


def make_bundle(
    *,
    dataset: str,
    data_dir: Path,
    hypergraph: dict[Any, list[int]],
    features: Any,
    labels: Any,
) -> dict[str, Any]:
    x = features_to_float_tensor(features)
    y = torch.as_tensor(labels, dtype=torch.long).view(-1)
    num_nodes = int(x.shape[0])
    if y.numel() != num_nodes:
        raise ValueError(f"{dataset}: labels length {y.numel()} != feature rows {num_nodes}")
    validate_hypergraph(hypergraph, num_nodes, dataset=dataset)
    return {
        "hypergraph": hypergraph,
        "hyperedge_key_order": list(hypergraph.keys()),
        "features": x,
        "labels": y,
        "num_nodes": num_nodes,
        "num_hyperedges": len(hypergraph),
        "data_dir": str(data_dir),
    }


def load_pickle_dir_bundle(dataset: str, data_dir: Path) -> dict[str, Any]:
    return make_bundle(
        dataset=dataset,
        data_dir=data_dir,
        hypergraph=read_pickle(data_dir / "hypergraph.pickle"),
        features=read_pickle(data_dir / "features.pickle"),
        labels=read_pickle(data_dir / "labels.pickle"),
    )


def load_le_bundle(dataset: str) -> dict[str, Any]:
    data_dir = repo_root() / "data" / "trad_data" / dataset
    content = np.genfromtxt(data_dir / f"{dataset}.content", dtype=np.dtype(str))
    features_all = content[:, 1:-1].astype(np.float32)
    labels_all = content[:, -1].astype(float).astype(np.int64)
    idx = content[:, 0].astype(np.int64)
    idx_map = {int(node_id): pos for pos, node_id in enumerate(idx)}

    edges = np.genfromtxt(data_dir / f"{dataset}.edges", dtype=np.int64)
    if edges.ndim == 1:
        edges = edges.reshape(1, -1)
    mapped = np.array([idx_map[int(x)] for x in edges.reshape(-1)], dtype=np.int64).reshape(edges.shape)
    edge_index = mapped.T
    num_nodes = int(edge_index[0].max() + 1)
    node_ids = edge_index[0]
    he_ids = edge_index[1] - num_nodes
    hypergraph = hypergraph_from_incidence(node_ids, he_ids)

    labels = labels_all[:num_nodes]
    labels = labels - labels.min()
    return make_bundle(
        dataset=dataset,
        data_dir=data_dir,
        hypergraph=hypergraph,
        features=features_all[:num_nodes],
        labels=labels,
    )


def parse_int_list_line(line: str) -> list[int]:
    clean = line.strip().replace(",", " ")
    if not clean:
        return []
    return [int(x) for x in clean.split()]


def load_walmart_bundle(dataset: str) -> dict[str, Any]:
    raw_name = "walmart-trips"
    data_dir = repo_root() / "data" / "trad_data" / raw_name
    label_lists = [
        parse_int_list_line(line)
        for line in (data_dir / f"node-labels-{raw_name}.txt").read_text().splitlines()
    ]
    label_lists = [labels or [0] for labels in label_lists]
    flat_labels = [label for labels in label_lists for label in labels]
    label_min = min(flat_labels)
    label_max = max(flat_labels)
    num_nodes = len(label_lists)
    default_dim = label_max - label_min + 1
    feature_dim = 100 if dataset.endswith("-100") else default_dim

    features = np.zeros((num_nodes, feature_dim), dtype=np.float32)
    labels = np.zeros(num_nodes, dtype=np.int64)
    for row, labels_for_node in enumerate(label_lists):
        labels[row] = labels_for_node[0] - label_min
        for label in labels_for_node:
            col = label - label_min
            if 0 <= col < feature_dim:
                features[row, col] = 1.0

    raw_hyperedges = [
        parse_int_list_line(line)
        for line in (data_dir / f"hyperedges-{raw_name}.txt").read_text().splitlines()
    ]
    all_node_ids = [v for nodes in raw_hyperedges for v in nodes]
    node_min = min(all_node_ids) if all_node_ids else 0
    hypergraph = {
        he_id: [v - node_min for v in nodes]
        for he_id, nodes in enumerate(raw_hyperedges)
        if nodes
    }
    return make_bundle(
        dataset=dataset,
        data_dir=data_dir,
        hypergraph=hypergraph,
        features=features,
        labels=labels,
    )


def load_yelp_bundle() -> dict[str, Any]:
    from sklearn.feature_extraction.text import CountVectorizer

    dataset = "yelp"
    data_dir = repo_root() / "data" / "trad_data" / dataset
    latlong = pd.read_csv(data_dir / "yelp_restaurant_latlong.csv").values.astype(np.float32)
    loc = pd.read_csv(data_dir / "yelp_restaurant_locations.csv")
    state_int = loc.state_int.values.astype(np.int64)
    city_int = loc.city_int.values.astype(np.int64)
    num_nodes = loc.shape[0]

    state_1hot = np.zeros((num_nodes, int(state_int.max())), dtype=np.float32)
    state_1hot[np.arange(num_nodes), state_int - 1] = 1.0
    city_1hot = np.zeros((num_nodes, int(city_int.max())), dtype=np.float32)
    city_1hot[np.arange(num_nodes), city_int - 1] = 1.0

    restaurant_names = pd.read_csv(data_dir / "yelp_restaurant_name.csv").values.flatten()
    vectorizer = CountVectorizer(max_features=1000, stop_words="english", strip_accents="ascii")
    name_bow = vectorizer.fit_transform(restaurant_names).astype(np.float32).toarray()
    features = np.hstack([latlong, state_1hot, city_1hot, name_bow]).astype(np.float32)

    labels = pd.read_csv(data_dir / "yelp_restaurant_business_stars.csv").values.flatten().astype(np.int64)
    incidence = pd.read_csv(data_dir / "yelp_restaurant_incidence_H.csv", usecols=["he", "node"])
    node_ids = incidence["node"].values.astype(np.int64) - 1
    he_ids = incidence["he"].values.astype(np.int64) - 1
    hypergraph = hypergraph_from_incidence(node_ids, he_ids)
    return make_bundle(
        dataset=dataset,
        data_dir=data_dir,
        hypergraph=hypergraph,
        features=features,
        labels=labels,
    )


def load_large_pt_bundle(dataset: str) -> dict[str, Any]:
    data_dir = repo_root() / "data" / "large_data" / dataset
    features = torch_load_cpu(data_dir / f"{dataset}_X_vec.pt")
    labels = torch_load_cpu(data_dir / f"{dataset}_Y.pt")
    incidence = torch_load_cpu(data_dir / f"{dataset}_E.pt").to(torch.long).cpu().numpy()
    hypergraph = hypergraph_from_incidence(incidence[0], incidence[1])
    return make_bundle(
        dataset=dataset,
        data_dir=data_dir,
        hypergraph=hypergraph,
        features=features,
        labels=labels,
    )


def load_hypergraph_bundle(dataset: str, trad_subdir_override: str | None = None) -> dict[str, Any]:
    dataset = normalize_dataset(dataset)
    if trad_subdir_override:
        return load_trad_hypergraph_bundle(rel_subdir=trad_subdir_override, repo_root=repo_root())
    if dataset in PICKLE_TRAD_DATASETS:
        return load_trad_hypergraph_bundle(rel_subdir=trad_subdir(dataset), repo_root=repo_root())
    if dataset in HETE_DATASETS:
        return load_pickle_dir_bundle(dataset, repo_root() / "data" / "hete_data" / dataset)
    if dataset in LE_DATASETS:
        return load_le_bundle(dataset)
    if dataset in CORNELL_DATASETS:
        return load_walmart_bundle(dataset)
    if dataset in LARGE_PT_DATASETS:
        return load_large_pt_bundle(dataset)
    if dataset == "yelp":
        return load_yelp_bundle()
    raise ValueError(f"No data loader registered for dataset: {dataset}")


def load_node_text(
    *,
    dataset: str,
    setting: str,
    rel_subdir: str | None,
    num_nodes: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not uses_text(dataset, setting):
        empty = np.array(["na"] * num_nodes, dtype=object)
        return empty, empty

    if rel_subdir is None:
        rel_subdir = trad_subdir(dataset)
    base = Path("data") / "trad_data" / Path(rel_subdir)
    titles_path = base / "title_hypergraph.npy"
    if not titles_path.is_file():
        raise FileNotFoundError(
            f"Missing text file: {titles_path}. Use --setting text_free for no-text datasets."
        )
    titles = np.load(titles_path, allow_pickle=True)

    if setting == "text_rich":
        abstracts_path = base / "abstract_hypergraph.npy"
        if not abstracts_path.is_file():
            raise FileNotFoundError(
                f"Missing text file: {abstracts_path}. Use --setting text_limit or text_free."
            )
        abstracts = np.load(abstracts_path, allow_pickle=True)
    else:
        abstracts = np.array(["na"] * len(titles), dtype=object)

    return titles, abstracts


def format_node_text(
    names: np.ndarray,
    descriptions: np.ndarray,
    node: int,
    *,
    max_title_len: int,
    max_desc_len: int,
) -> tuple[str, str]:
    title = sanitize_text(names[node], max_len=max_title_len)
    desc = sanitize_text(descriptions[node], max_len=max_desc_len)
    return title, desc


def dense_ranks(values: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(values, descending=True)
    ranks = torch.empty_like(values, dtype=torch.long)
    ranks[order] = torch.arange(1, values.numel() + 1, dtype=torch.long)
    return ranks


def minmax_tensor(values: torch.Tensor) -> torch.Tensor:
    if values.numel() == 0:
        return values
    lo = values.min()
    hi = values.max()
    if float((hi - lo).item()) < 1e-12:
        return torch.zeros_like(values)
    return (values - lo) / (hi - lo)


def bounded_cooccurrence_neighbors(
    hypergraph: dict[Any, list[int]],
    num_nodes: int,
    *,
    max_clique_size: int = 512,
    large_hyperedge_fanout: int = 32,
) -> tuple[list[set[int]], bool]:
    neigh: list[set[int]] = [set() for _ in range(num_nodes)]
    approximated = False
    for raw_nodes in hypergraph.values():
        nodes = [int(v) for v in dict.fromkeys(raw_nodes) if 0 <= int(v) < num_nodes]
        size = len(nodes)
        if size <= 1:
            continue
        if size <= max_clique_size:
            for i, u in enumerate(nodes):
                for v in nodes[i + 1 :]:
                    neigh[u].add(v)
                    neigh[v].add(u)
            continue

        approximated = True
        fanout = min(large_hyperedge_fanout, size - 1)
        offsets = sorted(
            set(max(1, round(i * size / (fanout + 1))) for i in range(1, fanout + 1))
        )
        for i, u in enumerate(nodes):
            for offset in offsets:
                v = nodes[(i + offset) % size]
                if u != v:
                    neigh[u].add(v)
                    neigh[v].add(u)
    return neigh, approximated


def approximate_or_exact_global_scores(
    neigh_sets: list[set[int]],
    num_nodes: int,
    *,
    force_approx: bool,
    max_graph_edges: int = 1_500_000,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    approx = force_approx
    graph_edges = sum(len(s) for s in neigh_sets) // 2
    if num_nodes > 50_000 or graph_edges > max_graph_edges:
        approx = True

    degree = torch.tensor([len(s) for s in neigh_sets], dtype=torch.float32)
    if graph_edges == 0:
        return torch.zeros(num_nodes), torch.zeros(num_nodes), approx

    if approx:
        m6 = minmax_tensor(degree.sqrt())
        denom = degree.sum().clamp_min(1e-12)
        m31 = degree / denom
        return m6, m31, True

    co_graph = build_cooccurrence_graph(neigh_sets)
    glob = precompute_global_scores(co_graph, num_nodes)
    return glob["m6_betweenness"], glob["m31_pagerank_proxy"], False


def compute_m34_mean_cosine(
    neigh_sets: list[set[int]],
    feats_norm: torch.Tensor,
    num_nodes: int,
    *,
    max_neighbors: int,
) -> torch.Tensor:
    scores = torch.zeros(num_nodes, dtype=torch.float32)
    for v in range(num_nodes):
        cands = sorted(neigh_sets[v])
        if not cands:
            continue
        if len(cands) > max_neighbors:
            step = max(1, len(cands) // max_neighbors)
            cands = cands[::step][:max_neighbors]
        idx = torch.as_tensor(cands, dtype=torch.long)
        sims = (feats_norm[v].unsqueeze(0) * feats_norm[idx]).sum(dim=1)
        scores[v] = sims.mean()
    return scores


def compute_topo_features(bundle: dict[str, Any]) -> dict[int, dict[str, tuple[float, int]]]:
    hypergraph = bundle["hypergraph"]
    num_nodes = int(bundle["num_nodes"])
    features = bundle["features"]

    incident_sets = node_incident_hyperedges(hypergraph, num_nodes)
    neigh_sets, approx_neighbors = bounded_cooccurrence_neighbors(hypergraph, num_nodes)
    m1 = torch.tensor([len(incident_sets[v]) for v in range(num_nodes)], dtype=torch.float32)
    m2 = torch.tensor([len(neigh_sets[v]) for v in range(num_nodes)], dtype=torch.float32)
    m6, m31, approx_global = approximate_or_exact_global_scores(
        neigh_sets,
        num_nodes,
        force_approx=approx_neighbors,
    )
    m34_features = features[:, : min(features.shape[1], 256)]
    if num_nodes > 50_000:
        max_m34_neighbors = 4
    elif m34_features.shape[1] > 128:
        max_m34_neighbors = 8
    else:
        max_m34_neighbors = 32
    feats_norm = row_normalize_features(m34_features)
    m34 = compute_m34_mean_cosine(
        neigh_sets,
        feats_norm,
        num_nodes,
        max_neighbors=max_m34_neighbors,
    )

    labels = APPROX_TOPO_LABELS if (approx_neighbors or approx_global) else TOPO_LABELS
    raw = {"m1": m1, "m2": m2, "m6": m6, "m31": m31, "m34": m34}
    ranks = {key: dense_ranks(tensor) for key, tensor in raw.items()}
    return {
        v: {
            labels[key]: (float(raw[key][v].item()), int(ranks[key][v].item()))
            for key in raw
        }
        for v in range(num_nodes)
    }


def load_topo_features(dataset: str, bundle: dict[str, Any]) -> dict[int, dict[str, tuple[float, int]]]:
    path = property_topo_path(dataset)
    if path.is_file():
        topo = np.load(path, allow_pickle=True).item()
        if len(topo) == int(bundle["num_nodes"]):
            return normalize_topo_property_labels(topo)
        print(
            f"[generate_questions] Ignoring {path}: rows={len(topo)} "
            f"but nodes={bundle['num_nodes']}."
        )
    print(f"[generate_questions] Computing topology properties inline for {dataset}.")
    return compute_topo_features(bundle)


def load_or_compute_one_hop(dataset: str, bundle: dict[str, Any]) -> dict[int, list[int]]:
    path = property_one_hop_path(dataset)
    if path.is_file():
        one_hop = np.load(path, allow_pickle=True).item()
        if len(one_hop) == int(bundle["num_nodes"]):
            return one_hop
    neigh_sets, _ = bounded_cooccurrence_neighbors(bundle["hypergraph"], int(bundle["num_nodes"]))
    return {v: sorted(neigh_sets[v]) for v in range(int(bundle["num_nodes"]))}


def build_neighbor_selection_context(bundle: dict[str, Any]) -> dict[str, Any]:
    num_nodes = int(bundle["num_nodes"])
    hypergraph = bundle["hypergraph"]
    incident = node_incident_hyperedges(hypergraph, num_nodes)
    neigh_sets, approx_neighbors = bounded_cooccurrence_neighbors(hypergraph, num_nodes)
    m6, m31, _ = approximate_or_exact_global_scores(
        neigh_sets,
        num_nodes,
        force_approx=approx_neighbors,
    )
    return {
        "incident": incident,
        "neigh_sizes": [len(neigh_sets[i]) for i in range(num_nodes)],
        "m6": m6,
        "m31": m31,
        "feats_norm": row_normalize_features(bundle["features"]),
    }


def select_neighbors(
    v: int,
    candidates: set[int],
    *,
    incident,
    neigh_sizes: List[int],
    m6: torch.Tensor,
    m31: torch.Tensor,
    feats_norm: torch.Tensor,
    num_pick: int,
) -> List[int]:
    return rank_select_neighbors(
        v,
        candidates,
        incident=incident,
        neigh_sizes=neigh_sizes,
        m6=m6,
        m31=m31,
        feats_norm=feats_norm,
        num_pick=num_pick,
    )


def generate_text(
    node: int,
    methods: dict[str, tuple[float, int]],
    names: np.ndarray,
    descriptions: np.ndarray,
    similar_nodes: List[int],
    *,
    dataset: str,
    setting: str,
    num_nodes: int,
    num_hyperedges: int,
    without_neigh: bool,
    max_title_len: int,
    max_desc_len: int,
) -> str:
    node_title = None
    node_desc = None
    neighbor_texts: list[tuple[str, str]] = []

    if uses_text(dataset, setting):
        node_title, node_desc = format_node_text(
            names,
            descriptions,
            node,
            max_title_len=max_title_len,
            max_desc_len=max_desc_len,
        )

        if not without_neigh and similar_nodes:
            for similar_node in similar_nodes:
                neighbor_texts.append(
                    format_node_text(
                        names,
                        descriptions,
                        similar_node,
                        max_title_len=max_title_len,
                        max_desc_len=max_desc_len,
                    )
                )

    return render_question(
        dataset=dataset,
        setting=setting,
        num_nodes=num_nodes,
        num_hyperedges=num_hyperedges,
        methods=methods,
        node_title=node_title,
        node_description=node_desc,
        neighbor_texts=neighbor_texts,
    )


def main() -> None:
    args = parse_args()
    args.dataset = normalize_dataset(args.dataset)
    bundle = load_hypergraph_bundle(args.dataset, args.trad_subdir)
    num_nodes = int(bundle["num_nodes"])
    num_he = int(bundle["num_hyperedges"])

    names, descriptions = load_node_text(
        dataset=args.dataset,
        setting=args.setting,
        rel_subdir=args.trad_subdir,
        num_nodes=num_nodes,
    )
    if len(names) != num_nodes:
        raise ValueError(f"node text rows ({len(names)}) != hypergraph nodes ({num_nodes})")

    topo_features = load_topo_features(args.dataset, bundle)
    include_neighbor_text = uses_text(args.dataset, args.setting) and not args.without_neigh

    one_hop: dict[int, list[int]] = {}
    neighbor_ctx: dict[str, Any] = {}
    if include_neighbor_text:
        one_hop = load_or_compute_one_hop(args.dataset, bundle)
        neighbor_ctx = build_neighbor_selection_context(bundle)

    texts: list[str] = []
    for node in range(num_nodes):
        picked: list[int] = []
        if include_neighbor_text:
            picked = select_neighbors(
                node,
                set(one_hop.get(node, [])),
                incident=neighbor_ctx["incident"],
                neigh_sizes=neighbor_ctx["neigh_sizes"],
                m6=neighbor_ctx["m6"],
                m31=neighbor_ctx["m31"],
                feats_norm=neighbor_ctx["feats_norm"],
                num_pick=args.num_neighbor,
            )
        texts.append(
            generate_text(
                node,
                topo_features[node],
                names,
                descriptions,
                picked,
                dataset=args.dataset,
                setting=args.setting,
                num_nodes=num_nodes,
                num_hyperedges=num_he,
                without_neigh=args.without_neigh,
                max_title_len=args.max_title_len,
                max_desc_len=args.max_desc_len,
            )
        )

    df = pd.DataFrame({"question": texts, "answer": "Error", "node_idx": range(len(texts))})
    out_dir = ensure_dir(response_dir(args.setting, args.dataset))
    qf = "question_wo_neigh.csv" if args.without_neigh else "question.csv"
    af = f"answer_{args.model}_wo_neigh_json.csv" if args.without_neigh else f"answer_{args.model}_json.csv"
    df["question"].to_csv(osp.join(out_dir, qf), index=False)
    df[["node_idx", "answer"]].to_csv(osp.join(out_dir, af), index=False, sep="\t")
    print(f"[generate_questions] Saved prompts to {out_dir}")


if __name__ == "__main__":
    main()