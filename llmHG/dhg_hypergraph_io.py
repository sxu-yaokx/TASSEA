# -*- coding: utf-8 -*-
"""
DHG 传统超图数据集（如 co-citation Cora）的 I/O。

与 ``dhgbench.lib_dataset.load_other_datasets.load_dataset`` 对齐要点：
- 超边字典 ``hypergraph`` 的 **键遍历顺序** 与 ``load_dataset`` 中 ``for he in hypergraph.keys()`` 一致，
  从而影响超边端点展开顺序；本模块在需要显式超边下标时，使用 ``list(hypergraph.keys())`` 的枚举顺序。
- 节点编号为 ``0 .. N-1``，与 ``features``、``labels`` 行号一致。
"""
from __future__ import annotations

import os.path as osp
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch


def _repo_root() -> Path:
    """``llmHG`` 的父目录，即仓库根。"""
    return Path(__file__).resolve().parent.parent


def features_to_float_tensor(features: Any) -> torch.Tensor:
    """
    将 ``features.pickle`` 中的对象转为 ``float32`` 稠密张量 ``[N, F]``。

    对 ``scipy.sparse`` 矩阵调用 ``todense()``，与 ``load_dataset`` 中对非 actor/amazon 数据集的处理一致。
    """
    try:
        import scipy.sparse as sp  # type: ignore

        if sp.issparse(features):
            features = features.todense()
    except Exception:
        pass

    if not torch.is_tensor(features):
        features = torch.as_tensor(features, dtype=torch.float32)
    else:
        features = features.to(torch.float32)
    if features.dim() == 1:
        features = features.unsqueeze(1)
    return features.contiguous()


def load_trad_hypergraph_bundle(
    rel_subdir: str = "cocitation/cora",
    repo_root: Path | None = None,
) -> Dict[str, Any]:
    """
    从 ``data/trad_data/<rel_subdir>/`` 加载超图与节点表。

    参数:
        rel_subdir: ``trad_data`` 下的相对路径，默认 ``cocitation/cora``（DHG-Cora）。
        repo_root: 仓库根；默认自动解析。

    返回:
        字典，键包括：
        - ``hypergraph``: 原始 dict，值为单条超边内的节点 id 列表。
        - ``hyperedge_key_order``: ``list(hypergraph.keys())``，顺序与 ``load_dataset`` 一致。
        - ``features``: ``[N, F]`` float32。
        - ``labels``: ``[N]`` long。
        - ``num_nodes``, ``num_hyperedges``。
    """
    root = repo_root or _repo_root()
    base = root / "data" / "trad_data" / rel_subdir.replace("\\", "/")

    with open(base / "hypergraph.pickle", "rb") as f:
        hypergraph = pickle.load(f)
    with open(base / "features.pickle", "rb") as f:
        features_raw = pickle.load(f)
    with open(base / "labels.pickle", "rb") as f:
        labels_raw = pickle.load(f)

    features = features_to_float_tensor(features_raw)
    labels = torch.as_tensor(labels_raw, dtype=torch.long).view(-1)

    num_nodes = int(features.shape[0])
    if labels.numel() != num_nodes:
        raise ValueError(f"labels 长度 {labels.numel()} 与特征行数 {num_nodes} 不一致")

    # 校验超边中节点 id 落在合法范围（非显然：尽早发现损坏 pickle）
    for nodes in hypergraph.values():
        for v in nodes:
            if v < 0 or v >= num_nodes:
                raise ValueError(f"超边中存在非法节点 id: {v}, N={num_nodes}")

    return {
        "hypergraph": hypergraph,
        "hyperedge_key_order": list(hypergraph.keys()),
        "features": features,
        "labels": labels,
        "num_nodes": num_nodes,
        "num_hyperedges": len(hypergraph),
        "data_dir": str(base),
    }


def node_incident_hyperedges(hypergraph: Dict[Any, List[int]], num_nodes: int) -> List[set]:
    """
    对每个节点，收集其关联的超边下标集合（下标为 ``hyperedge_key_order`` 中的枚举顺序）。

    复杂度约 ``O( sum_e |e| )``。
    """
    order = list(hypergraph.keys())
    he_index = {k: i for i, k in enumerate(order)}
    incident: List[set] = [set() for _ in range(num_nodes)]
    for key, nodes in hypergraph.items():
        hi = he_index[key]
        for v in nodes:
            incident[v].add(hi)
    return incident


def cooccurrence_neighbors(
    hypergraph: Dict[Any, List[int]], num_nodes: int
) -> List[set]:
    """
    基于「同处至少一条超边」定义共现邻域：``N(v) = { u != v | 存在超边同时包含 u,v }``。
    """
    neigh: List[set] = [set() for _ in range(num_nodes)]
    for nodes in hypergraph.values():
        uniq = list(dict.fromkeys(nodes))  # 保序去重，避免自环在超边内重复
        for i, u in enumerate(uniq):
            for v in uniq[i + 1 :]:
                neigh[u].add(v)
                neigh[v].add(u)
    return neigh
