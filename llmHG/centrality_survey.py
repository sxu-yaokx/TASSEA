# -*- coding: utf-8 -*-
"""
综述（Chun et al.）Fig.2 中与 Prompt 邻域排序相关的度量实现与预计算。

选用并映射到实现的编号（至多五项）：
- **M1（Degree / 共现强度）**：节点关联超边数；对候选邻居 ``u`` 使用 ``|I(u) ∩ I(v)|``（与目标 ``v`` 共享超边数）作局部排序信号。
- **M2（Neighbor-scale / 邻域规模）**：共现邻域 ``|N(u)|``，刻画局部稠密程度，用于截断时的次要加权。
- **M6（Betweenness）**：在 **节点共现简单图**（共享超边则连边）上计算介数，识别跨群组桥接；大图时可采样近似。
- **PageRank diffusion proxy（非综述 M31）**：使用全局 PageRank 作为轻量扩散优先级；综述 M31 是 grounded-Laplacian 删除效应，二者不得混称。
- **Mean feature-cosine context proxy（非综述 M34）**：使用节点特征余弦作为情境性启发式；它不是论文 M34 的完整公式。

所有返回的张量长度均为 ``N``；成对量（M1 共享边数、特征余弦代理）在邻域步骤内按 ``(v,u)`` 即时计算。
"""
from __future__ import annotations

from typing import Dict, List, Set, Tuple

import networkx as nx
import torch


def build_cooccurrence_graph(neigh_sets: List[Set[int]]) -> nx.Graph:
    """由共现邻域集合构造无向简单图：``u`` 与 ``v`` 相邻当且仅当 ``v in neigh_sets[u]``。"""
    G = nx.Graph()
    n = len(neigh_sets)
    G.add_nodes_from(range(n))
    for u in range(n):
        for v in neigh_sets[u]:
            if v > u:
                G.add_edge(u, v)
    return G


def precompute_global_scores(
    G: nx.Graph,
    num_nodes: int,
    betweenness_sample_k: int | None = None,
) -> Dict[str, torch.Tensor]:
    """
    在共现图上预计算 M6（介数）与 PageRank 扩散代理（内部保留旧键名以兼容缓存）。

    参数:
        G: 共现图。
        num_nodes: 节点数。
        betweenness_sample_k: 若不为 None 且 ``num_nodes`` 较大，则使用 ``networkx`` 的 ``k`` 采样介数近似。

    返回:
        字典键 ``m6_betweenness``, ``m31_pagerank_proxy``，均为 ``[N]`` float32。
    """
    n = num_nodes
    if betweenness_sample_k is None:
        betweenness_sample_k = 512 if n > 2500 else None

    if betweenness_sample_k is not None and n > 1:
        bc = nx.betweenness_centrality(G, k=min(betweenness_sample_k, n), normalized=True, seed=0)
    else:
        bc = nx.betweenness_centrality(G, normalized=True)

    pr = nx.pagerank(G, alpha=0.15, max_iter=100, tol=1e-6)

    m6 = torch.zeros(n, dtype=torch.float32)
    m31 = torch.zeros(n, dtype=torch.float32)
    for i in range(n):
        m6[i] = float(bc.get(i, 0.0))
        m31[i] = float(pr.get(i, 0.0))
    return {"m6_betweenness": m6, "m31_pagerank_proxy": m31}


def row_normalize_features(features: torch.Tensor) -> torch.Tensor:
    """L2 按行归一化，供特征余弦情境代理使用（余弦等于归一化后的点积）。"""
    norms = features.norm(dim=1, keepdim=True).clamp(min=1e-12)
    return features / norms


def shared_hyperedge_count(
    incident: List[Set[int]], u: int, v: int
) -> int:
    """|I(u) ∩ I(v)|，即 M1 局部共现强度。"""
    return len(incident[u] & incident[v])


def rank_select_neighbors(
    v: int,
    candidates: Set[int],
    *,
    incident: List[Set[int]],
    neigh_sizes: List[int],
    m6: torch.Tensor,
    m31: torch.Tensor,
    feats_norm: torch.Tensor,
    num_pick: int,
    weights: Tuple[float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0),
) -> List[int]:
    """
    在候选集 ``candidates`` 上按组合得分排序并截断为 ``num_pick`` 个邻居。

    归一化：对每个分量在候选集上做 min-max 到 ``[0,1]``，缺失常数列时退化为全零列。
    """
    cands = [u for u in candidates if u != v]
    if len(cands) <= num_pick:
        return cands

    def _minmax(vals: List[float]) -> List[float]:
        lo, hi = min(vals), max(vals)
        if hi - lo < 1e-12:
            return [0.0 for _ in vals]
        return [(x - lo) / (hi - lo) for x in vals]

    m1 = [float(shared_hyperedge_count(incident, u, v)) for u in cands]
    m2 = [float(neigh_sizes[u]) ** 0.5 for u in cands]
    m6v = [float(m6[u].item()) for u in cands]
    m31v = [float(m31[u].item()) for u in cands]
    m34v = [float((feats_norm[v] * feats_norm[u]).sum().item()) for u in cands]

    z1, z2, z3, z4, z5 = map(_minmax, (m1, m2, m6v, m31v, m34v))
    w1, w2, w3, w4, w5 = weights
    scored = [
        (
            i,
            w1 * z1[i] + w2 * z2[i] + w3 * z3[i] + w4 * z4[i] + w5 * z5[i],
        )
        for i in range(len(cands))
    ]
    scored.sort(key=lambda t: t[1], reverse=True)
    top_idx = [i for i, _ in scored[:num_pick]]
    return [cands[i] for i in top_idx]
