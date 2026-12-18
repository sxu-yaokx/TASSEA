# -*- coding: utf-8 -*-
"""Load embedding tensors and parse llmHG embedding filenames."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from llmHG.paths import (
    TEXT_EMB_ROOT,
    TEXT_PREFIX_TO_SETTING,
    text_emb_dir,
)


def parse_emb_filename(name: str) -> dict[str, Any]:
    """Parse embedding metadata from new explicit names or legacy names.

    New format::

        title[_abstract]_llm-{llm}_emb-{encoder}_dim-{dim}[_wo_neigh].pt

    Legacy format is still accepted::

        title[_abstract]_{llm}_{encoder}_{dim}[_wo_neigh].pt
    """
    stem = Path(name).name
    if stem.endswith(".pt"):
        stem = stem[:-3]

    wo_neigh = False
    if stem.endswith("_wo_neigh"):
        wo_neigh = True
        stem = stem[: -len("_wo_neigh")]

    llm_marker = "_llm-"
    emb_marker = "_emb-"
    dim_marker = "_dim-"
    if llm_marker in stem and emb_marker in stem and dim_marker in stem:
        llm_pos = stem.index(llm_marker)
        emb_pos = stem.index(emb_marker, llm_pos + len(llm_marker))
        dim_pos = stem.index(dim_marker, emb_pos + len(emb_marker))

        text_prefix = stem[:llm_pos]
        llm_model = stem[llm_pos + len(llm_marker) : emb_pos]
        enc_model = stem[emb_pos + len(emb_marker) : dim_pos]
        dim_str = stem[dim_pos + len(dim_marker) :]

        if not dim_str.isdigit():
            raise ValueError(f"Invalid embedding dim in filename: {name!r}")
        setting = TEXT_PREFIX_TO_SETTING.get(text_prefix)
        if setting is None:
            raise ValueError(f"Unknown text prefix {text_prefix!r} in {name!r}")

        return {
            "text_prefix": text_prefix,
            "setting": setting,
            "llm_model": llm_model,
            "enc_model": enc_model,
            "dim": int(dim_str),
            "wo_neigh": wo_neigh,
        }

    parts = stem.split("_")
    if len(parts) < 4:
        raise ValueError(
            f"Invalid embedding filename: {name!r}. "
            "Expected title[_abstract]_llm-<llm>_emb-<enc>_dim-<dim>.pt"
        )

    dim_str = parts[-1]
    if not dim_str.isdigit():
        raise ValueError(f"Invalid embedding dim in filename: {name!r}")

    enc_model = parts[-2]
    llm_model = parts[-3]
    text_prefix = "_".join(parts[:-3])

    setting = TEXT_PREFIX_TO_SETTING.get(text_prefix)
    if setting is None:
        raise ValueError(f"Unknown text prefix {text_prefix!r} in {name!r}")

    return {
        "text_prefix": text_prefix,
        "setting": setting,
        "llm_model": llm_model,
        "enc_model": enc_model,
        "dim": int(dim_str),
        "wo_neigh": wo_neigh,
    }


def resolve_emb_data_path(
    use_emb_data: str,
    dataset: str | None = None,
    emb_root: str | Path | None = None,
) -> Path:
    """Resolve --use_emb_data to an existing embedding file path.

    When ``dataset`` is provided, relative filenames are resolved only inside
    that dataset's embedding directory. This prevents accidentally training on
    a same-named embedding from another dataset.
    """
    path = Path(use_emb_data)
    if path.is_file():
        return path.resolve()

    filename = path.name
    roots: list[Path] = []
    if emb_root is not None:
        roots.append(Path(emb_root))
    if dataset is not None:
        roots.append(text_emb_dir(dataset))
    else:
        roots.append(TEXT_EMB_ROOT)

    seen: set[Path] = set()
    searched_paths: list[Path] = []
    for root in roots:
        root = root.resolve()
        if root in seen:
            continue
        seen.add(root)
        candidate = root / filename
        searched_paths.append(candidate)
        if candidate.is_file():
            return candidate.resolve()

    if dataset is None:
        for sub in TEXT_EMB_ROOT.glob("*"):
            if sub.is_dir():
                candidate = sub / filename
                searched_paths.append(candidate)
                if candidate.is_file():
                    return candidate.resolve()

    searched = ", ".join(str(p) for p in searched_paths)
    raise FileNotFoundError(f"Embedding file not found: {filename} (searched: {searched})")

def load_emb_data_file(path: str | Path) -> torch.Tensor:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Embedding file not found: {path}")
    x = torch.load(str(path), map_location="cpu")
    if not torch.is_tensor(x):
        raise TypeError(f"Expected torch.Tensor, got {type(x)}")
    return x.to(torch.float32)


def load_text_emb(
    *,
    dataset: str,
    setting: str,
    llm_model: str,
    enc_model: str,
    dim: int,
    wo_neigh: bool = False,
) -> torch.Tensor:
    """Load an embedding by constructing its canonical filename."""
    from llmHG.paths import build_emb_filename

    fname = build_emb_filename(
        setting=setting,
        llm_model=llm_model,
        enc_model=enc_model,
        dim=dim,
        wo_neigh=wo_neigh,
    )
    path = text_emb_dir(dataset) / fname
    return load_emb_data_file(path)


# Backward-compatible alias.
load_dhg_hypergraph_emb = load_text_emb
