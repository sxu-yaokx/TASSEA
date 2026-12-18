# -*- coding: utf-8 -*-
"""
灏?title[/abstract] + LLM answer 缂栫爜涓鸿妭鐐?embedding锛屽啓鍏?``llmHG/data/text_emb/{dataset}/``銆?

鏂囦欢鍚?:

    title[_abstract]_{llm}_{enc_full}_{dim}[_wo_neigh].pt

淇濈暀 SBERT / Qwen3 / OpenAI / Jina 绛夌幇鏈夌紪鐮佸櫒璋冪敤瀹炵幇銆?
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Callable, List

import numpy as np
import pandas as pd
import torch
import tqdm
from sentence_transformers import SentenceTransformer
from dhgbench.lib_utils.experiment_recorder import sha256_file

from llmHG.paths import (
    LLMHG_DIR,
    build_emb_filename,
    ensure_dir,
    response_dir,
    text_emb_dir,
    trad_subdir,
)
from llmHG.prompts import SUPPORTED_DATASETS

NODE_TYPES = {"cora": "paper", "pubmed": "paper", "citeseer": "paper", "coauthor_cora": "paper", "coauthor_dblp": "paper", "NTU2012": "visual sample"}
TEXT_TEMPLATE = (
    "The node type is {}. The node description is {}. The additional node description is {}."
)
BASE_TEXT_TEMPLATE = "The node type is {}. The node description is {}."
TEXT_CONTROL_CHOICES = ("full", "title_abstract_only", "shuffled_answer")


def l2_normalize_np(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, eps)


def is_wo_neigh_answer_file(answer_file: str | Path) -> bool:
    name = Path(answer_file).name
    return name.endswith("_wo_neigh.csv") or name.endswith("_wo_neigh_json.csv")


def parse_llm_model_from_answer_file(answer_file: str | Path) -> str:
    name = Path(answer_file).name
    if not name.startswith("answer_") or not name.endswith(".csv"):
        raise ValueError(f"Invalid answer_file={answer_file}")
    llm_model = name[len("answer_") : -len(".csv")]
    for suffix in ("_wo_neigh_json", "_wo_neigh", "_json"):
        if llm_model.endswith(suffix):
            llm_model = llm_model[: -len(suffix)]
            break
    if not llm_model:
        raise ValueError(f"Could not parse llm_model from {answer_file}")
    return llm_model


def collect_answer_files(resp_dir: Path, answer_file: str | None) -> list[Path]:
    if answer_file is not None:
        ans_path = resp_dir / answer_file
        if not ans_path.is_file():
            raise FileNotFoundError(f"Answer file not found: {ans_path}")
        return [ans_path]
    if not resp_dir.is_dir():
        raise FileNotFoundError(f"Response directory not found: {resp_dir}")
    files = sorted(resp_dir.glob("answer_*.csv"))
    if not files:
        raise FileNotFoundError(f"No answer_*.csv in {resp_dir}")
    return files


def load_default_texts(dataset: str, setting: str) -> list[str]:
    if setting == "text_free":
        from llmHG.generate_questions import load_hypergraph_bundle

        bundle = load_hypergraph_bundle(dataset)
        return ["na"] * bundle["num_nodes"]

    base = LLMHG_DIR.parent / "data" / "trad_data" / trad_subdir(dataset)
    titles_path = base / "title_hypergraph.npy"
    abstracts_path = base / "abstract_hypergraph.npy"
    if not titles_path.is_file():
        raise FileNotFoundError(
            f"Missing text file: {titles_path}. Use --setting text_free for no-text datasets."
        )

    titles = np.load(titles_path, allow_pickle=True)
    if setting == "text_limit":
        return [str(t) for t in titles]
    if not abstracts_path.is_file():
        raise FileNotFoundError(f"Missing text file: {abstracts_path}")
    abstracts = np.load(abstracts_path, allow_pickle=True)
    return [" ".join(map(str, pair)) for pair in zip(titles, abstracts)]

def load_addition_text(ans_path: Path, *, expected_rows: int, setting: str) -> list[str]:
    """Load answers only when every dataset node has one valid, ordered row."""
    df = pd.read_csv(ans_path, sep="\t")
    missing_columns = {"node_idx", "answer"} - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing columns {sorted(missing_columns)} in {ans_path}")
    if len(df) != expected_rows:
        raise ValueError(
            f"Row mismatch: expected {expected_rows}, found {len(df)} in {ans_path}"
        )

    node_indices = pd.to_numeric(df["node_idx"], errors="coerce")
    if node_indices.isna().any():
        raise ValueError(f"Non-numeric node_idx found in {ans_path}")
    actual_indices = node_indices.astype(np.int64).to_numpy()
    expected_indices = np.arange(expected_rows, dtype=np.int64)
    if not np.array_equal(actual_indices, expected_indices):
        raise ValueError(
            f"node_idx must be exactly 0..{expected_rows - 1} in row order: {ans_path}"
        )

    answers = df["answer"].fillna("").astype(str).str.strip()
    invalid = answers.eq("") | answers.str.casefold().eq("error")
    if invalid.any():
        bad_rows = np.flatnonzero(invalid.to_numpy())[:10].tolist()
        raise ValueError(f"Empty/Error answers at rows {bad_rows} in {ans_path}")

    if setting == "text_free":
        required_keys = {
            "structural_role",
            "incident_hyperedge_pattern",
            "neighborhood_density",
            "feature_similarity_profile",
            "uncertainty",
            "summary",
        }
        for row_idx, answer in enumerate(answers):
            try:
                payload = json.loads(answer)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid text_free JSON at row {row_idx} in {ans_path}: {exc}"
                ) from exc
            if not isinstance(payload, dict) or not required_keys.issubset(payload):
                missing_keys = sorted(required_keys - set(payload)) if isinstance(payload, dict) else sorted(required_keys)
                raise ValueError(
                    f"Invalid text_free schema at row {row_idx}; missing {missing_keys} in {ans_path}"
                )

    return answers.tolist()


def deterministic_derangement(size: int, seed: int) -> np.ndarray:
    """Return a reproducible permutation with no fixed points."""
    if size < 2:
        raise ValueError("A shuffled-answer control requires at least two nodes")
    rng = np.random.default_rng(seed)
    identity = np.arange(size, dtype=np.int64)
    for _ in range(10_000):
        permutation = rng.permutation(size)
        if not np.any(permutation == identity):
            return permutation.astype(np.int64, copy=False)
    offset = 1 + (abs(seed) % (size - 1))
    return np.roll(identity, offset)


def control_llm_model_tag(
    llm_model: str, text_control: str, control_seed: int
) -> str:
    if text_control == "full":
        return llm_model
    if text_control == "title_abstract_only":
        return "none-title-only"
    if text_control == "shuffled_answer":
        return f"{llm_model}-shuffled-seed{control_seed}"
    raise ValueError(f"Unsupported text_control: {text_control}")


def build_texts(
    dataset: str,
    setting: str,
    ans_path: Path,
    *,
    text_control: str = "full",
    control_seed: int = 0,
) -> list[str]:
    if text_control not in TEXT_CONTROL_CHOICES:
        raise ValueError(f"Unsupported text_control: {text_control}")
    default_text = load_default_texts(dataset, setting)
    add_text = load_addition_text(
        ans_path, expected_rows=len(default_text), setting=setting
    )
    if len(default_text) != len(add_text):
        raise ValueError(
            f"Row mismatch: default_text={len(default_text)}, answers={len(add_text)} in {ans_path}"
        )
    node_type = NODE_TYPES.get(dataset, "node")
    if text_control == "title_abstract_only":
        return [
            BASE_TEXT_TEMPLATE.format(node_type, description)
            for description in default_text
        ]
    if text_control == "shuffled_answer":
        permutation = deterministic_derangement(len(add_text), control_seed)
        add_text = [add_text[int(index)] for index in permutation]
    texts: list[str] = []
    for i in range(len(add_text)):
        desc = default_text[i] if setting != "text_free" else "na"
        texts.append(TEXT_TEMPLATE.format(node_type, desc, add_text[i]))
    return texts


def encode_texts_sbert(texts: List[str], enc_model: str, dim: int, batch_size: int) -> torch.Tensor:
    models = {
        "albert": "paraphrase-albert-small-v2",
        "roberta": "all-distilroberta-v1",
        "minilm": "all-MiniLM-L12-v2",
        "mpnet": "all-mpnet-base-v2",
    }
    model = SentenceTransformer(models[enc_model])
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if dim < embeddings.shape[1]:
        embeddings = l2_normalize_np(embeddings[:, :dim])
    elif dim > embeddings.shape[1]:
        raise ValueError(f"{enc_model} outputs {embeddings.shape[1]} dims, requested {dim}")
    return torch.as_tensor(embeddings, dtype=torch.float32)


def encode_texts_qwen3(texts: List[str], dim: int, batch_size: int) -> torch.Tensor:
    model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", trust_remote_code=True)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if dim < embeddings.shape[1]:
        embeddings = l2_normalize_np(embeddings[:, :dim])
    elif dim > embeddings.shape[1]:
        raise ValueError(f"Qwen3 outputs {embeddings.shape[1]} dims, requested {dim}")
    return torch.as_tensor(embeddings, dtype=torch.float32)


def encode_texts_openai_3_large(
    texts: List[str], dim: int, batch_size: int, api_key: str | None = None
) -> torch.Tensor:
    from openai import OpenAI

    client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
    if not (1 <= dim <= 3072):
        raise ValueError("For text-embedding-3-large, --dim should be in [1, 3072].")
    all_embeddings: list[list[float]] = []
    for i in tqdm.tqdm(range(0, len(texts), batch_size), desc="Encoding with OpenAI"):
        batch_texts = texts[i : i + batch_size]
        response = client.embeddings.create(
            model="text-embedding-3-large",
            input=batch_texts,
            dimensions=dim,
        )
        all_embeddings.extend([item.embedding for item in response.data])
    embeddings = l2_normalize_np(np.asarray(all_embeddings, dtype=np.float32))
    return torch.as_tensor(embeddings, dtype=torch.float32)


def encode_texts_jina_v3(texts: List[str], dim: int, batch_size: int) -> torch.Tensor:
    allowed_dims = {32, 64, 128, 256, 512, 768, 1024}
    if dim not in allowed_dims:
        raise ValueError(f"jina-embeddings-v3 supports dims {sorted(allowed_dims)}, got {dim}")
    model = SentenceTransformer(
        "jinaai/jina-embeddings-v3",
        trust_remote_code=True,
        truncate_dim=dim,
    )
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        task="classification",
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if dim < embeddings.shape[1]:
        embeddings = l2_normalize_np(embeddings[:, :dim])
    elif dim > embeddings.shape[1]:
        raise ValueError(f"jina-v3 outputs {embeddings.shape[1]} dims, requested {dim}")
    return torch.as_tensor(embeddings, dtype=torch.float32)


def build_encoder(args: argparse.Namespace) -> Callable[[List[str]], torch.Tensor]:
    if args.enc_model in {"albert", "roberta", "minilm", "mpnet"}:
        return lambda texts: encode_texts_sbert(texts, args.enc_model, args.dim, args.batch_size)
    if args.enc_model == "qwen3":
        return lambda texts: encode_texts_qwen3(texts, args.dim, args.batch_size)
    if args.enc_model == "openai-3-large":
        return lambda texts: encode_texts_openai_3_large(
            texts, args.dim, args.batch_size, api_key=args.openai_api_key
        )
    if args.enc_model == "jina-v3":
        return lambda texts: encode_texts_jina_v3(texts, args.dim, args.batch_size)
    raise ValueError(f"Unsupported enc_model: {args.enc_model}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Encode node texts for DHG hypergraph LLM pipeline")
    p.add_argument("--dataset", type=str, default="cora", choices=sorted(SUPPORTED_DATASETS))
    p.add_argument(
        "--enc_model",
        type=str,
        default="qwen3",
        choices=["albert", "roberta", "minilm", "mpnet", "qwen3", "openai-3-large", "jina-v3"],
    )
    p.add_argument("--setting", type=str, default="text_limit", choices=["text_limit", "text_rich", "text_free"])
    p.add_argument("--dim", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--answer_file", type=str, default=None)
    p.add_argument(
        "--text_control",
        choices=TEXT_CONTROL_CHOICES,
        default="full",
        help=(
            "full encodes aligned title/abstract/answer text; "
            "title_abstract_only excludes answers; shuffled_answer applies a "
            "deterministic answer derangement while preserving each node's own text."
        ),
    )
    p.add_argument(
        "--control_seed",
        type=int,
        default=0,
        help="Seed for the shuffled_answer derangement.",
    )
    p.add_argument("--openai_api_key", type=str, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if args.text_control != "full" and args.setting != "text_rich":
        p.error("--text_control attribution controls require --setting text_rich")
    return args


def _embedding_meta_path(out_path: Path) -> Path:
    return out_path.with_suffix(out_path.suffix + ".meta.json")


def _should_skip_cached_output(
    out_path: Path, ans_path: Path, args: argparse.Namespace
) -> bool:
    if not out_path.exists() or args.overwrite:
        return False
    meta_path = _embedding_meta_path(out_path)
    if not meta_path.is_file():
        print(
            f"[Skip][legacy cache: provenance unavailable] {out_path}. "
            "Use --overwrite once to create a source-hash sidecar."
        )
        return True
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Invalid embedding metadata: {meta_path}") from exc
    expected = {
        "answer_sha256": sha256_file(ans_path),
        "setting": args.setting,
        "enc_model": args.enc_model,
        "dim": args.dim,
    }
    if args.text_control != "full" or "text_control" in metadata:
        expected["text_control"] = args.text_control
        expected["control_seed"] = args.control_seed
    mismatches = {
        key: (metadata.get(key), value)
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    if mismatches:
        raise RuntimeError(
            f"Stale embedding cache {out_path}; metadata mismatches={mismatches}. "
            "Re-run with --overwrite."
        )
    print(f"[Skip][verified source hash] {out_path}")
    return True


def _write_embedding_metadata(
    out_path: Path,
    ans_path: Path,
    args: argparse.Namespace,
    *,
    text_count: int,
) -> None:
    metadata = {
        "schema_version": 2,
        "answer_file": str(ans_path.resolve()),
        "answer_sha256": sha256_file(ans_path),
        "answer_used_in_text": args.text_control != "title_abstract_only",
        "embedding_sha256": sha256_file(out_path),
        "dataset": args.dataset,
        "setting": args.setting,
        "enc_model": args.enc_model,
        "dim": args.dim,
        "text_control": args.text_control,
        "control_seed": args.control_seed,
        "text_count": text_count,
    }
    if args.setting != "text_free":
        base = LLMHG_DIR.parent / "data" / "trad_data" / trad_subdir(args.dataset)
        title_path = base / "title_hypergraph.npy"
        metadata["title_file"] = str(title_path.resolve())
        metadata["title_sha256"] = sha256_file(title_path)
        abstract_path = base / "abstract_hypergraph.npy"
        if abstract_path.is_file():
            metadata["abstract_file"] = str(abstract_path.resolve())
            metadata["abstract_sha256"] = sha256_file(abstract_path)
    if args.text_control == "shuffled_answer":
        permutation = deterministic_derangement(text_count, args.control_seed)
        metadata["answer_permutation_sha256"] = hashlib.sha256(
            permutation.astype("<i8", copy=False).tobytes()
        ).hexdigest()
        metadata["answer_permutation_fixed_points"] = int(
            np.count_nonzero(permutation == np.arange(text_count))
        )
    meta_path = _embedding_meta_path(out_path)
    temporary = meta_path.with_suffix(meta_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(meta_path)


def encode_one_answer_file(
    args: argparse.Namespace,
    ans_path: Path,
    out_dir: Path,
    encoder: Callable[[List[str]], torch.Tensor],
) -> bool:
    llm_model = parse_llm_model_from_answer_file(ans_path.name)
    output_llm_model = control_llm_model_tag(
        llm_model, args.text_control, args.control_seed
    )
    wo_neigh = is_wo_neigh_answer_file(ans_path.name)
    out_name = build_emb_filename(
        setting=args.setting,
        llm_model=output_llm_model,
        enc_model=args.enc_model,
        dim=args.dim,
        wo_neigh=wo_neigh,
    )
    out_path = out_dir / out_name
    if _should_skip_cached_output(out_path, ans_path, args):
        return False

    print("=" * 80)
    print(f"[Encode] answer: {ans_path}")
    print(
        f"[Encode] llm_model: {llm_model}, text_control={args.text_control}, "
        f"control_seed={args.control_seed}, wo_neigh={wo_neigh}"
    )
    print(f"[Encode] output: {out_path}")

    texts = build_texts(
        args.dataset,
        args.setting,
        ans_path,
        text_control=args.text_control,
        control_seed=args.control_seed,
    )
    embeddings = encoder(texts)
    if embeddings.shape[0] != len(texts) or embeddings.shape[1] != args.dim:
        raise RuntimeError(
            f"Unexpected embedding shape {tuple(embeddings.shape)}, "
            f"expected ({len(texts)}, {args.dim})"
        )
    torch.save(embeddings, out_path)
    _write_embedding_metadata(
        out_path, ans_path, args, text_count=len(texts)
    )
    print(f"[Done] shape={tuple(embeddings.shape)}")
    return True


def main() -> None:
    args = parse_args()
    resp_dir = response_dir(args.setting, args.dataset)
    out_dir = ensure_dir(text_emb_dir(args.dataset))
    answer_files = collect_answer_files(resp_dir, args.answer_file)

    pending: list[Path] = []
    for ans_path in answer_files:
        llm_model = parse_llm_model_from_answer_file(ans_path.name)
        output_llm_model = control_llm_model_tag(
            llm_model, args.text_control, args.control_seed
        )
        wo_neigh = is_wo_neigh_answer_file(ans_path.name)
        out_path = out_dir / build_emb_filename(
            setting=args.setting,
            llm_model=output_llm_model,
            enc_model=args.enc_model,
            dim=args.dim,
            wo_neigh=wo_neigh,
        )
        if _should_skip_cached_output(out_path, ans_path, args):
            continue
        pending.append(ans_path)

    if not pending:
        print("No pending answer files.")
        return

    encoder = build_encoder(args)
    generated = 0
    for ans_path in pending:
        if encode_one_answer_file(args, ans_path, out_dir, encoder):
            generated += 1
    print(f"[encode_text] Generated {generated} file(s) under {out_dir}")


if __name__ == "__main__":
    main()


'''
python -m llmHG.encode_text --dataset cora --setting text_rich --answer_file answer_qwen3.6-plus_json.csv

python -m llmHG.encode_text --dataset cora --setting text_rich --answer_file answer_qwen3.6-plus_wo_neigh.csv --dim 1024 --overwrite



'''
