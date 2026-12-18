"""Lightweight project constants shared by plotting and experiment modules."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "experiment_artifacts/unified_aux_ablations_20261017"
DATASETS = ("cora", "NTU2012", "twitch", "coauthor_dblp")
CHAT_MODELS = ("qwen3.8-max-0902", "qwen3.7-plus-2026-05-26")
EMBED_MODEL = "qwen3.7-text-embedding"
