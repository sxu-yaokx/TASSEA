# -*- coding: utf-8 -*-
"""Prompt templates and dataset metadata for llmHG question generation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

CLASSIFICATION_JSON = "classification_json"
STRUCTURAL_PROFILE_JSON = "structural_profile_json"

TEXT_DATASETS = frozenset({"cora", "pubmed", "coauthor_cora"})
TEXT_FREE_DATASETS = frozenset(
    {
        "citeseer",
        "coauthor_dblp",
        "NTU2012",
        "ModelNet40",
        "walmart-trips",
        "walmart-trips-100",
        "trivago",
        "actor",
        "amazon",
        "twitch",
        "pokec",
        "yelp",
    }
)


CLASSES: dict[str, tuple[str, ...]] = {
    "cora": (
        "Case Based",
        "Genetic Algorithms",
        "Neural Networks",
        "Probabilistic Methods",
        "Reinforcement Learning",
        "Rule Learning",
        "Theory",
    ),
    "pubmed": (
        "Diabetes Mellitus Type 1",
        "Diabetes Mellitus Type 2",
        "Experimental Diabetes",
    ),
}
CLASSES["coauthor_cora"] = CLASSES["cora"]


@dataclass(frozen=True)
class PromptSpec:
    graph_type: str
    node_type: str
    hyperedge_type: str
    has_text: bool
    default_mode: str
    classes: tuple[str, ...] = ()


DATASET_PROMPTS: dict[str, PromptSpec] = {
    "cora": PromptSpec(
        graph_type="co-citation hypergraph",
        node_type="paper",
        hyperedge_type="co-cited paper group",
        has_text=True,
        default_mode=CLASSIFICATION_JSON,
        classes=CLASSES["cora"],
    ),
    "pubmed": PromptSpec(
        graph_type="co-citation hypergraph",
        node_type="paper",
        hyperedge_type="co-cited biomedical paper group",
        has_text=True,
        default_mode=CLASSIFICATION_JSON,
        classes=CLASSES["pubmed"],
    ),
    "coauthor_cora": PromptSpec(
        graph_type="co-authorship hypergraph",
        node_type="paper",
        hyperedge_type="set of papers connected by a common author",
        has_text=True,
        default_mode=CLASSIFICATION_JSON,
        classes=CLASSES["coauthor_cora"],
    ),
    "citeseer": PromptSpec(
        graph_type="co-citation hypergraph",
        node_type="paper",
        hyperedge_type="co-cited paper group",
        has_text=False,
        default_mode=STRUCTURAL_PROFILE_JSON,
    ),
    "coauthor_dblp": PromptSpec(
        graph_type="co-authorship hypergraph",
        node_type="paper",
        hyperedge_type="set of papers connected by a common author",
        has_text=False,
        default_mode=STRUCTURAL_PROFILE_JSON,
    ),
    "NTU2012": PromptSpec(
        graph_type="visual sample similarity hypergraph",
        node_type="visual sample",
        hyperedge_type="high-order visual similarity group",
        has_text=False,
        default_mode=STRUCTURAL_PROFILE_JSON,
    ),
    "ModelNet40": PromptSpec(
        graph_type="3D object similarity hypergraph",
        node_type="3D object sample",
        hyperedge_type="high-order object similarity group",
        has_text=False,
        default_mode=STRUCTURAL_PROFILE_JSON,
    ),
    "walmart-trips": PromptSpec(
        graph_type="shopping basket hypergraph",
        node_type="product item",
        hyperedge_type="shopping trip containing co-purchased items",
        has_text=False,
        default_mode=STRUCTURAL_PROFILE_JSON,
    ),
    "walmart-trips-100": PromptSpec(
        graph_type="shopping basket hypergraph",
        node_type="product item",
        hyperedge_type="shopping trip containing co-purchased items",
        has_text=False,
        default_mode=STRUCTURAL_PROFILE_JSON,
    ),
    "trivago": PromptSpec(
        graph_type="travel interaction hypergraph",
        node_type="travel entity",
        hyperedge_type="session or interaction group",
        has_text=False,
        default_mode=STRUCTURAL_PROFILE_JSON,
    ),
    "actor": PromptSpec(
        graph_type="actor relation hypergraph",
        node_type="actor",
        hyperedge_type="movie cast or shared production group",
        has_text=False,
        default_mode=STRUCTURAL_PROFILE_JSON,
    ),
    "amazon": PromptSpec(
        graph_type="rating interaction hypergraph",
        node_type="rating entity",
        hyperedge_type="rating or co-review interaction group",
        has_text=False,
        default_mode=STRUCTURAL_PROFILE_JSON,
    ),
    "twitch": PromptSpec(
        graph_type="gamer interaction hypergraph",
        node_type="gamer",
        hyperedge_type="shared gamer interaction group",
        has_text=False,
        default_mode=STRUCTURAL_PROFILE_JSON,
    ),
    "pokec": PromptSpec(
        graph_type="social interaction hypergraph",
        node_type="user",
        hyperedge_type="social relation or interaction group",
        has_text=False,
        default_mode=STRUCTURAL_PROFILE_JSON,
    ),
    "yelp": PromptSpec(
        graph_type="restaurant business hypergraph",
        node_type="restaurant",
        hyperedge_type="location, business, or co-occurrence group",
        has_text=False,
        default_mode=STRUCTURAL_PROFILE_JSON,
    ),
}

SUPPORTED_DATASETS = frozenset(DATASET_PROMPTS)

DATASET_ALIASES = {
    "DBLP-CA": "coauthor_dblp",
    "dblp-ca": "coauthor_dblp",
    "dblp_ca": "coauthor_dblp",
    "coauthor-dblp": "coauthor_dblp",
    "Walmart": "walmart-trips-100",
    "walmart": "walmart-trips-100",
    "Trivago": "trivago",
    "Actor": "actor",
    "Amazon-ratings": "amazon",
    "Amazon-Ratings": "amazon",
    "amazon-ratings": "amazon",
    "Ratings": "amazon",
    "ratings": "amazon",
    "Twitch-gamers": "twitch",
    "Twitch-Gamers": "twitch",
    "twitch-gamers": "twitch",
    "Gamers": "twitch",
    "gamers": "twitch",
    "Pokec": "pokec",
    "Yelp": "yelp",
}

SUPPORTED_DATASET_NAMES = frozenset(SUPPORTED_DATASETS | frozenset(DATASET_ALIASES))

BASE_TEMPLATE = (
    "Given a node from a {graph_type}, where the node type is {node_type} "
    "with {num_nodes} nodes and {num_hyperedges} hyperedges. "
    "Each hyperedge represents a {hyperedge_type}. "
)

NODE_TEXT_TEMPLATE = "The textual node name is {title}. The node description is {description}. "

NEIGHBOR_HEADER = "The following are the connectivity information of the similar nodes: "
NEIGHBOR_TEXT_TEMPLATE = "[Similar node {idx}] Title: {title}. Description: {description}. "

PROPERTY_TEMPLATE = 'The value of property "{name}" is {value:.4f}, ranked at {rank} among {num_nodes} nodes. '

CLASSIFICATION_FINAL_TEMPLATE = (
    "Choose exactly one class for this node from the following classes: {classes}. "
    "Return only a valid JSON object with this schema: "
    '{{"label": "<one class name from the list>", "confidence": <number between 0 and 1>, '
    '"reason": "<brief reason under 60 words>"}}. '
    "The label value must exactly match one class name from the list. "
    "Do not output Markdown, code fences, extra keys, or any text outside the JSON object. "
)

STRUCTURAL_PROFILE_FINAL_TEMPLATE = (
    "This node has no reliable textual content available. "
    "Describe this node's structural profile without predicting its class label. "
    "Return only a valid JSON object with this schema: "
    '{"structural_role": "<central | bridge | clustered | peripheral | isolated | mixed>", '
    '"incident_hyperedge_pattern": "<brief description>", '
    '"neighborhood_density": "<brief description>", '
    '"feature_similarity_profile": "<brief description>", '
    '"uncertainty": "<low | medium | high>", '
    '"summary": "<one sentence under 40 words>"}. '
    "Do not include class labels, class-name guesses, Markdown, code fences, or any text outside the JSON object. "
)


def normalize_dataset(dataset: str) -> str:
    canonical = DATASET_ALIASES.get(dataset, dataset)
    if canonical not in DATASET_PROMPTS:
        raise ValueError(f"Unsupported dataset for prompt generation: {dataset}")
    return canonical


def get_prompt_spec(dataset: str) -> PromptSpec:
    dataset = normalize_dataset(dataset)
    try:
        return DATASET_PROMPTS[dataset]
    except KeyError as exc:
        raise ValueError(f"Unsupported dataset for prompt generation: {dataset}") from exc


def prompt_mode_for_setting(dataset: str, setting: str) -> str:
    dataset = normalize_dataset(dataset)
    spec = get_prompt_spec(dataset)
    if setting == "text_free":
        return STRUCTURAL_PROFILE_JSON
    if not spec.has_text:
        raise ValueError(
            f"{dataset} has no title/abstract files in llmHG; use --setting text_free."
        )
    return spec.default_mode


def uses_text(dataset: str, setting: str) -> bool:
    return prompt_mode_for_setting(dataset, setting) == CLASSIFICATION_JSON


def render_property_text(
    methods: Mapping[str, tuple[float, int]],
    *,
    num_nodes: int,
) -> str:
    return "".join(
        PROPERTY_TEMPLATE.format(name=name, value=value, rank=rank, num_nodes=num_nodes)
        for name, (value, rank) in methods.items()
    )


def format_class_list(classes: Sequence[str]) -> str:
    return "[" + ", ".join(classes) + "]"


def render_question(
    *,
    dataset: str,
    setting: str,
    num_nodes: int,
    num_hyperedges: int,
    methods: Mapping[str, tuple[float, int]],
    node_title: str | None = None,
    node_description: str | None = None,
    neighbor_texts: Iterable[tuple[str, str]] = (),
) -> str:
    dataset = normalize_dataset(dataset)
    spec = get_prompt_spec(dataset)
    mode = prompt_mode_for_setting(dataset, setting)
    text = BASE_TEMPLATE.format(
        graph_type=spec.graph_type,
        node_type=spec.node_type,
        num_nodes=num_nodes,
        num_hyperedges=num_hyperedges,
        hyperedge_type=spec.hyperedge_type,
    )

    if mode == CLASSIFICATION_JSON:
        text += NODE_TEXT_TEMPLATE.format(
            title=node_title or "na",
            description=node_description or "na",
        )
        neighbors = list(neighbor_texts)
        if neighbors:
            text += NEIGHBOR_HEADER
            for idx, (title, description) in enumerate(neighbors, start=1):
                text += NEIGHBOR_TEXT_TEMPLATE.format(
                    idx=idx,
                    title=title,
                    description=description,
                )
        text += render_property_text(methods, num_nodes=num_nodes)
        text += CLASSIFICATION_FINAL_TEMPLATE.format(classes=format_class_list(spec.classes))
        return text

    if mode == STRUCTURAL_PROFILE_JSON:
        text += render_property_text(methods, num_nodes=num_nodes)
        text += STRUCTURAL_PROFILE_FINAL_TEMPLATE
        return text

    raise ValueError(f"Unsupported prompt mode: {mode}")