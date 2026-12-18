# TASSEA method and experiment design

Paper: *From Structural Roles to Language: Enhancing Hypergraph Representation Learning with LLMs*.

## Question

Can hypergraph backbones consume a common auxiliary input interface that adds structural-semantic information and a feature-alignment representation while preserving the original node features? The study also measures whether class-probability fusion contributes beyond the learned backbone logits.

## Model input

For `N` nodes, let `X ∈ R^(N×d)` be the original feature matrix. Let `S ∈ R^(N×512)` be the frozen structural-semantic lookup block. Let `A ∈ R^(N×512)` be the feature-alignment block. The selected input is:

```text
H = [X || α normalize(S) || γ normalize(A)]
```

Disabled blocks are zero-filled to keep the input width comparable across arms. The backbone receives `H`; the original `X` remains its own first input branch.

### Structural-semantic block (`S`)

The block is loaded from a frozen per-node lookup and normalized row-wise. Its vectors are produced by the structural-prototype and semantic-description asset pipeline. The model-side training code checks the node count and the associated asset hashes before attaching the block.

### Feature-alignment block (`A`)

- If a dataset has text, `A` is a cached text embedding with 512 dimensions.
- If text is unavailable, `A = ReLU(WX + b)`, where the linear map is part of the model and is trained jointly with the backbone.

The non-text route therefore avoids dataset-specific IDF/SVD or feature diffusion preprocessing in this experiment.

### Class probability (`P`)

When enabled, class probabilities are combined after model inference:

```text
z_fused = log_softmax(z) + β log(clamp(P, 1e-12))
```

The probability input does not change backbone training. The `β` candidate is chosen using validation Accuracy; the test split is used only after selection.

## Ablation arms and controls

- `raw`: original `X` baseline.
- `width`: same total width as the auxiliary configuration with auxiliary blocks zero-filled.
- `struct`: `X + S`.
- `align`: `X + A`.
- `full`: `X + S + A`.
- Probability-on variants apply `P` to the corresponding saved logits.
- Semantic controls replace prototype assignments with randomized prototypes, shuffle `S` by node, or shuffle `A` by node.

The width control separates the presence of extra input dimensions from the content of `S` and `A`. Shuffling controls test whether node-to-vector correspondence matters.

## Hyperparameters and selection

The reference setting is `α=0.25`, `γ=1`, dimension `d_aux=512`, and prototype count `K=16`. The study varies:

- `α`: structural-block scale (`0`, `0.0625`, `0.125`, `0.25`, `0.5`, `1`).
- `γ`: alignment-block scale (`0`, `0.5`, `1`, `2`).
- Auxiliary dimension: `128`, `256`, `512`.
- Prototype count: `K ∈ {4, 8, 16, 32}`; candidates that fail the predeclared, label-free occupancy gate are recorded infeasible.
- `β`: output probability-fusion weight, evaluated from cached logits and probabilities.

Each sweep varies one parameter while holding the others at the reference setting. Three seeds (400–402) are paired across arms. The candidate is selected by mean validation Accuracy across the three seeds, with the smaller value breaking a tie. Test scores do not select parameters. Independently selected one-factor values are not a jointly validated configuration.

## Scope and interpretation

The completed study covers Cora, NTU2012, Twitch, DBLP-CA, and HGNN, UniGCNII, AllSetformer. It includes 72 reused frozen raw/full anchors, 363 newly successful training jobs, and 24 resource measurements; 3 Twitch `K=32` jobs were excluded by the predeclared occupancy gate before model training.

The results show that the contribution of each block varies by dataset and backbone. In particular, the alignment block is a substantial increment on some datasets, while the structural-semantic block is not a consistent gain across all settings. Treat these as fixed-benchmark findings, not a universal performance guarantee.

## Implementation map

- Input construction and backbone wrapper: `llmHG/unified_aux.py`.
- Training/ablation campaign: `research/unified_aux_20261017/campaign.py`.
- API/text and structural asset generation: `research/unified_aux_20261017/assets.py`.
- Cached probability scoring: `research/unified_aux_20261017/offline_scores.py`.
- Analysis and report export: `research/unified_aux_20261017/analysis.py`.
- Figure regeneration: `research/unified_aux_20261017/figures.py`.
