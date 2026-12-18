# From Structural Roles to Language: Enhancing Hypergraph Representation Learning with LLMs

**Framework: TASSEA.** This repository packages the 2026-10-17 ablation and hyperparameter study, its code snapshot, result tables, and figures.

## Research idea

Hypergraph benchmarks often mix datasets with text and datasets whose node features are numeric or categorical. This study tests one shared input interface: keep the original node features `X`, then optionally concatenate two same-width auxiliary blocks before a hypergraph backbone:

```text
X ───────────────────────────────────────────────────┐
S: structural-semantic block, N × 512 ────────────────┼─ concatenate → backbone → logits
A: feature-alignment block, N × 512 ──────────────────┘
                                                        logits + β log(P) → prediction
```

- `S` represents each node through the frozen structural-semantic lookup vectors. Its construction uses structural prototypes and semantic descriptions; the benchmark-facing block is `N × 512`.
- `A` uses a cached 512-dimensional text embedding when text exists. For non-text inputs, a trainable `Linear(input_dim, 512) + ReLU` maps the original `X` into the same block width.
- `P` is an auxiliary class-probability distribution. It is fused with model logits at prediction time as `log_softmax(logits) + β log(P)`; it is not a training target or an input feature.
- The ablations separate `S`, `A`, and `P`, and include width-matched, randomized-prototype, and node-shuffled controls. Hyperparameter sweeps vary block weights, dimension, prototype count `K`, and probability weight `β`.

The implementation is in [`llmHG/unified_aux.py`](llmHG/unified_aux.py); the planned comparisons and interpretation limits are in [`docs/METHOD.md`](docs/METHOD.md).

## Experiment snapshot

- Datasets: Cora, NTU2012, Twitch, and DBLP-CA (`coauthor_dblp`).
- Backbones: HGNN, UniGCNII, and AllSetformer.
- Seeds: 400, 401, and 402. The default auxiliary dimension is 512, with `α=0.25` and `γ=1`.
- The final campaign contains 435 successful result records: 72 reused frozen main-experiment anchors and 363 new training jobs. It also includes 24 HGNN resource measurements. Three Twitch `K=32` candidates failed a predeclared prototype-occupancy feasibility gate before training; they are recorded as infeasible, not OOM.
- Hyperparameters were selected using validation Accuracy. Test results were scored after selection.

The result narrative is [`research/unified_aux_20261017/ablation_results.md`](research/unified_aux_20261017/ablation_results.md). CSVs and figure sources are under [`experiment_artifacts/unified_aux_ablations_20261017/`](experiment_artifacts/unified_aux_ablations_20261017/). `release_manifest.json` records hashes and row counts for packaged files.

## Quick reproduction

### Redraw figures from included result tables

Python 3.10 is the recorded environment. For figures only, install the two lightweight dependencies:

```powershell
python -m pip install -r requirements.txt
python -m research.unified_aux_20261017.figures
```

This command uses the packaged CSVs and does not train models or call an API. The figure command was run successfully from this project copy.

For training and full analysis, provision PyTorch and the matching PyTorch Geometric extensions for your OS/CUDA build first, then install:

```powershell
python -m pip install -r requirements-training.txt
```

### Check external files for a full rerun

The source datasets, frozen anchor outputs, structural assets, probability caches, and training records are intentionally kept outside this GitHub-sized project. `config/external_artifact_checksums.json` lists 557 external artifact records; `config/reproduction_inputs.json` adds four portable snapshot paths. Three snapshot contents also appear in the external inventory under their original paths, so the verifier checks 558 unique paths in total. Each record includes expected byte size and SHA-256. After restoring the archive to the project-relative layout, run:

```powershell
python scripts/verify_release_inputs.py
```

To check a separate archive root, pass `--root`:

```powershell
python scripts/verify_release_inputs.py --root D:\\DHG-Bench-reproduction
```

The verifier reports missing and mismatched files and exits nonzero unless all 558 required paths match. See [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) for the input map, training commands, and what each command regenerates.

## Optional API asset generation

The already generated assets can be restored from a verified archive. To regenerate API-backed assets instead, set your own endpoint and key in the shell; never commit credentials or API response caches:

```powershell
$env:DASHSCOPE_API_KEY = "<your-key>"
$env:DASHSCOPE_BASE_URL = "https://<your-workspace>.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
python -m research.unified_aux_20261017.assets
```

Install the optional API client before asset regeneration:

```powershell
python -m pip install -r requirements-api.txt
```

The source supports chat models `qwen3.8-max-0902` and `qwen3.7-plus-2026-05-26`, and embedding model `qwen3.7-text-embedding`. The optional local embedding route additionally requires `python -m pip install -r requirements-local-encoder.txt`. Hosted model versions can change, requests can incur charges, and regenerated API outputs may differ. API access is unnecessary when verified cached assets are available.

## Limitations and release status

- Full training and full report regeneration have not been verified in a clean environment. They require the omitted inputs listed above; running the figure command is not equivalent to rerunning training.
- The study covers four fixed datasets, three seeds, and three backbones. The results support dataset- and backbone-specific comparisons, not a claim of universal gains.
- The root [MIT license](LICENSE) covers original TASSEA contributions. The bundled `dhgbench/` snapshot is from the upstream DHG-Bench project; its GitHub root currently shows no license file. The MIT license here does not relicense that upstream code. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) before public redistribution.
- The project is organized locally for review and upload. It has not been pushed to GitHub.

## Project map

- `llmHG/`, `dhgbench/`, `research/`: training, auxiliary-block, scoring, and analysis code.
- `config/`: run inputs and external artifact checksums.
- `experiment_artifacts/`: result CSVs, figures, sanitized job/status summaries, and manifests.
- `docs/`: method, reproduction, source audit, and publication checklist.
- `scripts/`: input verification helper.
- `requirements.txt`: figure-only dependencies; optional files add training, hosted API, or local embedding dependencies.
