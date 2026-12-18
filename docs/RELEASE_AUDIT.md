# 新实验发布与复现文件审计

审计日期：2026-10-30（Asia/Shanghai）  
目标实验：2026-10-17 统一辅助块消融、模型选型与超参数分析  
源工作区：`DHG-Bench-LLM-auto`  
本文件用于准备独立发布副本；本轮没有删除、移动或改写实验原始数据和结果。

审计标记“仓库外归档”的含义是：保留在当前工作区的原实验目录/既有数据源或已有外部存储中，不复制进GitHub项目。本轮没有将文件移到新的外部介质；新发布副本提供了逐文件SHA-256清单以便之后组织归档。

## 结论与发布边界

已完成实验结果汇总，但源工作区不是干净发布仓库：当前分支为 `llm_output_json`，HEAD 为 `ec3e111e6e7604b6e2f966334ba8032916147b44`，远程 `origin` 指向上游 `https://github.com/Coco-Hut/DHG-Bench.git`。工作区有既存的已修改文件、未跟踪研究文件和大量实验产物；本审计没有清理或重置它们。发布应使用本工作区中新建的独立项目目录，不能把整个根目录或现有 Git 改动直接推到上游。

本轮主结果是435个成功结果（其中72个引用冻结主实验、363个为新训练）与145个完整三 seed 组；另有24次HGNN性能测量。Twitch/K=32的三个 seed 因预先设定的无标签原型占用率门槛不可行，不能标作OOM或赋虚构分数。结果报告、CSV、图和哈希清单位于下表所列路径。

训练代码在原工作区依赖本机快照、缓存和主实验 logits，其中一部分路径仍指向 `<user-home>\.codex\worktrees\2e8b\...`。四个数据集的快照总计约256 MB；当前结构/API派生资产约1.00 GB；原始数据目录约5.55 GB、`llmHG/data`约15.15 GB；本轮API响应缓存约79.5 MB；训练 runs 约1.80 GB；本轮logits约186 MB；冻结主实验目录约1.94 GB。不得把这些文件名从 GitHub 包中静默删掉后声称开箱即可重跑。发布副本要写明数据和资产准备步骤，并校验SHA-256。

## Git与文件系统检查

| 检查 | 观察结果 | 发布处理 |
|---|---|---|
| Git根目录 | 当前工作区本身是完整DHG-Bench仓库 | 保持源仓库不动，在子目录生成独立发布项目 |
| 当前分支与HEAD | `llm_output_json`；`ec3e111e6e7604b6e2f966334ba8032916147b44` | 只记录来源，不将发布内容推送到该远程 |
| 远程 | `origin`为`Coco-Hut/DHG-Bench` | 新实验副本应作为独立项目/仓库管理 |
| 工作区状态 | 审计时为27个已修改tracked文件、19,856个未跟踪文件、0个staged文件；未跟踪内容包含研究文件和大型实验/节点模块目录 | 不用根目录 `git add .`；新发布副本单独检查清单。当前新增的审计与发布目录属于后续未跟踪改动 |
| Git忽略规则 | 根`.gitignore`忽略`.env`、模型权重、`.pt`、数据目录、日志和输出 | 对外发布只加入选定的小型源文件、指标表和图；大文件单独归档并列哈希 |
| 授权与数据许可 | 根目录未找到可确认本工作副本及所有改动的统一LICENSE；数据集许可需逐项核对 | **待核实**：公开发布前确认DHG-Bench原代码、贡献代码、数据集、模型和提示结果的许可与再分发权 |

## 文件处置分类

“保留”表示进入本轮独立发布项目；“仓库外归档”表示保存在当前实验工作区或经授权的外部制品库，不进入GitHub源码包；“可重新生成”表示由已保留的代码和指标/输入重新生成；“待核实”表示缺少许可证、凭证或跨机器来源证明，不能无条件公开。

| 分类 | 文件/目录 | 依据及发布动作 |
|---|---|---|
| 保留 | `llmHG/unified_aux.py`、`llmHG/train_task.py` | 新实验的双辅助块构造、MLP对齐分支、骨干包装和命令行入口；前者还依赖`llmHG/prototype_pipeline.py`中的张量/超图哈希工具。保留精确版本，并标记本轮实验改动。 |
| 保留 | `dhgbench`中的Python源代码和`lib_yamls/{hg,node}_yamls`配置 | `train_task.py`通过`lib_dataset`、`lib_models`、`lib_utils`和`parameter_parser`调用框架；解析器动态载入配置/模型注册。发布副本仅复制源代码/配置，不复制该目录下的历史`experiment_artifacts`、`__pycache__`或其他快照。 |
| 保留 | `research/unified_aux_20261017/{campaign,assets,api_client,offline_scores,analysis,figures,profiling,profile_training,audit,finalize}.py` | 分别创建任务/资产、调用授权API、执行训练、离线评分、聚合结果/图示和审计；脚本间存在直接导入，不应按文件名单独挑选。发布版须随依赖的旧评分函数一并保留，或明确地将这些函数移植到新项目。 |
| 保留 | `research/unified_aux_20261016/{run_all_backbones,run_alpha0p25,score_all_backbones,score_alpha0p25_tree_llm}.py` | 新版任务构建、重用72份raw/full锚点及加载概率函数实际导入这些模块；不是可删除的旧实验笔记。旧评分模块还导入R52的训练集ExtraTrees函数。独立发布副本将该小函数内联到复制的评分模块，避免把R41–R52历史搜索脚本带进本实验包；函数参数和树配置保持一致。 |
| 保留 | `experiment_artifacts/unified_aux_ablations_20261017/{ablation_seed_results,ablation_aggregates,paired_contrasts,validation_selected_hyperparameters,llm_probability_comparison,training_costs,profiling_resources,offline_controls,beta_validation,beta_validation_selected_test}.csv` | 这些CSV是逐seed指标、三seed聚合、配对对比、超参数选定、API模型比较和开销结果；进入发布项目的`results/`。不得从主结果哈希清单读取写回源目录。 |
| 保留 | `research/unified_aux_20261017/ablation_results.md`、`experiment_artifacts/.../figures/` | 发布报告与当前图。所有图均可由CSV重新生成，但将经哈希核验的现有版本随发布包保留，作为结果快照。 |
| 保留 | `experiment_artifacts/.../jobs.json`的规范化副本、`final_manifest.json`的相对路径副本及四份输入快照的SHA清单 | 原文件含机器绝对路径；发布时生成只含相对路径/哈希的`config/`文件，不复制原始绝对路径清单。任务范围、seeds、K失败状态据原始记录保留。 |
| 仓库外归档 | `experiment_artifacts/unified_aux_ablations_20261017/{assets,api_cache,prompts,probabilities,runs,logits,scores,status,profiling}` | 约1GB结构向量、79.5MB API缓存、1.8GB runs、186MB logits及验证状态。它们提供逐任务恢复/资产重用和源logits哈希证据；超大或包含模型响应的数据不塞入普通Git提交。外部制品包须包含SHA清单，保存原目录。 |
| 仓库外归档 | 四个处理后数据快照及原始数据 | 实际输入快照：Cora 15,665,732 B；NTU2012 1,016,025 B；Twitch 1,137,874 B；DBLP-CA 238,007,683 B。各SHA见下节。原始数据按DHG-Bench数据下载方式获取并核对；不把整个5.55GB`data/`提交到Git。 |
| 仓库外归档 | 冻结主实验raw/full logits、summary及manifest所指产物 | 本轮72个引用任务依赖冻结主实验；主实验输出目录约1.94GB。继续保留原清单/哈希，发布副本仅带本轮实际引用的范围和已核验汇总指标。若要独立从头重跑全部主锚点，需要准备原始raw/full logits，或明确重跑这些模型。 |
| 仓库外归档 | `experiment_artifacts/unified_aux_ablations_20261017/{logs,api_usage.jsonl,api_errors.jsonl,history}` | 原始运行/API日志用于审计与恢复，保存在工作区归档，不进入一般GitHub代码包。API缓存可避免重复计费，但它不是无成本重新获得的公共依赖。 |
| 可重新生成 | `figures/*.png`、`figures/*.svg` | `python -m research.unified_aux_20261017.figures`从当前聚合与β CSV重新绘制。当前图也作为结果快照保留。 |
| 可重新生成 | `analysis_bundle/`、表格与分析报告 | `analysis`根据jobs/status/scores、主raw/full锚点及缓存可再生；**不能**在缺失这些输入时仅凭脚本生成相同表格。当前发布包保留最终CSV和报告，不把这类衍生文件标成原始实验输入。 |
| 可重新生成 | 新模型API缓存与结构资产 | `assets.py`可重建；需数据、原型输入、句向量器、API访问和模型许可/费用。API请求温度0且有内容寻址缓存，但重新请求可能受服务端模型更新影响，因此只能称“重新生成”，不能保证响应逐字相同。 |
| 待核实 | `experiment_artifacts/unified_aux_v1_20261016/asset_inventory.json`中的绝对路径 | Cora、NTU2012等原型来源含旧worktree `C:\Users\...\.codex\worktrees\2e8b`路径；快照亦在当前E盘。发布副本必须将快照与资产映射到相对目录并核对manifest中的X/H/assignment哈希。 |
| 待核实 | 当前环境完整依赖、CUDA与编译扩展版本 | 根项目没有顶层`requirements.txt`或`pyproject.toml`；`llmHG/requirements_backup.txt`记录了当前环境大量包（含平台特定CUDA wheel），不是已验证的跨平台锁文件。发布副本需制作精简依赖清单，并说明Torch/CUDA和PyG wheel匹配。 |
| 待核实 | LICENSE、数据与模型再分发 | 上游README提供DHG-Bench数据下载入口，但当前工作副本没有一份可确认覆盖这些修改和所有数据/模型的许可文件。确认许可前，只发布自己的实验脚本和数值产物；数据/模型按官方入口获取。 |
| 待核实 | 业务空间API主机名 | 源API代码写有用户业务空间ID。发布副本改为环境变量`DASHSCOPE_BASE_URL`，文档只给兼容地址格式，不向公开源码暴露个人工作空间标识；API key只读`DASHSCOPE_API_KEY`。 |

## 核心依赖与引用关系

```text
research/unified_aux_20261017/campaign.py
  ├─ research/unified_aux_20261017/{api_client,assets}.py
  ├─ research/unified_aux_20261016/{run_all_backbones,score_all_backbones,
  │                                  score_alpha0p25_tree_llm}.py
  ├─ experiment_artifacts/unified_aux_v1_20261016/asset_inventory.json
  ├─ experiment_artifacts/unified_aux_all_backbones_20261016/{main_experiment_summary.json,
  │                                                           logits/...}
  ├─ experiment_artifacts/unified_aux_ablations_20261017/{assets,probabilities}
  └─ llmHG/train_task.py → llmHG/unified_aux.py → llmHG/prototype_pipeline.py
       └─ dhgbench/{lib_dataset,lib_models,lib_utils,lib_yamls}

research/unified_aux_20261017/offline_scores.py
  ├─ old main raw/full logits + frozen manifest
  ├─ four processed dataset snapshots + frozen probability caches
  └─ writes offline_controls/beta_validation CSVs

research/unified_aux_20261017/analysis.py → scores/*.json + jobs/status + source logits
  └─ writes report CSVs/analysis bundle; figures.py reads CSVs and writes PNG/SVG
```

核心冻结输入快照SHA-256：

| 数据集 | 快照（发布项目使用相对路径） | 大小bytes | SHA-256 |
|---|---|---:|---|
| Cora | `data/snapshots/cora-HGNN-control-seed0.pt` | 15,665,732 | `d2de5346d7edaf42e188ccd6b9337049f9132155681bd02e1d66bbcd25a1f0cc` |
| NTU2012 | `data/snapshots/NTU2012-HGNN-control-seed0.pt` | 1,016,025 | `440b4b4b89fde25e41a942efdb70ad931141e1f52efb4b9c2e7ba572a08d0e3a` |
| Twitch | `data/snapshots/twitch-HGNN-control-seed0.pt` | 1,137,874 | `66054d84fab9d6a0fd20575db161dd3b51e69fa706e4800db9c45b5a734e3122` |
| DBLP-CA | `data/snapshots/coauthor_dblp-HGNN-control-seed0.pt` | 238,007,683 | `6ad50fe4346050c12cad0e07e4c8431ed2c34a3ea1a190d93347c8f22ebf06ef` |

原始快照实体在当前仓库`experiment_artifacts/`的多个工作流目录，inventory记录为具体来源；上表的目标相对路径不代表这些输入已复制进GitHub包。

## 当前工作区中的训练、评测与绘图入口

以下是源工作区已有Python模块入口；在当前Windows运行环境可被Python识别，`campaign.py --help`已返回CLI帮助。完整训练要使用原始工作区和CUDA，且先准备上述快照/资产/旧主实验锚点。命令会写入`experiment_artifacts/unified_aux_ablations_20261017/`；请勿在只读审计时执行训练、API或覆写型评分。

从项目根目录运行：

```powershell
# 构建/恢复API与向量资产（会请求授权的API模型；需要DASHSCOPE_API_KEY、数据和LLM资产）
python -m research.unified_aux_20261017.assets

# GPU训练全任务（Windows当前调度器要求GPU 1–3；需至少22 GiB可用显存/卡）
python -m research.unified_aux_20261017.campaign

# 从已有逐seed score JSON导出结果表，不启动训练
python -m research.unified_aux_20261017.campaign --report-only

# 从冻结主实验logits离线计算概率对照和β验证（会写CSV）
python -m research.unified_aux_20261017.offline_scores

# 用现有任务状态/scores重新生成汇总、超参数表和报告
python -m research.unified_aux_20261017.analysis

# 从汇总CSV与β CSV重画PNG/SVG
python -m research.unified_aux_20261017.figures
```

结果复现最小路径为：准备锁定数据/资产 → `campaign`或提供相同任务的逐seed scores → `analysis` → `figures`。`offline_scores`依赖原主实验logits；缺失时不能只凭指标CSV重算模型预测。当前调度器使用Windows `msvcrt`锁、固定绝对路径inventory与Windows CUDA wheel，因此上述命令是**源工作区命令**，不是尚未移植的跨平台GitHub命令。独立副本的入口与实际数据安装步骤见其README；不把尚未运行的命令标记为验证通过。

## 发布前必须完成

1. 将独立项目中的快照、结构资产及特征缓存映射改为相对路径，并生成可公开的输入manifest；跨机器加载验证后再声称可复现。
2. 明确数据/源码/模型/API输出的许可与再分发条件；API key和用户业务空间标识不得提交。
3. 核对独立项目依赖清单对应的Python/PyTorch/CUDA/PyG组合；本机pip冻结列表不是跨平台安装证明。
4. 逐文件检查发布目录和Git staged文件，确认不包含`.env`、API cache、绝对用户路径、原始数据、模型权重、logits和checkpoint的大文件。
5. 在新项目干净环境中执行CSV/图片再生以及至少一个训练seed的端到端验证。此项未在本次文件审计中运行。

## TASSEA发布整理补充（2026-10-30）

- 发布标题更新为 *From Structural Roles to Language: Enhancing Hypergraph Representation Learning with LLMs*，框架名为TASSEA。
- `requirements.txt` 现在只服务于CSV绘图；训练/离线分析、托管API和本地文本编码依赖拆分到各自的可选requirements文件。绘图入口已改为共享轻量常量模块，API客户端只在真正发起请求时导入`openai`。
- 根目录新增标准MIT License，版权主体写为“TASSEA Authors”，范围为TASSEA原创代码、文档和结果处理材料。
- `dhgbench/`包含从Coco-Hut/DHG-Bench复制并修改的上游代码。检查时上游GitHub根目录未显示LICENSE；本项目MIT文件不将其重新许可。公开再分发这部分代码前，仍需取得许可或改为不随包分发。
- 轻量绘图导入通过阻断`torch`、PyG、`pandas`、`scikit-learn`、`openai`和`sentence-transformers`的导入测试；完整训练仍需要相应PyTorch/PyG运行环境及本审计前文列出的外部输入。
