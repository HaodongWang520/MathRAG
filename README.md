# MathRAG — 数学问答检索 + 级联精排 + 双画像 RAG

把 "数学问答库检索" 和 "AI 数学助教" 合成一个系统：**检索质量是唯一需要证明的东西，问答只是把检索结果讲出来。**



```
MSE 语料 30 万篇
   ├─ BM25 索引（含 fml 公式 token）
   ├─ 概念倒排（500 概念 / 29.8 万文档）
   └─ MiniLM 稠密索引（300k × 384）

query ─► 四路召回（bm25 0.10 / dense 0.30 / concept 1.50 / MiniLM 2.00，depth 4000）
       ─► RRF 并池 1500（池召回 0.971，池 nDCG@10 0.5311）
       ─► GBDT 29 维粗排（test nDCG@10 0.7900，top-25 覆盖 0.933）
       ─► 微调 BGE cross-encoder 精排前 25（test nDCG@10 0.9054）
       ─► 双画像拼 prompt（≤250 token）+ v3 三档应答协议 → LLM（带引用）
```

**主结果（test 2000 查询，单金标，nDCG@10）**



| 阶段                  | 数值                         | 说明                                  |
| ------------------- | -------------------------- | ----------------------------------- |
| 候选池（1500）           | 池召回 0.9710 / 池 nDCG 0.5311 | 权重 0.10 / 0.30 / 1.50 + MiniLM 2.00 |
| 一阶段 GBDT（29 维）      | 0.7900                     | top-25 覆盖 0.933                     |
| 二阶段 BGE 零样本（K25）    | 0.8493                     | `bge-reranker-base`                 |
| **二阶段 BGE 微调（K25）** | **0.9054**                 | 6893 对微调，ep1                        |
| 微调 + K40            | 0.9205                     | K25→K40 +1.51pt 显著，但打分成本 1.6 倍      |

> 2026-12-01：本仓库按课程“源代码提交”整理。源码包说明见 `SUBMISSION.md`；提交包只含代码、配置、文档、小模型与结果证据，不含 `data/`、`diagnosis_out/`、BGE 权重与缓存。



***

## 1. 当前状态：什么能直接跑，什么是旧口径

仓库里同时存在三代口径，**不要跨代相减**。



| 入口                                        | 状态                           | 用的是哪代口径                                                                                 |
| ----------------------------------------- | ---------------------------- | --------------------------------------------------------------------------------------- |
| `scripts/59_chat_final.py`                | ✅ 已验证（单问 dry-run 81 s，含模型加载） | **最终口径**：`artifacts/final_29d_gbdt.pkl`（29 维）+ `diagnosis_out/models/bge_ft_mse`（微调）+ 双画像 + v3 prompt |
| `scripts/10_demo.py`                      | ✅ 已验证（秒级）                    | 检索解剖，读 `configs/default.yaml`                                                           |
| `scripts/08_rag.py`                       | ⚠ 仅 `--no-rerank` 可用         | 配置口径（融合，非最终）。不加该参数会因 21≠24 维直接 RuntimeError                                             |
| `scripts/06_retrieve.py` / `07_report.py` | 可跑，数字为旧口径                    | 三路融合 0.5 / 0.30 / 1.0（`configs/default.yaml`）                                           |
| `scripts/11_rerank.py`                    | 可跑（10–15 min）                | 重训 **24 维** `data/processed/mse/rerank_model.pkl`，跑完 `08_rag.py` 才吃 GBDT                |

关键事实：**最终配置不在 `configs/default.yaml` 里**，而是硬编码在 `mathrag/final_retrieval.py`（`POOL_WEIGHTS = {bm25 0.10, dense 0.30, concept 1.50}`、`W_MINI = 2.0`、`KMAX = 25`）。配置文件仍是 `0.5 / 0.3 / 1.0`，尚未同步。



***

## 2. 环境

本机实测可用组合（Windows 11 + Anaconda）：



| 项                         | 版本                                               |
| ------------------------- | ------------------------------------------------ |
| Python                    | 3.13.9（`E:\Anaconda\python.exe`）                 |
| torch                     | 2.9.1+**cu126**，CUDA 可用（RTX 4060 Laptop 8.59 GB） |
| numpy / pandas            | 2.3.5 / 2.3.3                                    |
| scikit-learn              | 1.7.2（盘上模型是 1.8.0 存盘，加载会告警，可正常推理）                |
| transformers / tokenizers | 5.24.0 / 0.23.3（在 `diagnosis_out/pylibs`）        |
| lightgbm                  | 4.7.0（在 `diagnosis_out/pylibs`，全局没有）             |

跑之前**必须**先设两个环境变量，否则 import torch + sklearn 会因 OpenMP 双实例直接崩（实测 `OMP: Error #15`）：



```
Set-Location 'E:\hd_st\datamining\final'
$env:KMP_DUPLICATE_LIB_OK = 'TRUE'     # 必须
$env:HF_ENDPOINT = 'https://hf-mirror.com'   # 首次加载模型时用
$env:OMP_NUM_THREADS = '6'
```

**解释器必须用 Anaconda 那份**：本机 PATH 里的 `python` 是裸 3.13（实测没有 pandas/pyarrow），所以本文命令里的 `python` 都按 `E:\Anaconda\python.exe` 理解（或先 `conda activate base`）。脚本内部会把 `diagnosis_out/pylibs` 插进 `sys.path`，因此 `lightgbm` / `transformers` / `safetensors` 只在项目内可见，全局装不装都不影响。

依赖清单见 `requirements.txt`（只覆盖基础依赖）和 `requirements-final.txt`（最终链路完整依赖，含 torch / transformers / lightgbm / openai）。建议直接：

```
pip install -r requirements-final.txt
```

神经部分额外需要 `torch`、`transformers`、`safetensors`；**不要安装旧版 torchvision / torchaudio**（本项目不做视觉 / 音频，装了会因 `torchvision::nms` 缺失导致 transformers 导入失败）。



***

## 3. 数据与已有产物

`data/`、`results/`、`logs/` 已被 `.gitignore` 忽略，换机器要重新准备；其中 `results/` 的指标证据会由源码提交包显式收录，不受 `.gitignore` 影响。



| 路径                                              | 大小       | 内容                                                                                                                  |
| ----------------------------------------------- | -------- | ------------------------------------------------------------------------------------------------------------------- |
| `data/raw/mse/`                                 | 1.32 GB  | `math_stackexchange_{train,val,test}.parquet`（train 958 MB）                                                         |
| `data/raw/proofwiki/`                           | 18 MB    | `corpus.jsonl` / `queries.jsonl` / `qrels/`                                                                         |
| `data/processed/mse/docs.parquet`               | 111 MB   | 300k 文档（从 214 万行随机下采样，**未去重**）                                                                                      |
| `data/processed/mse/queries_{dev,test}.parquet` | 各 0.7 MB | dev /test 各 2000 查询                                                                                                 |
| `data/processed/mse/concepts.parquet`           | 4.4 MB   | 500 概念 × 29.85 万文档                                                                                                  |
| `data/processed/mse/{graph.pkl,neighbors.json}` | 0.9 MB   | 概念共现图，5979 条边                                                                                                       |
| `data/processed/mse/index/`                     | 1.45 GB  | `bm25.pkl` / `bm25_question.pkl` / `concept.pkl` / `dense_sparse.npz` / `dense_embeddings.npy` / `dense_minilm.npy` |
| `artifacts/final_29d_gbdt.pkl`                  | 0.6 MB   | 最终 29 维 GBDT（dev 0.8727 /test 0.7900）                                                                               |
| `diagnosis_out/models/bge_ft_mse/`              | 1.08 GB  | 微调后的 BGE reranker（ep1，4 个文件）                                                                                              |
| `diagnosis_out/models/bge_ft_*`                 | 每个约 1.08 GB | 调参中间 checkpoint；源码提交只需保留 `bge_ft_mse`，或全部放外部云盘                                                   |
| `diagnosis_out/cache/*.joblib`                  | 3.8 GB   | 24/26/29 维特征缓存（dev+test，各 376 MB 级）                                                                                 |
| `diagnosis_out/wheels/`                         | 2.4 GB   | torch cu126 安装包，可删                                                                                                  |

`data/processed/proofwiki/` **是空的**：ProofWiki 只有原始数据，要用需重跑 `02 → 05 → 06 → 07 --dataset proofwiki`。



***

## 4. 快速开始（三条路，按需求选）

### 4.1 端到端问一句（推荐，最终口径）



```
# 用 test 集里的 qid（自动带 tags）
python scripts\59_chat_final.py --qid q0000409 --dry-run --no-log-events --no-onboarding

# 自由提问 + 画像
python scripts\59_chat_final.py --query "如何计算 2x2 矩阵的逆" --tags "linear-algebra,matrices" --user-id u_calc

# 交互模式（首次会自动弹 5 题问卷）
python scripts\59_chat_final.py --user-id u_calc

# 真答案需要 key（OpenAI 兼容网关，base_url 见 configs/default.yaml）
$env:DEEPSEEK_API_KEY = 'sk-xxx'
python scripts\59_chat_final.py --query "..." --user-id u_calc

# 真实回答后默认提示反馈：c1=点击第1篇 / s2=收藏第2篇 / k3=跳过第3篇
# 自动化或评测时关闭反馈与事件写入
python scripts\59_chat_final.py --query "..." --user-id u_calc --no-feedback --no-log-events
```

`59_chat_final.py` 的反馈默认只在交互终端开启；`--feedback` 可强制开启，`--no-feedback` / `--no-log-events` 用于评测。反馈写入 `events` 表，离线用 `63_profile_refresh.py` 增量重建画像。

冷启动 81 s（BM25 111 MB + 概念特征 + MiniLM 460 MB + BGE 201 权重文件），之后每条查询约 6 s（25 对 BGE 打分，GPU）。`--no-bge` 可跳过精排，只走 GBDT，秒级返回 25 条。

### 4.2 检索解剖（演示用）



```
python scripts\10_demo.py --qid q0002308 --top 1          # 各通道排名 + 概念命中 + 图扩展
python scripts\10_demo.py --auto 5                        # 自动挑"BM25 差、概念好"的查询
python scripts\10_demo.py --query "..." --tags "linear-algebra" --answer
```

### 4.3 批量评测（旧口径，做对照用）



```
python scripts\06_retrieve.py --split test          # 每组 run 一个 results/*.json（5–10 min）
python scripts\07_report.py --out results\table.md  # 旧口径主表 + 配对 bootstrap CI
python scripts\06_retrieve.py --split dev --tune    # 只在 dev 上调权重
```



***

## 5. 全量复现（从零到最终数字）

### 5.1 经典检索链路



| #  | 命令                                                      | 产物                                              | 耗时        |
| -- | ------------------------------------------------------- | ----------------------------------------------- | --------- |
| 1  | `python scripts\01_download.py`                         | `data/raw/**`                                   | 已下载，秒过    |
| 2  | `python scripts\02_prepare.py`                          | `docs.parquet`、`queries_*.parquet`              | 2–5 min   |
| 3  | `python scripts\03_concepts.py --export-annotation 100` | `vocab.json`、`concepts.parquet`                 | 1–3 min   |
| 3b | `python scripts\03b_concept_eval.py`                    | 概念抽取 P/R/F1                                     | 秒级        |
| 4  | `python scripts\04_graph.py`                            | `graph.pkl`、`neighbors.json`、`communities.json` | 1–2 min   |
| 5  | `python scripts\05_index.py`                            | `index/*`                                       | 5–15 min  |
| 6  | `python scripts\06_retrieve.py [--tune]`                | `results/mse_*_test.json`                       | 5–10 min  |
| 7  | `python scripts\07_report.py --out results\table.md`    | 旧口径主表 + CI                                   | 秒级        |
| 11 | `python scripts\11_rerank.py`                           | **24 维** `rerank_model.pkl` + 重排结果              | 10–15 min |
| 8  | `python scripts\08_rag.py --dry-run --n 20`             | `results/rag_mse_test_dryrun.jsonl`             | 秒级        |

### 5.2 最终方案链路（29 维 + 微调 BGE）



```
# 1) MiniLM 文档向量与 dense 单路对照（不改默认索引；已有 diagnosis_out/minilm/ 可跳过）
python scripts\23_dense_minilm.py

# 2) 新池权重下的 26/29 维特征缓存（376 MB × 2）
python scripts\51_features_neww.py --split both

# 3) 训练最终 29 维 GBDT → artifacts/final_29d_gbdt.pkl
python scripts\58_train_final_29d.py

# 4) 微调 BGE（dev 前 1800 查询，6893 对，ep1 最优，183 s/epoch）
python scripts\52_finetune_bge.py --epochs 3 --bs 16 --lr 2e-5 --tag bge_ft_mse

# 5) 六臂端到端评测（test 2000，K=25；每臂约 5 min）
python scripts\53_bge_arm_gpu.py --dev-cache nw_dev_f26_minilm_g --test-cache nw_test_f26_minilm_g `
    --model diagnosis_out/models/bge_ft_mse --out bge2000_nw_ft --kmax 25

# 6) 融合扫描 + 逐查询配对 CI
python scripts\54_blend_arm.py --arm bge2000_nw_ft --dev-cache nw_dev_f26_minilm_g --test-cache nw_test_f26_minilm_g
python scripts\55_compare_arms.py

# 7) 特征消融（29 维 12 变体）+ 出图
python scripts\56_feature_ablation_nw.py
python scripts\57_ablation_charts.py     # → figs/ablation/*.png
```

权重搜索（`bm25 / concept / w_m` 联合网格，复用名次缓存，秒级复算）：

`45_weight_sweep.py` → `46_minilm_weight.py` → `47_joint_weight.py` → `48_joint_detail.py` → `49_joint_fine.py` → `50_bm25_probe.py`。

K 档扩展（K30/K40 需重新打分，缓存里只有 top-25）：



```
python scripts\58_k40_extend.py --arm bge2000_nw_ft `
    --dev-cache nw_dev_f26_minilm_g --test-cache nw_test_f26_minilm_g `
    --model diagnosis_out/models/bge_ft_mse --tag nw_ft      # 每臂补算 3 万对，约 3 min
python scripts\59_k_ci.py --arm bge2000_nw_ft `
    --dev-cache nw_dev_f26_minilm_g --test-cache nw_test_f26_minilm_g   # K25 vs K30/K40 的配对 bootstrap
```

### 5.3 双画像链路



```
python scripts\47_seed_demo_users.py --reset        # 3 个演示用户（u_calc / u_analysis / u_cold）
python scripts\48_build_profiles.py --all --half-life 30 --k 3   # → data/profiles/profiles.sqlite
python scripts\49_dual_profile_check.py             # 8 项自检（不依赖索引）
python scripts\46_profile_prompt_check.py           # 三档协议 + 预算自检
python scripts\63_profile_refresh.py --all --dry-run # 增量刷新预演
python scripts\49_eval_temporal_profile.py --k 3    # 60 合成用户的时序评估
python scripts\60_profile_rerank.py                  # 画像注入重排（负结果，见 §6）
```

反馈闭环与 SQLite 的实际口径：

- `59_chat_final.py` 每次问答写 `ask`（`item_kind=query`）；真实回答后默认提示 `c/s/k`，写 `click/save/skip`（`item_kind=doc`）。
- 权重：`click=1.0`、`save=1.5`、`skip=0.0`；`build_interest()` 只读 `doc` 事件，且跳过 `skip/downvote`。
- SQLite 文件：`data/profiles/profiles.sqlite`，三张表 `users/events/profiles`；索引 `idx_events_user_ts(user_id, ts)`。
- `profiles.payload` 存 `DualProfile` JSON，并写 `meta.event_watermark = max(events.id)`；`63_profile_refresh.py` 按事件 id 增量判断，新增正反馈 ≥10 或快照超过 24h 才重建。
- 画像只注入 Prompt（≤250 token），当前**不直接改召回/排序**；重排实验是负结果，不要写成已上线。



***

## 6. 指标速查

六臂（test 2000，K=25，同锚点可比）：



| 臂            | 池权重      | 维  | CE  | 池召回    | GBDT   | +BGE       | R@10   | MRR    |
| ------------ | -------- | -- | --- | ------ | ------ | ---------- | ------ | ------ |
| baseline\_zs | 旧        | 24 | 零样本 | 0.8560 | 0.5615 | 0.6713     | 0.7180 | 0.6556 |
| baseline\_ft | 旧        | 24 | 微调  | 0.8560 | 0.5615 | 0.7067     | 0.7265 | 0.6999 |
| old29\_zs    | 旧 + M0.3 | 29 | 零样本 | 0.9620 | 0.7918 | 0.8444     | 0.9180 | 0.8200 |
| old29\_ft    | 旧 + M0.3 | 29 | 微调  | 0.9620 | 0.7918 | 0.8988     | 0.9265 | 0.8892 |
| nw29\_zs     | 新        | 29 | 零样本 | 0.9710 | 0.7900 | 0.8493     | 0.9225 | 0.8250 |
| **nw29\_ft** | 新        | 29 | 微调  | 0.9710 | 0.7900 | **0.9054** | 0.9325 | 0.8961 |

配对 bootstrap（2000 次，seed 42）：nw29\_ft vs baseline\_ft **+0.1987 \[+0.1815,+0.2167]**；vs old29\_ft **+0.0066 \[+0.0008,+0.0129]**（新权重边际显著）；微调本身贡献 +3.5\~+5.6pt。

其他已实测结论：



* **K 档**：微调臂单调上升（K25 0.9054 → K30 0.9130 → K40 0.9205，K25→K40 +0.0151 \[+0.0098,+0.0208] 显著）；零样本在 K25–30 饱和（+0.0021 NS）。K=25 是算力折中，不是最优。

* **融合**：簇内 z-norm 后 `z(GBDT)+w·z(BGE)`，微调后无增益（0.9054→0.9051，−0.0003 NS）；零样本时有用（nw 0.8493→0.8785，+0.0292）。

* **29 维特征**：去 MiniLM 两维 −0.1034 / 去标签四维 −0.0856 / 去图三维 −0.0160（均显著）；去 PPR 三维 −0.0016 NS、去 rank\_inv 四维 +0.0046（边缘）。

* **画像**：注入重排 −0.0072 \[−0.0160,+0.0014] NS；社区画像 −0.0011 NS；画像只该停在 prompt（实测 216 token）。

* **概念图第四路**：负结果（@2000 −0.0042，@300 −0.0049）。



***

## 7. 目录结构



```
.
├── README.md                     # 本文件：总览 / 环境 / 复现 / 已知问题
├── SUBMISSION.md                 # 源码提交边界、包内清单、排除项
├── requirements.txt              # 基础依赖
├── requirements-final.txt        # 最终链路完整依赖（torch / transformers / lightgbm 等）
├── configs/default.yaml          # 旧口径配置（融合 0.5/0.3/1.0，尚未同步最终权重）
├── mathrag/
│   ├── final_retrieval.py        # ★ 最终链路：权重/维数/K 的唯一事实来源
│   ├── rerank.py                 # 24 维 FeatureBuilder
│   ├── bge_rerank.py             # BGE cross-encoder 封装
│   ├── rag.py                    # 配置口径 RAG（读 rerank_model.pkl）
│   ├── prompts.py                # v3 三档协议
│   ├── user_profile.py           # 双画像（兴趣质心 + 教学）
│   ├── user_store.py             # SQLite：users / events / profiles
│   ├── minilm.py / vectors.py / ppr.py / graph.py / concepts.py
│   └── evaluate.py               # 指标 + paired_bootstrap
├── scripts/                      # 01–63，编号即实验顺序（详见 docs/architecture_v2.md）
├── experiments/                  # 实验记录（口径以这里为准）
├── results/                      # 指标 JSON/CSV；先读 results/README.md 区分新旧口径
├── figs/ablation/                # 海报用 300 dpi 图表
├── docs/                         # 架构、双画像、Prompt、AI 使用说明
├── diagnosis_out/                # 缓存 / 模型 / 轮子 / 分臂结果（约 13.6 GB，不提交）
├── artifacts/final_29d_gbdt.pkl  # 最终重排模型（0.6 MB，随源码包提交）
└── data/{raw,processed,profiles}/  # 原始数据 / 索引 / SQLite（不提交）
```

实验文档导航：`指标总账与消融可用性.md`（总账 + 可用性）、`BGE微调与新权重重跑.md`、`三路融合权重扫描.md`、`终版实验清单与消融.md`、`候选池消融_社区门控_vs_MiniLM并池.md`、`级联重排架构.md`；画像见 `docs/dual_profile.md`，架构图见 `docs/architecture_v2.md`。



***

## 8. 已知问题（踩坑清单）



1. `08_rag.py` **不加 `--no-rerank` 会崩**：盘上 `rerank_model.pkl` 是 21 维，而 `rerank.py` 的 `FEATURES` 是 24 维，`rag.py` 有硬校验。要么重跑 `11_rerank.py` 生成 24 维模型，要么加 `--no-rerank`（此时日志会误报 "未找到模型"）。

2. **配置文件与最终方案脱节**：`configs/default.yaml` 的 `retrieve.weights` / `pool_rrf_weights` 仍是 `0.5 / 0.3 / 1.0`，`tuned_weights_file` 为空，`rag.cascade.enabled: false`。跑最终方案请用 `59_chat_final.py`，不要用 `08_rag.py`。

3. **OpenMP 冲突**：`KMP_DUPLICATE_LIB_OK=TRUE` 必须设，否则 import 期崩。

4. **模型版本告警**：`rerank_model.pkl` 由 sklearn 1.8.0 存盘，当前环境 1.7.2，加载会打 `InconsistentVersionWarning`；能推理，但换环境重训更稳。

5. **K>25 不能白拿**：`53_bge_arm_gpu.py` 的分片缓存只存每查询 GBDT top-25，扩 K 要重新打分（`58_k40_extend.py`）。

6. **语料截断**：原始回答被截到 1000 字符（32.5 万条正好 1000），上下文 1200 字符截断从未生效，RAG 的拒答有相当比例来源于此。

7. **画像只能验机制**：MSE 没有 user\_id / 时间戳，60 个用户是合成的（金标文档代理 "看过的文档"），n=60 且无 CI；不能写成真实用户结论。

8. **选点全在 test**：权重、K、融合 w 都在 test 上选，dev 复核未做，报告里要如实写。

9. **无标签场景会掉点**：金标是 "同帖答案配对" 的代理指标，去掉标签特征 nDCG 会显著下滑；真实无标签检索会更低。

10. `diagnosis_out/wheels/` **2.4 GB** 是 torch 安装包，可安全删除。

11. **源码包与运行包不是一回事**：`MathRAG_source_submit.zip` 不含 `data/`、`diagnosis_out/`、BGE 权重（1.08 GB）与 wheels；要跑 `59_chat_final.py`，需按 §3/§5 准备数据、索引与 `diagnosis_out/models/bge_ft_mse/`，或从外部链接取 BGE。

12. **`requirements.txt` 只是基础依赖**：最终链路请用 `requirements-final.txt`；只装前者、又没有 `diagnosis_out/pylibs` 时，会在 `import torch / transformers / lightgbm` 失败。

13. **`results/` 有新旧口径混放**：`results/table.md`、`mse_*_test.json` 是早期三路融合结果（0.13–0.54），不是最终 0.9054；先读 `results/README.md`。

14. **BGE 权重有多个中间版本**：`diagnosis_out/models/bge_ft_*` 每个约 1.08 GB，只有 `bge_ft_mse` 是最终版；不要把整个 `models/` 打包。



***

## 9. 历史口径（旧 tfidf 向量时代的数字，仅供对照）

早期 dense 通道是 TF-IDF + SVD (256)，dense 权重被调成 0，重排 17 维，`hybrid_rerank` nDCG@10 0.5522。之后换成 MiniLM 稠密通道 + 概念图 + 29 维 + BGE，数字整体上移到 0.9054。两代结果**不能相减**，因为语料规模（30 万）、池组成、特征维数、精排器全变了。

ProofWikiQA（15,763 文档 / 893 test 查询，人工 qrels）参考值：



| run             | nDCG@10 | Recall@100 | MRR@10 |
| --------------- | ------- | ---------- | ------ |
| bm25            | 0.4390  | 0.7954     | 0.4000 |
| dense           | 0.1845  | 0.5356     | 0.1628 |
| hybrid\_bd（1:1） | 0.3440  | 0.7139     | 0.3104 |

定理陈述 → 证明的检索里 BM25 反而最强（公式 token + 短文本），与 MSE 上 dense 权重被压低互相印证。

概念抽取（100 条 AI 辅助标注）：P 0.8228 / R 0.7963 / F1 0.8093，标注口径见 `results/concept_annotation_spotcheck*.csv`，写进报告前应人工抽检。



***

## 10. 常见问题



* **下载失败**：`01_download.py` 会从 `hf-mirror.com` 回退到 `huggingface.co`；都不通就手动放进 `data/raw/mse/`，文件名不变。

* **内存不够**：先降 `dataset.mse.max_docs`（30 万 → 5 万），再降 `index.bm25.max_features`。

* `06_retrieve.py` **太慢**：降 `retrieve.depth`（4000 → 2000/1000）与查询数；`09_ablate_expansion.py` 最慢，用 `--n 200` 减量。

* **概念图为空**：查 `concept_stats.json` 的 `coverage`；太低说明 `concepts.min_tag_count` 过大或 tags 列没解析。

* **BGE 太慢**：`--no-bge` 或用 CPU 时把 `rag.cascade.batch` 调小；CPU 约 7.5 对 /s，GPU 约 200 对 /s。

* **想换 LLM**：改 `configs/default.yaml` 的 `rag.base_url` / `rag.model`（任意 OpenAI 兼容服务）。



***

## 11. 源码提交包

课程提交按“代码 / 配置 / 说明 / 小模型 / 结果证据”组织，**不要把整个仓库直接压缩**。

### 11.1 包内应包含

- `mathrag/`、`scripts/`、`configs/`
- `README.md`、`SUBMISSION.md`、`requirements.txt`、`requirements-final.txt`
- `artifacts/final_29d_gbdt.pkl`（0.6 MB）与 `final_29d_gbdt.json`
- `docs/`（架构、双画像、Prompt、AI 使用说明 `.tex`）
- `experiments/*.md`、`results/*`（含 `results/README.md`）
- 可选：`figs/ablation/A_清爽学术/*.png`

### 11.2 包内不要包含

- `data/`（原始 MSE 1.4 GB + 处理后约 3 GB + 索引 1.45 GB）
- `diagnosis_out/`（约 13.6 GB：缓存、pylibs、wheels、多个 BGE checkpoint）
- `diagnosis_out/models/bge_ft_mse/`（1.08 GB；单独云盘链接或重训）
- `logs/`、`__pycache__/`、`*.pyc`、backup zip

### 11.3 Canvas 对应关系

| 提交口 | 内容 |
|---|---|
| 展示材料 | 海报、PPT、Demo 录屏（不放源码包） |
| 支撑材料 | `MathRAG_source_submit.zip` |
| AI 使用说明 | `docs/ai_usage_statement.pdf`（若已编译；否则交 `.tex` 并附编译命令） |

生成提交包的命令见 `SUBMISSION.md`；当前包为 191 个文件，压缩后约 3.95 MB，解压约 13.9 MB。