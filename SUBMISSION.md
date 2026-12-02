# MathRAG 源代码提交说明

提交日期：2026-12-01  
提交对象：数据挖掘课程期末项目 · 源代码 / 支撑材料  
项目根目录：`E:\hd_st\datamining\final`

## 1. 这个包里有什么

### 核心源码

- `mathrag/`
  - 最终检索链路：`final_retrieval.py`
  - 特征构造：`rerank.py`
  - BGE 封装：`bge_rerank.py`
  - 配置口径 RAG：`rag.py`
  - Prompt：`prompts.py`
  - 双画像：`user_profile.py`、`profile.py`
  - SQLite 画像存储：`user_store.py`
  - 索引/召回/概念/图/PPR/MiniLM/评测等模块
- `scripts/`
  - `01`–`63` 的完整实验与最终链路脚本
  - 最终入口：`59_chat_final.py`
  - 最终训练：`58_train_final_29d.py`
  - BGE 微调：`52_finetune_bge.py`
  - 画像构建/刷新：`47`–`49`、`63`
  - 评测与消融：`53`–`58`

### 配置与依赖

- `configs/default.yaml`
- `configs/minilm.yaml`
- `requirements.txt`（基础依赖）
- `requirements-final.txt`（最终链路完整依赖）
- `.gitignore`

### 最终模型（小体积，已包含）

- `artifacts/final_29d_gbdt.pkl`（约 0.6 MB）
- `artifacts/final_29d_gbdt.json`（最终指标）

### 文档与实验记录

- `README.md`：项目总览、环境、最终口径、复现命令、已知问题
- `SUBMISSION.md`：本文件，提交边界与运行说明
- `docs/ai_usage_statement.tex`：AI 使用说明报告源文件
- `docs/architecture_v2.md`：当前架构
- `docs/dual_profile.md`：双画像与 SQLite 设计
- `docs/prompt_v3_profile.md`：画像注入与三档应答协议
- `docs/architecture.png` / `.svg` / `.dot`：架构图源文件
- `experiments/*.md`：实验总账、消融、权重扫描、BGE 微调、画像分析等
- `results/*`：最终指标 JSON/CSV、RAG 输出、引用检查、汇总表
- `results/README.md`：新旧口径阅读说明（`table.md` 是旧三路表，不是最终 0.9054）
- `figs/ablation/A_清爽学术/*.png`：报告/海报用消融图（清爽版）

## 2. 这个包里刻意没有什么

以下内容**不随源码包提交**，原因是体积、生成物属性或第三方数据授权：

| 目录/文件 | 体积 | 不提交原因 | 如何恢复 |
|---|---:|---|---|
| `data/raw/mse/*.parquet` | 约 1.4 GB | MSE 原始语料，第三方数据，体积大 | `python scripts/01_download.py`，或按课程提供的数据路径放置 |
| `data/processed/mse/*` | 约 3.0 GB | 由 `01`–`05`、`23`、`51` 生成 | 按 README §5.1/§5.2 重跑 |
| `data/processed/mse/index/*` | 约 1.5 GB | BM25/MiniLM/概念索引，可由脚本重建 | `python scripts/05_index.py`、`python scripts/23_dense_minilm.py` |
| `data/profiles/profiles.sqlite` | 约 156 KB | 演示用户运行产物，可由脚本重建 | `python scripts/47_seed_demo_users.py --reset`、`48_build_profiles.py --all` |
| `diagnosis_out/` | 约 13.6 GB | 缓存、分臂结果、wheel、临时库、模型 | 按需重跑；不要整目录提交 |
| `diagnosis_out/models/bge_ft_mse/` | 约 1.1 GB | 微调 BGE checkpoint，超出源码包合理体积 | 用 `52_finetune_bge.py` 重训，或单独提供云盘链接 |
| `diagnosis_out/models/bge_ft_*` | 每个约 1.1 GB | 调参中间 checkpoint，只保留 `bge_ft_mse` 即可 | 删除或归档 |
| `diagnosis_out/wheels/` | 约 2.4 GB | torch 安装包，不是项目源码 | 直接删除 |
| `diagnosis_out/pylibs/` | 约 79 MB | 本机第三方库副本，环境相关 | 用 `requirements.txt` 安装 |
| `diagnosis_out/cache/` | 约 3.9 GB | 特征缓存 `.joblib`，可由 `51`/`58` 重建 | 重跑特征脚本 |
| `logs/` | 很小 | 运行日志，非源码 | 不需要 |
| `__pycache__/`、`*.pyc` | 很小 | Python 编译缓存 | 不需要 |
| `artifacts/legacy_profile_scripts_backup_*.zip` | 4.7 KB | 旧脚本备份，不是当前实现 | 保留在本地即可 |
| `diagnosis_out/refactor_backup_*.zip` | 0.3 MB | 重构前备份 | 保留在本地即可 |

> 如果课程要求“一键复现”，建议把 `data/` 和 `diagnosis_out/models/bge_ft_mse/` 放到课程指定的云盘/数据盘，而不是塞进 Canvas 源码附件。源码包负责“怎么跑”，数据与权重负责“跑得动”。

## 3. 运行前置

### 3.1 Python 环境

```powershell
Set-Location 'E:\hd_st\datamining\final'
$env:KMP_DUPLICATE_LIB_OK = 'TRUE'
$env:HF_ENDPOINT = 'https://hf-mirror.com'
$env:OMP_NUM_THREADS = '6'
pip install -r requirements.txt
```

实际验证环境见 `README.md` §2：Python 3.13.9、torch 2.9.1+cu126、numpy 2.3.5、pandas 2.3.3、scikit-learn 1.7.2。

### 3.2 数据与索引

按 README §5.1 从原始 parquet 开始：

```powershell
python scripts\01_download.py
python scripts\02_prepare.py
python scripts\03_concepts.py --export-annotation 100
python scripts\04_graph.py
python scripts\05_index.py
```

最终方案还需要 MiniLM 文档向量与 29 维特征缓存：

```powershell
python scripts\23_dense_minilm.py
python scripts\51_features_neww.py --split both
```

### 3.3 模型

- 最终 GBDT 已包含：`artifacts/final_29d_gbdt.pkl`
- 微调 BGE 未包含：`diagnosis_out/models/bge_ft_mse/`
  - 重新训练：
    ```powershell
    python scripts\52_finetune_bge.py --epochs 3 --bs 16 --lr 2e-5 --tag bge_ft_mse
    ```
  - 或从课程云盘/个人云盘获取后放回该路径。
  - 基础模型：`BAAI/bge-reranker-base`

## 4. 推荐验收命令

### 4.1 快速检查代码可导入

```powershell
python -m py_compile mathrag\final_retrieval.py mathrag\user_profile.py mathrag\user_store.py scripts\59_chat_final.py scripts\63_profile_refresh.py
```

### 4.2 最终链路 dry-run

```powershell
python scripts\59_chat_final.py --query "How to compute the inverse of a 2x2 matrix" --tags "linear-algebra,matrices" --user-id u_calc --dry-run
```

### 4.3 双画像自检

```powershell
python scripts\47_seed_demo_users.py --reset
python scripts\48_build_profiles.py --all --half-life 30 --k 3
python scripts\49_dual_profile_check.py
python scripts\63_profile_refresh.py --all --dry-run
```

### 4.4 最终指标复核

```powershell
python scripts\56_feature_ablation_nw.py
python scripts\58_train_final_29d.py
```

## 5. 提交对应关系

| 课程要求 | 本包对应内容 |
|---|---|
| 源代码 | `mathrag/`、`scripts/`、`configs/` |
| 可复现说明 | `README.md`、`SUBMISSION.md`、`requirements.txt` |
| 最终模型 | `artifacts/final_29d_gbdt.pkl` |
| 结果与分析 | `results/`、`experiments/`、`docs/` |
| AI 使用说明 | `docs/ai_usage_statement.tex` |
| 展示材料 | 海报/PPT/录屏请走 Canvas 展示材料入口，不塞进源码包 |
