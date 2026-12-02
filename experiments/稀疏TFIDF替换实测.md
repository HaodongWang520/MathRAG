# 稀疏 TF-IDF 替换 dense 通道实测（w=0.3）+ 其上的 BGE 级联

协议：300 条 test 查询（同一批 qid）、24 维特征、RRF 池 1500、depth 4000；
显著性一律为配对 bootstrap（5000 次，nDCG@10）。所有数字为实测，未做估算。

## 1. 改了什么

| 位置 | 改动 |
|---|---|
| `mathrag/index.py` | `DenseIndex` 新增 `backend="sparse"`：`TfidfVectorizer(analyzer=tokenize, max_features, min_df=3, norm="l2", dtype=float32)`，**不做 SVD**，落盘 `index/dense_sparse.npz`；`search` 用 `sparse_matrix @ q.T` |
| 索引产物 | 300000 × 71439，nnz 13,092,747，建索引 31 秒 |
| `configs/default.yaml` | `index.dense.backend: sparse`；`retrieve.weights` = bm25 0.5 / **dense 0.3** / concept 1.0；新增 `retrieve.tuned_weights_file: ""`（否则 dense 会被旧调参文件覆盖回 0.0）；`rerank.pool_rrf_weights` dense 0.0 → **0.3** |
| 备份 | 原 LSA 索引 `dense_embeddings.lsa.bak` / `dense_meta.lsa.bak`（回退用） |

> 评测口径修正：两套缓存最初查询集不同（一处是 `--n-test 300` 随机采样、一处是文件前 300 条），只有 47 条重合，早期的“稀疏 − LSA”数字作废。本报告全部改为**同一批 300 条 qid** 重新配对。

## 2. 检索层（200 查询探针，`scripts/27_sparse_probe.py`）

单通道金标召回：

| 通道 | R@10 | R@100 | R@1500 |
|---|---|---|---|
| BM25 | 0.210 | 0.370 | 0.560 |
| 稀疏 TF-IDF（dense 位） | 0.165 | 0.320 | 0.520 |
| 概念通道 | 0.430 | 0.675 | 0.870 |

融合权重扫描（池召回 / 池 nDCG@10）：w=0 → 0.865 / 0.3408；**w=0.3 → 0.870 / 0.3422**；w=0.7 → 0.860 / 0.3003。

读法：稀疏 TF-IDF 作为独立通道**全面弱于 BM25**（每个切点都低 0.04–0.05），加权 0.3 只换来池召回 +0.005，而 0.7 会把 concept 权重压掉、反而掉池 nDCG。

## 3. 重排层：稀疏 vs LSA（同一 300 查询，`scripts/28_dense_ab.py`）

| 栈 | 池召回 | LambdaMART | pointwise GBDT | LM R@10 |
|---|---|---|---|---|
| LSA（原） | 0.8833 | 0.6084 | 0.6067 | 0.7033 |
| 稀疏 TF-IDF w=0.3 | 0.8800 | 0.6087 | 0.5998 | 0.7000 |
| Δ（稀疏 − LSA） | −0.0033 | **+0.0003 [−0.0116, +0.0120] 不显著** | **−0.0069 [−0.0239, +0.0094] 不显著** | −0.0033 |

即：换通道对重排质量**没有任何可见影响**，池召回还小幅退步（−0.0033，噪声量级）。

## 4. BGE 级联（GBDT 粗排前 K → BGE 精排，`scripts/29_cascade_sparse.py`）

`bge-reranker-base`，CPU 16 线程、batch 12，实测 **6.49 对/秒**（7500 对耗时 1135 秒）。

| 配置 | nDCG@10 | R@10 | MRR@10 | 前 K 上限 | Δ vs GBDT |
|---|---|---|---|---|---|
| GBDT 全池 | 0.5998 | 0.6900 | 0.5713 | — | — |
| 级联 K=10 | 0.6649 | 0.6900 | 0.6566 | 0.6900 | +0.0651 [+0.0443,+0.0874] **显著** |
| 级联 K=15 | 0.6877 | 0.7200 | 0.6769 | 0.7233 | +0.0879 [+0.0609,+0.1164] **显著** |
| 级联 K=20 | 0.6921 | 0.7300 | 0.6795 | 0.7333 | +0.0923 [+0.0628,+0.1225] **显著** |
| **级联 K=25** | **0.7030** | 0.7433 | 0.6895 | 0.7500 | **+0.1032 [+0.0714,+0.1349] 显著** |

K=25 吃到前 25 上限的 93.7%（0.7030 / 0.7500）。

两栈对照（同 300 qid，K=25）：

| 栈 | GBDT 基线 | 级联 K=25 |
|---|---|---|
| LSA | 0.5953 | 0.7094 |
| 稀疏 TF-IDF | 0.5998 | 0.7030 |
| Δ（稀疏 − LSA） | — | **−0.0064 [−0.0301, +0.0165] 不显著** |

早期 K 档对比也印证这一点：K=10 稀疏 0.6649 > LSA 0.6578，K=15 稀疏 0.6877 > LSA 0.6745，K=20 基本持平（0.6921 vs 0.6925），K=25 起 LSA 反超，K=50 LSA 0.7211。**稀疏通道的 BGE 增益集中在前 15 名，饱和更早**——因为它的粗排更依赖标签/概念特征，前 25 里“标签对但语义不相关”的候选更多，BGE 需要更大 K 才能翻出来。

## 5. 判读

1. **稀疏 TF-IDF 与 BM25 是同一类信号**：同一个 `tokenize`、同一个文档字段、同样的词频统计，只是 BM25 保留长文档饱和度、TF-IDF 做了 L2 归一。两者排序高度相关，第三路的“信息增量”接近零——这就是池召回 +0.005、重排 ±0.007 的全部来源。
2. **真正的收益仍在 BGE 层**：换不换 dense，BGE 级联都把 nDCG@10 从 ~0.60 抬到 0.70 以上（+0.10，两个栈一致、都显著）。所以“基于 BGE 精排的基础”是对的，但**这个基础不需要靠稀疏通道建立**。
3. **稀疏不是“更轻”的替代**：内存确实降了（300k×256 float32 = 293MB 降到 nnz 13.09M ≈ 105MB 数据体量），但建索引/查询速度与 LSA 同档，而少了一份稠密语义的鲁棒性。
4. 想真正抬检索上限，正确动作是 dense 换 **MiniLM**（仓库既有缓存：pool 0.969、LambdaMART 0.7869），不是换稀疏。

## 6. 建议

- 若只追求“蒸一版无冗余通道”：回退 LSA，或直接切 `minilm`（配置一行，`retrieve.py:53` 已支持），**不建议保留 sparse**。
- BGE 级联保留，K 取 15–25：在线 RAG（top_n=5）用 15–20，离线评测用 25。
- 待办未落地项：把已验证有效的语义 4 维 + 标签去偏 2 维写进 `rerank.FEATURES`；用 24 维重训 `rerank_model.pkl` 修掉 `rag.py` 的 21/24 守卫。

## 7. 复现

```
python scripts/27_sparse_probe.py                     # 单通道 & 权重扫描（200 查询）
python scripts/28_dense_ab.py                        # 稀疏 vs LSA（300 查询，24 维）
python scripts/29_cascade_sparse.py --n 300 --kmax 25 --batch 12
python scripts/29b_cascade_stack_ab.py --n 300 --k 25
```

产物：`diagnosis_out/sparse_probe/probe_n200.json`、`diagnosis_out/dense_ab/dense_ab.json`、
`diagnosis_out/cascade_sparse/{sweep_n300_k25_sparse.json, bge_top25_n300_sparse.npz, stack_ab_n300_k25.json}`、
缓存 `diagnosis_out/cache/{test_d4000_p1500_n0_rrf_bm25_sparse_f24.joblib}`（全量 2000 查询）与 `..._n300_...`（旧随机 300，已弃用）。
