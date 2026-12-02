# 兴趣路并入候选池 pilot（方式 A）

> 2026-11-26 更新：方式 A 的代码已全部撤回（`pool_extra_runs` / `interest_run` / `pool_ids` 已删除，`scripts/60_interest_pool_pilot.py` 已删除）。本报告仅作历史负结果存档，不要再按文中的实现去调用。

## 结论

**当前 demo 用户上没有可用的增益。**

- 兴趣质心 top300 召回 **0/37 命中当前 qid 的金标**；
- 并入候选池后，pool hit 仍是 **0.9459**，没有变化；
- GBDT 口径 nDCG@10 从 **0.8582 → 0.8601**，只 +0.0019，且变化只来自 `q0000811` 一条，不是兴趣路命中金标；
- BGE 口径在 `u_calc` 15 条上 **0.8667 → 0.8667**，完全不变。

因此，**方式 A 作为“召回路”不成立**。不建议据此直接进入 36 维 GBDT 重训；先把兴趣画像改造成“候选池内 doc 级重排特征”再验证，才可能有机会。

## 实验设置

- 数据：`data/profiles/profiles.sqlite` 里的 `u_calc`、`u_analysis` 两个 demo 用户，共 **37 个 qid 用例 / 35 个唯一 qid**。
- 画像构造：对每个 qid 只用**该 qid 首次 ask 之前**的事件，并排除当前 qid，避免金标泄漏；半衰期 30 天，k=3。
- 兴趣路：用 3 个兴趣质心对 300k 文档向量打分，取 top300，按 RRF 并入候选池；权重扫 0.1/0.2/0.3/0.5。
- 排序：29 维 GBDT + 离线 MiniLM 名次缓存；BGE 复核只在 `u_calc` 15 条上跑 baseline 与 w=0.5。

## 结果

| 配置 | pool hit | top25 hit | nDCG@10 | 兴趣路金标命中 |
|---|---:|---:|---:|---:|
| baseline | 0.9459 | 0.9189 | 0.8582 | — |
| w=0.1 | 0.9459 | 0.9189 | 0.8582 | 0 / 37 |
| w=0.2 | 0.9459 | 0.9189 | 0.8582 | 0 / 37 |
| w=0.3 | 0.9459 | 0.9189 | 0.8582 | 0 / 37 |
| w=0.5 | 0.9459 | 0.9189 | 0.8601 | 0 / 37 |

w=0.5 的 nDCG 差值：**+0.0019，95% CI [0.0000, 0.0056]**；只改了 `u_calc/q0000811` 一条（0.4307 → 0.5000）。

BGE 复核（`u_calc`，15 条）：

| 配置 | nDCG@10 |
|---|---:|
| baseline | 0.8667 |
| w=0.5 | 0.8667 |

差值 **0.0000**。

## 为什么兴趣路没有命中

我检查了金标在兴趣质心空间的排名：

| qid | 当前 gold 在兴趣质心空间的排名 |
|---|---:|
| `q0002003` | 28,212 |
| `q0002308` | 82,366 |
| `q0001718` | 222,568 |

即使按“与 query 最相似的那个兴趣簇”单独取，`q0002003` 的金标仍在 **17,711** 名，远在 top300 之外。

原因是兴趣质心本质上是“用户过去读过什么”的中心，不是“当前问题相关什么”。top300 里主要是历史文档：

```text
d0001923 / d0001023 / d0000376911 / d0003145 ...
```

这些是用户以前交互过的文档，而不是当前 qid 的金标。demo 用户的历史又是“只记录 gold 文档”的理想化历史，仍然打不中，真实点击历史只会更噪。

## 这意味着什么

1. **兴趣画像不适合做“召回路”。** 它天然把候选池拉向历史主题，而不是当前问题。
2. **doc 级兴趣相似度仍可能有用，但只能做“池内重排特征”。** 当前 gold 大多已经在 1500 候选池里；`cos(doc, interest_centroid)` 可以在已召回的候选之间区分“更符合用户兴趣”的文档。这属于方式 B，不是方式 A。
3. **不要用 demo 的 +0.0019 当信号。** 它只来自一条 query 的池扰动，兴趣路金标命中为 0，不能证明画像有效。
4. **如果继续做，先做“池内 doc 级特征”的小实验，而不是重训 36 维 GBDT。** 但现有 test 没有 user_id/timestamp，仍需先构造 point-in-time 用户数据；否则无法训练。

## 本次代码改动

- `mathrag/rerank.py`：`FeatureBuilder` 新增可选 `pool_extra_runs`，支持多路额外召回；默认空，不改变原单路行为。
- `mathrag/final_retrieval.py`：`FinalRanker.rank()` 新增 `interest_run` / `interest_weight`；`RankResult` 新增 `pool_ids`，便于算 pool recall。
- 新增 `scripts/60_interest_pool_pilot.py`：point-in-time 画像、兴趣路 topK、权重扫描、BGE 复核。
- 默认 `59_chat_final.py` 行为未变，已用 `--qid q0002308 --dry-run --no-bge` 验证。

## 产物

- `diagnosis_out/interest_pool_pilot.json`
- `diagnosis_out/interest_pool_pilot.csv`
- `diagnosis_out/interest_pool_pilot_bge_calc.json`

## 局限

- 只有 2 个 demo 用户、37 条用例，统计功效很弱；
- demo 事件是从 test qid 采的、且只记录 gold 文档，画像偏理想化；
- BGE 只复核了 `u_calc` 15 条，`u_analysis` 未跑 BGE；
- 未测试 follow-up / 重复提问场景；兴趣路在“同一主题连续追问”时可能比新问题更有效。
