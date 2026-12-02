# 推荐/排序系统架构（当前版）

日期：2026-11-26  
代码根：`E:\hd_st\datamining\final`

> 说明：这里的“推荐系统”不是传统电商式的 user-item 推荐，而是**数学问答场景下的 query → 文档召回 → 排序 → 答案生成**。  
> item 是答案文档，user 是学生；核心指标是 nDCG / Recall / 引用正确性，而不是 CTR。

## 1. 一段话概括

离线侧把 300k 数学答案文档清洗成 BM25、MiniLM dense、概念倒排、文档图四类索引，并缓存 29 维排序特征，训练 HistGradientBoosting GBDT 做粗排，再用难负例微调 BGE cross-encoder 做精排；在线侧 query 先做中文→英文/规范化，经 BM25、dense、concept、MiniLM 四路召回并 RRF 融合成约 1500 篇候选池，GBDT 取 top25，BGE 重排取 topN，最后把 topN 文档、双画像（兴趣 + 教学）和问题拼成 prompt 交给 LLM，输出带引用答案；用户 ask/click/save/skip 事件写入 SQLite，离线重建画像快照。

## 2. 架构图

```text
┌──────────────────────────────── 离线：索引、特征、模型 ────────────────────────────────┐
│                                                                                         │
│  MSE 原始 parquet                                                                       │
│    ├─ 02 清洗/去重/截断 → docs.parquet（300k 答案文档）                                  │
│    ├─ 03 概念抽取 → concepts.parquet（500 概念 / 97.2 万文档-概念对）                     │
│    ├─ 04 共现图 → graph.pkl（500 节点 / 5974 边 / 8 社区）                               │
│    └─ 05 建索引：BM25 倒排 / MiniLM dense 384d / 概念倒排                                │
│                                                                                         │
│  训练查询（dev 2000）                                                                   │
│    └─ 特征缓存 29 维：24 基础（排名/分数/标签/公式/概念/长度/PPR）                       │
│                       + 2 MiniLM 通道（rank_inv/top100）                                │
│                       + 3 文档图（density/consensus/max_minilm）                        │
│         ↓                                                                               │
│      HistGradientBoosting GBDT → artifacts/final_29d_gbdt.pkl                           │
│         ↓                                                                               │
│      难负例 / MSE 微调 → BAAI/bge-reranker-base → diagnosis_out/models/bge_ft_mse        │
│                                                                                         │
│  评测：dev/test nDCG@10、top25 覆盖、bootstrap CI、分题型/分层                          │
└─────────────────────────────────────────────────────────────────────────────────────────┘

┌──────────────────────────────── 在线：召回 → 粗排 → 精排 → 生成 ────────────────────────┐
│                                                                                         │
│  Query                                                                                  │
│    ├─ 中文→英文（可选/自动）                                                            │
│    ├─ 标签、公式、概念抽取                                                               │
│    └─ 规范化（当前还没有独立 query router）                                              │
│         ↓                                                                               │
│  多路召回（各取 top-4000）                                                               │
│    ├─ BM25（权重 0.10）                                                                 │
│    ├─ dense（权重 0.30）                                                                │
│    ├─ concept（权重 1.50）                                                              │
│    └─ MiniLM（额外通道，权重 2.00）                                                     │
│         ↓ RRF 融合 / 截断                                                                │
│  候选池 1500                                                                             │
│         ↓                                                                               │
│  FeatureBuilder：29 维                                                                   │
│         ↓                                                                               │
│  GBDT 打分 → top25                                                                       │
│         ↓                                                                               │
│  微调 BGE cross-encoder 精排 → topN（默认 5）                                            │
│         ↓                                                                               │
│  ContextBuilder：topN 编号资料，6000 字符上限                                            │
│         ↓                                                                               │
│  DualProfile（兴趣画像 + 教学画像）→ 150–250 token 画像段                                 │
│         ↓                                                                               │
│  Prompt：画像 → 资料 → 问题                                                              │
│         ↓                                                                               │
│  LLM（DeepSeek 兼容网关）→ 答案 + [n] 引用                                               │
│         ↓                                                                               │
│  引用粗检 / 人工抽检                                                                     │
│                                                                                         │
│  事件日志：ask / click / save / skip / downvote → SQLite                                │
│         ↓                                                                               │
│  离线重建：兴趣质心 / 多兴趣中心 / 教学画像快照                                          │
└─────────────────────────────────────────────────────────────────────────────────────────┘
```

## 3. 当前链路的关键参数

| 环节 | 当前设置 |
|---|---|
| 文档规模 | 300k 答案文档 |
| 候选池 | 1500 |
| 召回深度 | 每路 top-4000 |
| 融合 | RRF；BM25 0.10 / dense 0.30 / concept 1.50；MiniLM 额外 2.00 |
| 粗排 | 29 维 GBDT，HistGradientBoosting，输出相关性概率 |
| 粗排截断 | top25 |
| 精排 | 微调 BGE cross-encoder，max_length=384，batch=8 |
| 精排输入 | title + "\n" + text，截断 1500 字符 |
| 最终上下文 | top5，6000 字符 |
| 画像 | 兴趣画像 + 教学画像，150–250 token |
| 当前 test nDCG@10 | 0.9054（BGE 最终口径，K25） |
| top25 覆盖 | dev 0.9755 / test 0.9330 |

## 4. 当前架构的真实瓶颈

### 4.1 精排已经接近 top25 的天花板

test top25 覆盖是 0.9330，BGE 最终 nDCG@10 是 0.9054。  
也就是说，**金标不在 top25 的 6.7% 查询，BGE 再强也救不回来**；BGE 距离“top25 内全命中”的上界只差约 0.028。

这意味着继续堆 BGE 模型、继续调 cross-encoder 的边际收益已经不大。更大的空间在：

- 提升 first-stage recall / top25 覆盖；
- 把 K 从 25 扩到 50，看覆盖和延迟的 trade-off；
- 针对 top25 未命中的 hard query 做专门召回。

### 4.2 粗排和精排的分工已经很明确

- GBDT 负责“从 1500 里捞出 25 个值得精排的”；
- BGE 负责“在 25 个里排对顺序”。

GBDT 的 test nDCG@10 约 0.79，BGE 到 0.9054，说明精排贡献很大。  
但 GBDT 的 top25 覆盖才是 BGE 的输入上限，所以**粗排的第一目标是 coverage，不是 nDCG@10**。

### 4.3 画像目前是 sidecar，不在排序链路里

双画像只渲染进 prompt，不进入 29 维特征。  
之前的实验里，doc-cos 画像特征与金标的 Spearman 只有 0.002 量级，`p_tag_overlap` 也只有 0.02；所以“画像特征进 GBDT”不是当前的高优先级方向。

画像更适合：

- 教学侧：阶段、深度、薄弱点、错误模式；
- 生成侧：例子选择、解释顺序、术语密度；
- query 侧：兴趣簇路由、query 扩展；
- 不适合：作为唯一的 doc relevance 特征。

## 5. 可以继续加入的模块

### P0：先补“上限”和“可信度”

| 模块 | 具体加什么 | 解决什么问题 |
|---|---|---|
| Query 理解/路由 | 题型分类（定义/定理/证明/计算/应用）、公式规范化、中文→英文缓存、多轮 query rewrite | 现在所有问题走同一条链路；证明题和计算题的最优召回/回答策略不同 |
| 召回扩容 | K 25→50；加 learned sparse（SPLADE）或 BGE-M3 dense；加 doc2query/概念扩展 | 直接抬高 top25/top50 覆盖，给 BGE 更多正确候选 |
| 引用支撑 | NLI/entailment 判断引用句是否真被资料支持；零引用检测；引用编号校验 | 当前 `citation_support` 是词重叠启发式，中文还会返回空 token，容易漏检 |
| 低分拒答 | 用 BGE 最高分/校准分数做阈值；低分时明确说“资料不足” | 2000 条 test 里约 6.75% nDCG=0；低分拒答能压一部分幻觉 |
| 多金标评测 | 100–200 条 query 做多金标/人工 pairwise；加 answer quality、rejection、calibration | 单金标 nDCG 无法评价“另一个同样正确的答案”和个性化 |

### P1：提升排序和多样性

| 模块 | 具体加什么 | 解决什么问题 |
|---|---|---|
| Listwise LTR | 用 LambdaRank / Softmax 替代 pointwise GBDT；或 GBDT + listwise 蒸馏 | 当前 GBDT 是逐篇打分，缺少“同一 query 内相对顺序”的优化 |
| Cross-encoder 集成 | BGE + 另一个 cross-encoder（如 bge-m3 / jina reranker）做加权/投票 | 单模型精排容易在少数题型上失手；集成可降方差 |
| 多样性 | MMR / DPP / 概念覆盖约束；同一解法只留 1–2 篇 | top5 可能全是同一种解法，答案缺少多角度 |
| 难度/先修覆盖 | 给文档打难度、先修概念；按教学画像选合适难度 | 数学问答不只是“相关”，还要“讲得动” |
| 校准 | GBDT/BGE 分数做 isotonic/Platt 校准；分题型阈值 | 当前分数是模型原始分，拒答阈值不稳定 |

### P1：反馈闭环（已落地）

| 模块 | 当前实现 | 还缺什么 |
|---|---|---|
| 真实反馈事件 | `59_chat_final.py` 回答后支持 `c1/s2/k3` 标记，写 `click/save/skip` 到 `events`；`--no-feedback` 可关 | `downvote`、停留时长、是否复制、是否追问还没有专门入口 |
| 在线状态 | 59 进程内 `_PROFILE_CACHE` 按 user_id 缓存 `DualProfile`，`turns/recent_tags/followups` 跨轮累积 | 进程重启后仍回到快照；需要把轻量教学状态定期回写 |
| 定期重建 | `scripts/63_profile_refresh.py` 按“新增 doc 事件 ≥ 阈值 / 快照年龄 ≥ 24h”重建；支持 `--force/--dry-run` | 还没有接 Task Scheduler/cron；没有重建失败告警 |
| 负反馈 | `skip` 写入事件，权重 0，兴趣构建忽略 | 还没有把 `skip/downvote` 做负样本训练 GBDT/BGE |
| A/B & exposure | 还没有 | 需要曝光位置、点击、跳过的日志和 interleaved/AB 框架 |

### P2：图谱与个性化

| 模块 | 具体加什么 | 解决什么问题 |
|---|---|---|
| 异构图 | user–doc–tag–concept 异构图；meta-path / GraphSAGE / PPR | 当前只有文档共现图 + 3 维图特征，用户侧没有进图 |
| 兴趣路由 | 多兴趣中心 + 注意力权重；query 先选簇再召回 | 单质心会把“实分析 + 线代”平均成中间点 |
| 冷启动主动学习 | 新用户 3–5 个 pairwise 选择，而不是长问卷 | 问卷字段多、填写成本高；pairwise 更接近真实偏好 |
| Bandit | 对候选文档做探索/利用；用反馈更新 | 长期只看当前模型排序，缺少探索新文档 |

### P2：工程与服务

| 模块 | 具体加什么 | 解决什么问题 |
|---|---|---|
| ANN | MiniLM/概念索引上 HNSW/FAISS；候选池缓存 | 300k 全量 exact search 的延迟和吞吐上限 |
| 缓存 | query→候选池、query→BGE 分数、热门 query 结果 | 降低重复 query 成本 |
| 异步/批处理 | BGE batch、GPU 队列、超时降级 | 交互式体验和峰值吞吐 |
| 监控 | 每路召回命中率、top25 覆盖、拒答率、引用失败率、P95 延迟 | 现在只有离线指标，线上退化不可见 |

## 6. 如果只做三件事

1. **把 top25 覆盖提上去**：K 25→50、加 learned sparse / 概念扩展、针对未命中 query 做 hard query 分析。  
   这是当前 0.9054 继续上涨的最大空间。
2. **把引用和拒答做硬**：NLI 引用支撑 + 零引用检测 + BGE 低分拒答。  
   这是数学问答最影响可信度的部分。
3. **继续把反馈闭环做实**：59 已经支持 click/save/skip，在线缓存 DualProfile，`63_profile_refresh.py` 定期重建；下一步补 downvote/停留时长、负样本训练和曝光日志。  
   没有反馈，画像和排序都只能停在离线快照。

## 7. 不建议现在做的事

- **不要继续把 doc-cos 画像特征硬塞进 GBDT**：前一轮实验 dev +0.0018 / test +0.0032，CI 跨 0；`p_doc_cos` 的 Spearman 只有 0.002。
- **不要在没有多金标的情况下继续调 test**：0.9054 已经是 test 口径，继续按 test 调参有过拟合风险。
- **不要先上 GNN/大模型精排**：top25 覆盖不解决，精排模型再强也只能在 93.3% 里做文章。
- **不要把 LLM-as-judge 当唯一指标**：数学答案的对错需要符号/数值/人工校验，LLM 评委只能做辅助。

## 8. 一句话结论

当前系统是一个**“多路召回 + 29 维 GBDT 粗排 + 微调 BGE 精排 + 双画像提示 + LLM 生成”**的数学 RAG 推荐链路；精排已接近 top25 上限，下一步的增量主要来自**召回覆盖、引用/拒答、反馈闭环**，而不是继续加画像特征或继续堆精排模型。

## 9. 代码模块（压缩后）

| 领域 | 权威模块 | 职责 |
|---|---|---|
| 上下文/引用 | `mathrag/context.py` | `load_texts`、`build_context`、`citation_support` |
| 最终检索 | `mathrag/final_retrieval.py` | 29 维 GBDT top25 + BGE topN |
| 教学/会话画像 | `mathrag/profile.py` | `SessionProfile`、问卷、教学段渲染 |
| 兴趣/双画像 | `mathrag/user_profile.py` | `InterestProfile`、`build_interest`、`DualProfile`、`build_dual/save_dual` |
| 画像存储 | `mathrag/user_store.py` | SQLite `users/events/profiles` + 事件水位 |
| 画像重建 | `scripts/48_build_profiles.py`、`scripts/63_profile_refresh.py` | 全量/增量重建 |
| 在线问答 | `scripts/59_chat_final.py` | 最终排序、画像注入、LLM、反馈 |

`profile_builder.py`、`interest.py`、`teaching.py`、`userstore.py` 现在是兼容导出层；新代码只从上面四个权威模块导入。
