# 双画像：兴趣画像 + 教学画像（user_id / 交互时间戳）

> 目标：不再用一个向量打天下。  
> 兴趣画像回答“关心什么主题”，教学画像回答“该怎么讲”。  
> 代码：`mathrag/user_store.py`、`mathrag/profile.py`、`mathrag/user_profile.py`（构建与渲染都在这里）。  
> `user_profile.py` 是唯一权威实现；`profile_builder.py`、`interest.py`、`teaching.py`、`userstore.py` 只是兼容层。

## 1. 数据层：user_id + 事件时间戳

SQLite 文件：`data/profiles/profiles.sqlite`（路径由 `paths.profiles` 配置）。

| 表 | 字段 | 说明 |
|---|---|---|
| `users` | `user_id, bio, created_at` | Bio 用于冷启动；不存对话正文 |
| `events` | `user_id, item_id, item_kind, event_type, ts, weight, meta` | `item_kind=query/doc`，`event_type=ask/click/save/skip/downvote` |
| `profiles` | `user_id, payload, updated_at` | 双画像快照（JSON） |

- 时间统一为带时区 ISO 8601（`2026-11-26T10:32:49+08:00`），可直接按 `ts` 排序。
- 索引 `idx_events_user_ts(user_id, ts)`。
- 事务连接用 `_conn()`：成功提交、异常回滚、始终 `close()`，避免 Windows 下 SQLite 文件锁残留。

写入路径（RAG 每次问答）：

```bash
python scripts/08_rag.py --user-id u_calc --no-rerank --dry-run
```

每次查询追加一条 `ask` 事件（`item_id=qid`，`meta.tags/qtype`，`ts=now_iso()`）。  
评测时加 `--no-log-events`，只读画像、不污染事件表。

## 2. 兴趣画像：指数时间衰减 + 加权质心

对每条正反馈文献事件：

\[
w_i=\left(\frac{1}{2}\right)^{\frac{\Delta t_i}{T_{1/2}}}
\]

- `T_1/2` 默认 30 天，可 `--half-life` 调整。
- `Δt` 为交互距今的天数；未来时间按 0 处理。
- 单物品累计权重上限 2.0，避免连续点击把质心拉偏。

加权质心：

\[
\mu_{hist}=\mathrm{normalize}\left(\frac{\sum_i w_i v_i}{\sum_i w_i}\right)
\]

有 Bio 时做贝叶斯混合（`bio_prior=3.0`）：

\[
\mu=\mathrm{normalize}\left(\frac{3\,\mu_{bio}+\sum_i w_i\,\mu_{hist}}{3+\sum_i w_i}\right)
\]

冷启动（无任何文献交互）直接用 Bio 编码，`source=cold_bio`。  
有效交互 ≥ 4 且 `2k` 时做加权球面 k-means，得到 k 个兴趣中心（默认 k=3），避免“实分析 + 组合数学”被平均成一个中间点。

## 3. 教学画像

沿用 `SessionProfile` 的字段，但由数据库快照提供：

- 阶段：高中 / 本科低年级 / 本科高年级 / 研究生 / 自学
- 目标：考试 / 作业 / 科研 / 兴趣
- 解释深度：L1 直觉、L2 推导、L3 严格
- 已学课程、已掌握、薄弱点、错误模式、追问计数

教学画像只从问卷与显式反馈更新，不从问题文本猜“薄弱点”，避免误判固化。  
RAG 每轮用 `observe()` 更新内存中的追问/近期标签，但**不回写快照**；需要更新时重新跑构建脚本。

## 4. 渲染：150–250 token，先兴趣后教学

`DualProfile.render(max_tokens=250)`：

1. 兴趣段（≤80 token）：关注方向 top4 + 各兴趣簇及占比。
2. 教学段：阶段/目标、L1-L3、已掌握/薄弱、讲解约定。
3. 超预算时**先砍兴趣段、保留教学段**（“怎么讲”优先）。
4. 冷启动不输出“单一主兴趣”。

实测（`--half-life 30 --k 3`）：

| 用户 | source | 文献/事件 | 中心 | tokens |
|---|---|---|---|---|
| `u_calc` | hybrid | 14 / 18 | 3 | 229 |
| `u_analysis` | hybrid | 22 / 22 | 3 | 216 |
| `u_cold` | cold_bio | 0 / 0 | 0 | 151 |

`u_calc` 关注方向：`calculus、integration、derivatives`；  
`u_analysis`：`real-analysis、functional-analysis、lebesgue-measure、linear-algebra`（含明显兴趣漂移）；  
`u_cold`：仅冷启动段 + 高中/L1 教学段。

## 5. 构建与使用

```bash
# 1) 造演示用户（可 --reset 清空后重建）
python scripts/47_seed_demo_users.py --reset

# 2) 构建双画像快照（Bio 编码 + 时序质心 + 多兴趣）
python scripts/48_build_profiles.py --all --half-life 30 --k 3
python scripts/48_build_profiles.py --user-id u_calc --half-life 30 --k 3

# 3) 用双画像跑 RAG（先 dry-run 看 prompt）
python scripts/08_rag.py --n 50 --user-id u_calc --no-rerank --dry-run
python scripts/08_rag.py --n 5 --user-id u_calc --no-rerank          # 真实生成需 API key

# 4) 自检
python scripts/49_dual_profile_check.py     # 8/8 PASS
```

优先级：`--user-id`（双画像）> `--session`（会话级临时画像）。同时传时以双画像为准，问卷字段不注入。

### 5.1 新用户首次问卷

`59_chat_final.py` 在 `--user-id` 没有 `teaching` 快照时，会弹 5 题问卷：

1. 学习阶段：`high_school / undergrad_low / undergrad_high / master / self`
2. 主要目标：`exam / homework / research / interest`
3. 已学课程（逗号分隔）
4. 解释深度：`L1 / L2 / L3`
5. 知识状态：`已掌握=…;薄弱=…`

另加 2 个可选项：回答语言（默认中文）、讲解风格（逗号分隔）。

```bash
python scripts/59_chat_final.py --user-id u_new --onboarding
```

- 交互终端下默认自动弹；非交互终端/自动化脚本用 `--onboarding` 强制弹。
- 全部回车跳过则不保存，下次仍会询问。
- 问卷只写 `teaching`，不碰已有 `interest`；后续有 `click/save` 事件后跑
  `48_build_profiles.py` 或 `63_profile_refresh.py` 重建兴趣画像。
- 不想弹问卷用 `--no-onboarding`，没有快照时直接不注入画像。

### 5.2 反馈闭环（59 写 click/save/skip + 在线缓存 + 定期重建）

`59_chat_final.py` 在真实回答后默认（交互终端）提示对最终展示的文档打标：

```text
c1  点击第 1 篇
s2  收藏第 2 篇
k3  跳过第 3 篇
c1,s2,k3  可多项
回车       本轮不写
```

反馈前先打印**当前问题、每篇标题和正文前 360 字**，避免只凭一行标题判断相关性；终端宽度会自动换行。

- `click` / `save` / `skip` 都写入 `events`，`item_kind=doc`；
- `skip` 权重 0，兴趣构建会忽略；`click` 1.0，`save` 1.5；
- `meta` 带 `tags/qtype/surface/rank/qid`，不存问答正文；
- 自动化或评测用 `--no-feedback`；`--feedback` 可强制开启；`--no-log-events` 连 ask 和反馈都不写；
- 59 进程内用 `_PROFILE_CACHE` 按 `user_id` 缓存 `DualProfile`，同一会话的 `turns/recent_tags/followups` 会累积。

反馈写入后，用增量脚本刷新画像快照（不必每次重建）：

```bash
# 新增文档事件 >= 10，或快照超过 24 小时，才重建
python scripts/63_profile_refresh.py --all
python scripts/63_profile_refresh.py --user-id u_calc --min-new-events 5
python scripts/63_profile_refresh.py --all --dry-run
python scripts/63_profile_refresh.py --all --force --half-life 30 --k 3
```

- 只看 `doc` 事件是否达到阈值；`ask` 不触发兴趣重建；
- 快照 payload 里存 `meta.event_watermark`，按事件 id 增量判断，避免同一秒内新增事件被时间戳比较漏掉；
- `--max-age-hours 24` 是兜底，避免长期没反馈时快照永远不更新；
- 生产环境可用 Windows Task Scheduler / cron 每天跑一次 `--all`，不要把重建放进每轮问答。

Windows 每日 03:00 的示例（只创建计划任务，不改业务代码）：

```powershell
schtasks /Create /TN MathRAGProfileRefresh /SC DAILY /ST 03:00 `
  /TR "E:\Anaconda\python.exe E:\hd_st\datamining\final\scripts\63_profile_refresh.py --all" /F
```

## 6. 与 GBDT/BGE 融合的关系（未默认启用）

`InterestProfile.feature(qvec)` 已提供三个候选特征：

- `profile_cos_single`：单质心与查询向量的余弦
- `profile_cos_top1`：多兴趣中心的最大余弦
- `profile_interest_entropy`：兴趣簇权重熵（兴趣集中度）

**尚未加入 `mathrag/rerank.py` 的 `FEATURES`**，因为：

1. 改特征会改变 17 维模型输入，现有 `rerank_model.pkl` 直接失效；
2. 需要按 user_id 对齐查询，而 MSE 测试集本身没有 user_id / 时间戳（离线无法直接评估增益）；
3. 若要上线，建议先做 17 维 vs 20 维的配对 bootstrap，确认 nDCG 提升再替换模型。

## 7. 已知边界

- 兴趣画像依赖 `dense_minilm.npy`（300000×384）；Bio 编码用 1×384 空索引，避免加载全量文档向量。
- 事件表只存 `doc_id / qid` 与标签，不存问题全文与回答，降低隐私风险。
- 演示数据的标签筛选已修正（此前 `norm()` 对 numpy 数组返回空列表，导致回退到全量前 14 条，混入 real-analysis / number-theory）；现在是按 `focus` 标签命中后取前 N 条。
- 快照不会因每次问答自动更新；教学画像的“追问/近期标签”只在进程内生效。

## 8. 代码结构（压缩后）

| 模块 | 职责 | 状态 |
|---|---|---|
| `mathrag/profile.py` | `SessionProfile`、五题问卷、教学段渲染、token 估算 | 权威 |
| `mathrag/user_profile.py` | `InterestProfile`、`build_interest`、`DualProfile`、`build_dual`、`save_dual`、注意力相似度 | 权威 |
| `mathrag/user_store.py` | SQLite `users/events/profiles`，事件 id 水位 | 权威 |
| `mathrag/profile_builder.py` | `build_dual/save_dual` 兼容导出 | 兼容层 |
| `mathrag/interest.py` | `attention_similarity` 兼容导出 | 兼容层 |
| `mathrag/teaching.py` | `SessionProfile` 兼容导出 | 兼容层 |
| `mathrag/userstore.py` | `ProfileStore` 兼容导出 | 兼容层 |

原则：新代码只从 `profile.py`、`user_profile.py`、`user_store.py` 导入；旧脚本不需要改 import 也能跑。
