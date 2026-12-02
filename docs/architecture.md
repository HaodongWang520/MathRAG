# mathrag 系统架构图

- 源文件：`architecture.dot`（可维护、可再生成的 Graphviz DOT）
- 渲染产物：`architecture.svg`（矢量，浏览器/Word 2016+ 可插入）、`architecture.png`（2× 位图，报告直接可用）
- 生成时间：2026-11-13；证据来源：本仓库代码 + `results/` 实验输出（全部为当前实际运行结果，置信度 high）

## 图回答的问题

mathrag 如何把原始数学问答帖变成排名答案和带引用的 RAG 回答？图按流程分四个区，从上到下、从左到右阅读：

1. 蓝区（离线索引构建 01–05）：MSE parquet → 02 清洗成 300k 文档与 2×2000 查询；文档再分三路产出：概念词表/共现图、BM25、稠密与概念索引。
2. 橙区（在线检索与重排 06/11）：查询 → 三路各召回 top-4000 → 并集截断成 1500 候选池 → 17 维特征 → GBDT 重排出 top-10。
3. 绿区（RAG 生成 08）：top-10 取前 5 拼编号上下文 → 调交大网关 LLM → 引用支撑检查。
4. 红区（评测与调参）：dev 训练重排模型、金标与外部基准（ProofWikiQA）汇入评测，输出主结果数字。

## 图中刻意标注的负结果

- 灰虚线“图扩展 ✗”：邻居扩展在深度 2000 消融下全部设置显著为负（budget 越大越差）。
- 灰虚线“稠密通道弱”：LSA 通道调参权重被压到 0，已记入报告局限。

这两处用灰色虚线渲染，避免把失败尝试画成正式链路。

## 再生成方法

```bash
# DOT → SVG（需要 node；依赖在 render-tools/ 内）
cd docs/render-tools && npm i && node render.js

# SVG → PNG（Windows 自带 Edge 无头模式，2× 缩放）
"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" --headless --disable-gpu \
  --force-device-scale-factor=2 --hide-scrollbars \
  --screenshot="D:\study\数据挖掘\open\docs\architecture.png" \
  --window-size=1230,2200 "file:///D:/study/数据挖掘/open/docs/architecture.svg"
```

改图只需改 `architecture.dot` 再重跑上面两条命令，不要直接手改 SVG/PNG。
