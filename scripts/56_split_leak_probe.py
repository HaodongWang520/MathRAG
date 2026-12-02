"""检查 dev / test 两个官方 split 之间是否存在查询级或金标级的重叠（泄漏体检）。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

PROC = ROOT / "data" / "processed" / "mse"


def as_list(v):
    return [str(x) for x in v] if isinstance(v, (list, tuple, list)) or hasattr(v, "tolist") else [str(v)]


dev = pd.read_parquet(PROC / "queries_dev.parquet")
test = pd.read_parquet(PROC / "queries_test.parquet")
print("dev", dev.shape, list(dev.columns))
print("test", test.shape)

d_txt = set(dev["text"].str.strip().str.lower())
t_txt = test["text"].str.strip().str.lower()
dup_txt = t_txt.isin(d_txt)
print(f"qid 交集: {len(set(dev['qid']) & set(test['qid']))}")
print(f"查询文本重复（test 中与 dev 完全相同的）: {int(dup_txt.sum())} / {len(test)} = {dup_txt.mean():.4f}")

gcol = "gold"
dev_gold = {}
for qid, g in zip(dev["qid"], dev[gcol]):
    dev_gold[qid] = set(g.tolist() if hasattr(g, "tolist") else [g])
all_dev_gold = set().union(*dev_gold.values())
test_gold = {}
for qid, g in zip(test["qid"], test[gcol]):
    test_gold[qid] = set(g.tolist() if hasattr(g, "tolist") else [g])
all_test_gold = set().union(*test_gold.values())

print(f"dev 金标文档数: {len(all_dev_gold)}   test 金标文档数: {len(all_test_gold)}")
inter = all_dev_gold & all_test_gold
print(f"金标文档交集: {len(inter)}")
hit_q = sum(1 for g in test_gold.values() if g & all_dev_gold)
novel = sum(1 for g in test_gold.values() if not (g & all_dev_gold))
print(f"test 查询中，金标文档曾作为 dev 金标出现过的: {hit_q} / {len(test_gold)} = {hit_q/len(test_gold):.4f}")
print(f"金标文档在 dev 里完全没出现过的 test 查询: {novel} ({novel/len(test_gold):.4f})")

# dev 被训练用的 1800 条里的正例覆盖了多少 test 金标
train_gold = set().union(*[dev_gold[q] for q in list(dev_gold)[:1800]])
print(f"训练用 1800 条 dev 的正例文档数: {len(train_gold)}；其中与 test 金标重叠 {len(train_gold & all_test_gold)}")
