"""在 dev 末 200 条（未参与训练、只用于早停）上，比较零样本 vs 微调 CE 的池前 25 重排效果。

这一组查询与 test 完全不相交，可作为「同数据集但不共享查询/标签」的独立复核。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diagnosis_out" / "pylibs"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

from mathrag.evaluate import metrics_for_query  # noqa: E402

PROC = ROOT / "data" / "processed" / "mse"
CACHE = ROOT / "diagnosis_out" / "cache"
K = 25


def score(model_dir: str, pairs, device, tok=None, model=None):
    if tok is None:
        tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir, num_labels=1).to(device).eval()
    scs = []
    with torch.inference_mode():
        for b0 in range(0, len(pairs), 64):
            part = pairs[b0: b0 + 64]
            enc = tok([p[0] for p in part], [p[1] for p in part], padding=True, truncation=True,
                      max_length=384, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            if device == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    scs.append(model(**enc).logits.view(-1).float().cpu().numpy())
            else:
                scs.append(model(**enc).logits.view(-1).float().cpu().numpy())
    return np.concatenate(scs)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, _, meta, _ = joblib.load(CACHE / "nw_dev_f26_minilm_g.joblib")
    hold = meta[-200:]

    q = pd.read_parquet(PROC / "queries_dev.parquet", columns=["qid", "text"])
    qtext = dict(zip(q["qid"], q["text"]))
    ddocs = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id", "title", "text"])
    dtext = {d: (str(t or "") + "\n" + str(x or ""))[:1500]
             for d, t, x in zip(ddocs["doc_id"], ddocs["title"], ddocs["text"])}

    tops = [m["ids"][:K] for m in hold]
    pairs = [(qtext[m["qid"]], dtext.get(d, "")) for m, c in zip(hold, tops) for d in c]
    print(f"dev 留出 {len(hold)} 条，{len(pairs)} 对", flush=True)

    res = {}
    for name, path in (("zs", "BAAI/bge-reranker-base"), ("ft", "diagnosis_out/models/bge_ft_mse")):
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=1).to(device).eval()
        sc = score(path, pairs, device, tok, model).reshape(len(hold), K)
        vals = []
        for i, m in enumerate(hold):
            gold = set(m["gold"])
            ids = [tops[i][j] for j in np.argsort(-sc[i])]
            vals.append(metrics_for_query(ids, list(gold), {d: 1.0 for d in gold}, [10])["ndcg@10"])
        res[name] = np.array(vals)
        print(f"{name}: nDCG@10={res[name].mean():.4f}", flush=True)
        del model
        torch.cuda.empty_cache()

    d = res["ft"] - res["zs"]
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(d), size=(2000, len(d)))
    boot = d[idx].mean(axis=1)
    print(f"微调 vs 零样本（dev 留出 200）：Δ={d.mean():+.4f} "
          f"[{np.percentile(boot,2.5):+.4f},{np.percentile(boot,97.5):+.4f}]")


if __name__ == "__main__":
    main()
