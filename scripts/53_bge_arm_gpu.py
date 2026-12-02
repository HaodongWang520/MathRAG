"""步骤 53：任意臂 + 任意 BGE 模型（含微调模型）的 2000 查询 GPU 全量重排。

与 43 的差别：GBDT 前沿用同一套 c26 helper，但 BGE 打分走 GPU + 分片缓存，
并把 GBDT 分数一并存下来，便于后续 GBDT×BGE 分数融合。

    python scripts/53_bge_arm_gpu.py --dev-cache nw_dev --test-cache nw_test \
        --model diagnosis_out/models/bge_ft_mse --out bge2000_nw_ft
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diagnosis_out" / "pylibs"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402

PROC = ROOT / "data" / "processed" / "mse"
CACHE = ROOT / "diagnosis_out" / "cache"
COLS = [0, 1, 3]


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_arm(tag: str):
    obj = joblib.load(CACHE / f"{tag}.joblib")
    if len(obj) == 4:
        X, y, meta, G = obj
        return np.hstack([X, G[:, COLS]]).astype(np.float32), y, meta
    return obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-cache", required=True)
    ap.add_argument("--test-cache", required=True)
    ap.add_argument("--model", default="BAAI/bge-reranker-base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--kmax", type=int, default=25)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--shard", type=int, default=250)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device={device} model={args.model}")
    OUT = ROOT / "diagnosis_out" / args.out
    OUT.mkdir(parents=True, exist_ok=True)
    c26 = _mod("cascade26", ROOT / "scripts" / "26_cascade_k_sweep.py")

    Xd, yd, md = load_arm(args.dev_cache)
    Xt, yt, mt = load_arm(args.test_cache)
    log(f"dev {Xd.shape} / test {Xt.shape}（{len(md)} / {len(mt)} 查询）")
    g = c26.train_gbdt(Xd, yd, md, c26.offs(md))
    gs_all = g.predict_proba(Xt)[:, 1]
    ot = c26.offs(mt)
    del Xd, Xt, yd, yt, g

    tops, gbdt_s, gbdt_rows = [], [], []
    for i, m in enumerate(mt):
        s, e = ot[i], ot[i + 1]
        sc = gs_all[s:e]
        o = np.argsort(-sc)
        tops.append([m["ids"][j] for j in o[: args.kmax]])
        gbdt_s.append(sc[o[: args.kmax]])
        gold = set(m["gold"])
        gbdt_rows.append(metrics_for_query([m["ids"][j] for j in o], list(gold),
                                           {d: 1.0 for d in gold}, [10]))
    K = args.kmax
    ceil = {k: float(np.mean([1.0 if set(m["gold"]) & set(c[:k]) else 0.0
                              for m, c in zip(mt, tops)])) for k in (10, 15, 20, 25)}
    pool_recall = float(np.mean([1.0 if set(m["gold"]) & set(m["ids"]) else 0.0 for m in mt]))
    gbdt_agg = {k: float(np.mean([r[k] for r in gbdt_rows])) for k in ("ndcg@10", "recall@10", "mrr@10")}
    log(f"GBDT 全池：{gbdt_agg}  池召回={pool_recall:.4f}  上限={ceil}")

    q = pd.read_parquet(PROC / "queries_test.parquet", columns=["qid", "text"])
    qtext = dict(zip(q["qid"], q["text"]))
    ddocs = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id", "title", "text"])
    dtext = {d: (str(t or "") + "\n" + str(x or ""))[:1500]
             for d, t, x in zip(ddocs["doc_id"], ddocs["title"], ddocs["text"])}

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).to(device).eval()

    n = len(mt)
    for st in range(0, n, args.shard):
        en = min(st + args.shard, n)
        cache = OUT / f"shard_{st:04d}.npz"
        if cache.exists():
            log(f"shard {st}-{en}: 复用")
            continue
        pairs = [(qtext[m["qid"]], dtext.get(d, "")) for m, c in zip(mt[st:en], tops[st:en]) for d in c]
        t0 = time.time()
        scs = []
        with torch.inference_mode():
            for b0 in range(0, len(pairs), args.bs):
                part = pairs[b0: b0 + args.bs]
                enc = tok([p[0] for p in part], [p[1] for p in part], padding=True, truncation=True,
                          max_length=384, return_tensors="pt")
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device == "cuda" else torch.no_grad():
                    scs.append(model(**enc).logits.view(-1).float().cpu().numpy())
        el = time.time() - t0
        np.savez(cache, scores=np.concatenate(scs), start=st, end=en, elapsed=el)
        log(f"shard {st}-{en}: {el:.0f}s {len(pairs)/max(1e-9, el):.0f} 对/s")

    sc = np.concatenate([np.load(OUT / f"shard_{st:04d}.npz")["scores"] for st in range(0, n, args.shard)])
    s = sc.reshape(n, K)
    np.savez(OUT / f"bge_scores_{n}x{K}.npz", scores=s,
             gbdt=np.asarray(gbdt_s, dtype=np.float32), qids=np.array([m["qid"] for m in mt]))

    rows_by_k, per_k = {}, {}
    for kk in (K, 20, 15, 10):
        rows = []
        for i, m in enumerate(mt):
            gold = set(m["gold"])
            o = np.argsort(-s[i, :kk])
            r = metrics_for_query([tops[i][j] for j in o], list(gold), {d: 1.0 for d in gold}, [10])
            r["qid"] = m["qid"]
            rows.append(r)
        rows_by_k[kk] = rows
        agg = {k: float(np.mean([r[k] for r in rows])) for k in ("ndcg@10", "recall@10", "mrr@10")}
        per_k[str(kk)] = agg
        log(f"BGE K{kk}（{n}）：{agg}")

    per_q = pd.DataFrame(rows_by_k[K])
    per_q.to_csv(OUT / "per_query_csv", index=False, encoding="utf-8")
    # 与 GBDT 全池的配对 bootstrap（K=K 那一档）
    boot = paired_bootstrap([r["ndcg@10"] for r in gbdt_rows], [r["ndcg@10"] for r in rows_by_k[K]])
    json.dump({"cache": [args.dev_cache, args.test_cache], "model": args.model,
               "kmax": K, "n_queries": n, "gbdt": gbdt_agg, "pool_recall": pool_recall,
               "ceiling": {str(k): v for k, v in ceil.items()}, "bge": per_k,
               "bge_minus_gbdt": boot},
              open(OUT / "agg.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"已写 {OUT}")


if __name__ == "__main__":
    main()
