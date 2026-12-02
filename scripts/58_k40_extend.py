"""步骤 58：把已有 K25 结果扩到 K40（复用前 25 名分数，只补算 26–40 名）。

    python scripts/58_k40_extend.py --arm bge2000_nw_ft \
        --dev-cache nw_dev_f26_minilm_g --test-cache nw_test_f26_minilm_g \
        --model diagnosis_out/models/bge_ft_mse --tag nw_ft
"""
from __future__ import annotations

import argparse
import glob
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

from mathrag.evaluate import metrics_for_query  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
PROC = ROOT / "data" / "processed" / "mse"
COLS = [0, 1, 3]
KOLD, KNEW = 25, 40
KS = (10, 15, 20, 25, 30, 40)


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load(tag: str):
    obj = joblib.load(CACHE / f"{tag}.joblib")
    if len(obj) == 4:
        X, y, meta, G = obj
        return np.hstack([X, G[:, COLS]]).astype(np.float32), y, meta
    return obj


def old_scores(arm_dir: Path, n: int) -> np.ndarray:
    """复用 43/53 留下的分片（每片 250 查询 × 25 对）。"""
    z = arm_dir / f"bge_scores_{n}x{KOLD}.npz"
    if z.exists():
        return np.load(z)["scores"].reshape(n, KOLD)
    files = sorted(glob.glob(str(arm_dir / "shard_*.npz")))
    parts = []
    for f in files:
        parts.append(np.load(f)["scores"])
    sc = np.concatenate(parts)
    return sc.reshape(n, KOLD)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--dev-cache", required=True)
    ap.add_argument("--test-cache", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--bs", type=int, default=64)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    arm_dir = ROOT / "diagnosis_out" / args.arm
    spec = importlib.util.spec_from_file_location("c26", str(ROOT / "scripts" / "26_cascade_k_sweep.py"))
    c26 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c26)

    Xd, yd, md = load(args.dev_cache)
    Xt, yt, mt = load(args.test_cache)
    log(f"dev {Xd.shape} / test {Xt.shape}")
    g = c26.train_gbdt(Xd, yd, md, c26.offs(md))
    gs = g.predict_proba(Xt)[:, 1]
    ot = c26.offs(mt)
    del Xd, Xt, yd, yt, g

    tops = []
    for i in range(len(mt)):
        s, e = ot[i], ot[i + 1]
        o = np.argsort(-gs[s:e])
        tops.append([mt[i]["ids"][j] for j in o[:KNEW]])

    S = np.full((len(mt), KNEW), np.nan, dtype=np.float32)
    S[:, :KOLD] = old_scores(arm_dir, len(mt))

    q = pd.read_parquet(PROC / "queries_test.parquet", columns=["qid", "text"])
    qtext = dict(zip(q["qid"], q["text"]))
    ddocs = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id", "title", "text"])
    dtext = {d: (str(t or "") + "\n" + str(x or ""))[:1500]
             for d, t, x in zip(ddocs["doc_id"], ddocs["title"], ddocs["text"])}

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).to(device).eval()

    pairs = [(qtext[m["qid"]], dtext.get(d, "")) for m, c in zip(mt, tops) for d in c[KOLD:KNEW]]
    log(f"补算 {len(pairs)} 对（第 26–40 名），总数 {len(mt)*KNEW}")
    t0 = time.time()
    out = []
    with torch.inference_mode():
        for b0 in range(0, len(pairs), args.bs):
            part = pairs[b0: b0 + args.bs]
            enc = tok([p[0] for p in part], [p[1] for p in part], padding=True, truncation=True,
                      max_length=384, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            if device == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out.append(model(**enc).logits.view(-1).float().cpu().numpy())
            else:
                out.append(model(**enc).logits.view(-1).float().cpu().numpy())
    el = time.time() - t0
    extra = np.concatenate(out).reshape(len(mt), KNEW - KOLD)
    S[:, KOLD:] = extra
    log(f"补算完成 {el:.0f}s {len(pairs)/el:.0f} 对/s")

    rows_by_k, agg = {}, {}
    for kk in KS:
        rows = []
        for i, m in enumerate(mt):
            gold = set(m["gold"])
            o = np.argsort(-S[i, :kk])
            r = metrics_for_query([tops[i][j] for j in o], list(gold), {d: 1.0 for d in gold}, [10])
            r["qid"] = m["qid"]
            rows.append(r)
        rows_by_k[kk] = rows
        a = {k: float(np.mean([r[k] for r in rows])) for k in ("ndcg@10", "recall@10", "mrr@10")}
        agg[str(kk)] = a
        log(f"K{kk}: {a}")

    np.savez(arm_dir / f"bge_scores_{len(mt)}x{KNEW}.npz", scores=S,
             qids=np.array([m["qid"] for m in mt]))
    ceil = {str(kk): float(np.mean([1.0 if set(m["gold"]) & set(c[:kk]) else 0.0
                                    for m, c in zip(mt, tops)])) for kk in KS}
    json.dump({"arm": args.arm, "model": args.model, "n": len(mt), "kmax": KNEW,
               "bge": agg, "ceiling": ceil, "sec": round(el, 1)},
              open(arm_dir / "agg_k40.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"已写 {arm_dir}/agg_k40.json")


if __name__ == "__main__":
    main()
