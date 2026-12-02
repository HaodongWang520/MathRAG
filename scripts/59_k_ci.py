"""步骤 59：K25/K30/K40 的配对 bootstrap（只为两条关键臂）。"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diagnosis_out" / "pylibs"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402

from mathrag.evaluate import metrics_for_query  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
COLS = [0, 1, 3]
KNEW = 40


def load(tag):
    X, y, meta, G = joblib.load(CACHE / f"{tag}.joblib")
    return np.hstack([X, G[:, COLS]]).astype(np.float32), y, meta


def boot(a, b, reps=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(a)
    d = []
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        d.append(a[idx].mean() - b[idx].mean())
    d = np.array(d)
    return float(a.mean() - b.mean()), [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--dev-cache", required=True)
    ap.add_argument("--test-cache", required=True)
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("c26", str(ROOT / "scripts" / "26_cascade_k_sweep.py"))
    c26 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c26)

    Xd, yd, md = load(args.dev_cache)
    Xt, yt, mt = load(args.test_cache)
    g = c26.train_gbdt(Xd, yd, md, c26.offs(md))
    gs = g.predict_proba(Xt)[:, 1]
    ot = c26.offs(mt)
    tops = []
    for i in range(len(mt)):
        s, e = ot[i], ot[i + 1]
        o = np.argsort(-gs[s:e])
        tops.append([mt[i]["ids"][j] for j in o[:KNEW]])
    del Xd, Xt, g

    S = np.load(ROOT / "diagnosis_out" / args.arm / f"bge_scores_{len(mt)}x{KNEW}.npz")["scores"]
    per = {}
    for k in (25, 30, 40):
        vals = []
        for i, m in enumerate(mt):
            gold = set(m["gold"])
            o = np.argsort(-S[i, :k])
            vals.append(metrics_for_query([tops[i][j] for j in o], list(gold),
                                          {d: 1.0 for d in gold}, [10])["ndcg@10"])
        per[k] = np.array(vals)

    out = {"arm": args.arm}
    for k in (30, 40):
        m, ci = boot(per[k], per[25])
        out[f"K{k}_vs_K25"] = {"delta": m, "ci": ci, "sig": bool(ci[0] > 0 or ci[1] < 0)}
    (ROOT / "diagnosis_out" / args.arm / "k_ci.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
