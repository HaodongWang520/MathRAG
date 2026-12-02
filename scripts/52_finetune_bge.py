"""步骤 52：微调 BGE cross-encoder（bge-reranker-base）为 MSE 域领域精排模型。

训练集 = dev 查询 + 池内金标（正例）+ 池前 30 名非金标（难负例，每个查询 3 条）。
验证集 = dev 末 200 条查询（CE 分排池前 25，算 nDCG@10，取最优 epoch）。
输出：diagnosis_out/models/{tag}/{config.json,model.safetensors,tokenizer.*}

    python scripts/52_finetune_bge.py --limit 60 --epochs 1 --tag bge_ft_smoke   # smoke
    python scripts/52_finetune_bge.py --epochs 3                                  # full

GPU（RTX 4060）下瓶颈是分词，故先把全部训练对预先分好词，训练循环里只做前反向。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diagnosis_out" / "pylibs"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROC = ROOT / "data" / "processed" / "mse"
CACHE = ROOT / "diagnosis_out" / "cache"
MODEL_DIR = ROOT / "diagnosis_out" / "models"
BASE = "BAAI/bge-reranker-base"


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def ndcg10(ids: list[str], gold: set[str]) -> float:
    for i, d in enumerate(ids[:10]):
        if d in gold:
            return 1.0 / np.log2(i + 2)
    return 0.0


def build_pairs(meta, qtext, dtext, neg_per_q: int, rng: random.Random):
    pairs = []
    for m in meta:
        ids, gold = m["ids"], set(m["gold"])
        pos = [d for d in ids[:50] if d in gold]
        negs = [d for d in ids[:30] if d not in gold]
        if neg_per_q < len(negs):
            negs = rng.sample(negs, neg_per_q)
        for d in pos:
            pairs.append((qtext[m["qid"]], dtext.get(d, ""), 1))
        for d in negs:
            pairs.append((qtext[m["qid"]], dtext.get(d, ""), 0))
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--maxlen", type=int, default=384)
    ap.add_argument("--neg", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="bge_ft_mse")
    ap.add_argument("--amp", default="bf16", choices=["none", "bf16", "fp16"])
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device={device} torch={torch.__version__}")

    _, _, meta, _ = joblib.load(CACHE / "nw_dev_f26_minilm_g.joblib")
    if args.limit:
        meta = meta[: args.limit]
    n_val = 0 if args.limit else min(args.val, len(meta) // 10)
    train_meta, val_meta = (meta[:-n_val], meta[-n_val:]) if n_val else (meta, [])
    log(f"dev 查询 {len(meta)}，训练 {len(train_meta)}，验证 {len(val_meta)}")

    q = pd.read_parquet(PROC / "queries_dev.parquet", columns=["qid", "text"])
    qtext = dict(zip(q["qid"], q["text"]))
    ddocs = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id", "title", "text"])
    dtext = {d: (str(t or "") + "\n" + str(x or ""))[:1500]
             for d, t, x in zip(ddocs["doc_id"], ddocs["title"], ddocs["text"])}

    rng = random.Random(args.seed)
    pairs = build_pairs(train_meta, qtext, dtext, args.neg, rng)
    log(f"训练对 {len(pairs)}（正例 {sum(p[2] for p in pairs)}）")

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1).to(device)

    # 预分词：一次分完，训练循环只做前反向
    CH = 256
    keys = ("input_ids", "attention_mask", "token_type_ids")
    enc_all = {k: [] for k in keys}
    t0 = time.time()
    for st in range(0, len(pairs), CH):
        part = pairs[st: st + CH]
        e = tok([p[0] for p in part], [p[1] for p in part], padding="max_length",
                truncation=True, max_length=args.maxlen, return_tensors="pt")
        for k in keys:
            if k in e:
                enc_all[k].append(e[k].to(torch.int32))
            else:
                enc_all[k].append(torch.zeros_like(e["input_ids"], dtype=torch.int32))
    enc_cpu = {k: torch.cat(v) for k, v in enc_all.items()}
    labels = torch.tensor([p[2] for p in pairs], dtype=torch.float32)
    log(f"预分词完成 {len(pairs)} 对，{time.time()-t0:.0f}s")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    n_steps = max(1, (len(pairs) + args.bs - 1) // args.bs) * args.epochs
    warm = max(1, int(0.1 * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))
    best, history = -1.0, []

    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(pairs))
        t0, tot, nb = time.time(), 0.0, 0
        for st in range(0, len(pairs), args.bs):
            idx = perm[st: st + args.bs]
            enc = {k: v[idx].to(device) for k, v in enc_cpu.items()}
            lab = labels[idx].to(device)
            if args.amp != "none" and device == "cuda":
                dt = torch.bfloat16 if args.amp == "bf16" else torch.float16
                with torch.autocast(device_type="cuda", dtype=dt):
                    out = model(**enc).logits.view(-1).float()
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(out, lab)
            else:
                out = model(**enc).logits.view(-1)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(out, lab)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            tot += float(loss)
            nb += 1
            if nb % 20 == 0:
                el = time.time() - t0
                log(f"  ep{ep} {nb*args.bs}/{len(pairs)} loss={tot/nb:.4f} {el:.0f}s "
                    f"({nb*args.bs/el:.0f} 对/s)")
        el = time.time() - t0
        log(f"ep{ep} done {el:.0f}s loss={tot/max(1,nb):.4f} ({len(pairs)/el:.0f} 对/s)")

        if val_meta:
            model.eval()
            nd, r10 = [], []
            with torch.inference_mode():
                for st in range(0, len(val_meta), 4):
                    chunk = val_meta[st: st + 8]
                    qs, ds, meta_c = [], [], []
                    for m in chunk:
                        cand = m["ids"][:25]
                        qs += [qtext[m["qid"]]] * len(cand)
                        ds += [dtext.get(d, "") for d in cand]
                        meta_c.append((m, cand))
                    e = tok(qs, ds, padding=True, truncation=True, max_length=args.maxlen,
                            return_tensors="pt")
                    enc = {k: v.to(device) for k, v in e.items()}
                    if device == "cuda":
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            sc = model(**enc).logits.view(-1).float().cpu().numpy()
                    else:
                        sc = model(**enc).logits.view(-1).float().cpu().numpy()
                    off = 0
                    for m, cand in meta_c:
                        s = sc[off: off + len(cand)]
                        off += len(cand)
                        gold = set(m["gold"])
                        ids = [cand[i] for i in np.argsort(-s)]
                        nd.append(ndcg10(ids, gold))
                        r10.append(1.0 if gold & set(ids[:10]) else 0.0)
            v = float(np.mean(nd))
            history.append({"epoch": ep, "val_ndcg@10": round(v, 4),
                            "val_R@10": round(float(np.mean(r10)), 4), "train_sec": round(el, 1)})
            log(f"ep{ep} val: nDCG@10={v:.4f} R@10={np.mean(r10):.4f}")
            if v > best:
                best = v
                out_dir = MODEL_DIR / args.tag
                out_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(out_dir)
                tok.save_pretrained(out_dir)
                log(f"  保存最优 -> {out_dir}")

    if not val_meta:
        out_dir = MODEL_DIR / args.tag
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out_dir)
        tok.save_pretrained(out_dir)
        log(f"已保存（无验证）-> {out_dir}")

    json.dump({"base": BASE, "tag": args.tag, "epochs": args.epochs, "bs": args.bs,
               "lr": args.lr, "maxlen": args.maxlen, "neg_per_query": args.neg,
               "pairs": len(pairs), "train_queries": len(train_meta),
               "val_queries": len(val_meta), "device": device,
               "val_history": history, "best_val_ndcg@10": (round(best, 4) if best >= 0 else None)},
              open(MODEL_DIR / f"ft_{args.tag}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
