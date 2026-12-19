"""Fine-tune a bi-encoder (e.g. BAAI/bge-base-en-v1.5) for PPL report retrieval.

Loss: Multiple Negatives Ranking (in-batch softmax contrastive loss).
For a batch of B (query, positive) pairs, every other positive in the batch acts
as a negative. With hard negatives, each query also sees H extra wrong passages.

    sim[i, j] = scale * cos(q_i, p_j)        j over B positives (+ B*H hard negatives)
    loss      = CrossEntropy(sim, target = i) # the right passage is on the diagonal

Run on a GPU (Colab/Kaggle T4). Example:
  python -m pplret.train_biencoder --model BAAI/bge-base-en-v1.5 --out models/bge-ppl \
         --epochs 3 --lr 2e-5 --batch 32 --hard-negs 1
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from .config import PROCESSED, RESULTS, SEED
from .data import load_qa, load_split_chunks, qrels_from, read_jsonl
from .metrics import evaluate_run
from .retrievers import pool

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def encode(model, tok, texts, device, max_len, batch_size=64, pooling="cls"):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            b = tok(texts[i:i + batch_size], padding=True, truncation=True,
                    max_length=max_len, return_tensors="pt").to(device)
            h = model(**b).last_hidden_state
            out.append(F.normalize(pool(h, b["attention_mask"], pooling), dim=-1).cpu())
    return torch.cat(out)


def evaluate_dense(model, tok, split, device, max_len, prefix, pooling="cls") -> dict:
    qa = load_qa(split)
    chunks = load_split_chunks(split)
    ids = [c["chunk_id"] for c in chunks]
    d = encode(model, tok, [c["text"] for c in chunks], device, max_len, pooling=pooling)
    q = encode(model, tok, [prefix + x["question"] for x in qa], device, max_len, pooling=pooling)
    sims = q @ d.T
    top = sims.topk(min(100, len(ids)), dim=1).indices.tolist()
    run = {x["qid"]: [ids[j] for j in row] for x, row in zip(qa, top)}
    return evaluate_run(run, qrels_from(qa))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="BAAI/bge-base-en-v1.5")
    ap.add_argument("--out", default="models/bge-ppl")
    ap.add_argument("--pairs", default=str(PROCESSED / "train_pairs.jsonl"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--hard-negs", type=int, default=1, help="hard negatives per query (0 = in-batch only)")
    ap.add_argument("--scale", type=float, default=20.0, help="1 / temperature")
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--max-pairs", type=int, default=0, help="use only N pairs (smoke tests)")
    ap.add_argument("--pooling", default="cls", choices=["cls", "mean"])
    ap.add_argument("--prefix", default=QUERY_PREFIX)
    ap.add_argument("--eval-split", default="val")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args(argv)

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device}  model={args.model}  trainable params={n_params:,}")

    pairs = read_jsonl(Path(args.pairs))
    if args.max_pairs:
        pairs = pairs[:args.max_pairs]
    loader = DataLoader(pairs, batch_size=args.batch, shuffle=True, drop_last=True,
                        collate_fn=lambda b: b)
    steps = len(loader) * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * steps), steps)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def embed(texts):
        b = tok(texts, padding=True, truncation=True, max_length=args.max_len,
                return_tensors="pt").to(device)
        with torch.autocast(device_type="cuda", enabled=use_amp):
            h = model(**b).last_hidden_state
        return F.normalize(pool(h, b["attention_mask"], args.pooling).float(), dim=-1)

    run_name = args.run_name or Path(args.out).name
    log = {"args": vars(args), "params": n_params, "train_loss": [], "val": []}
    base = evaluate_dense(model, tok, args.eval_split, device, args.max_len, args.prefix, args.pooling)
    log["val"].append({"epoch": 0, **base})
    print(f"epoch 0 (before training)  {args.eval_split}: " +
          "  ".join(f"{k}={v:.3f}" for k, v in base.items()))
    best = base["MRR@10"]
    Path(args.out).mkdir(parents=True, exist_ok=True)

    step, t0 = 0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in loader:
            q = embed([args.prefix + x["query"] for x in batch])
            passages = [x["positive"] for x in batch]
            if args.hard_negs:
                passages += [n for x in batch for n in x["hard_negatives"][:args.hard_negs]]
            p = embed(passages)
            logits = args.scale * q @ p.T                 # (B, B + B*H)
            target = torch.arange(len(batch), device=device)
            loss = F.cross_entropy(logits, target)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            log["train_loss"].append({"step": step, "epoch": epoch, "loss": loss.item(),
                                      "lr": sched.get_last_lr()[0]})
            if step % args.log_every == 0:
                print(f"  step {step}/{steps}  loss={loss.item():.4f}  lr={sched.get_last_lr()[0]:.2e}")
        res = evaluate_dense(model, tok, args.eval_split, device, args.max_len, args.prefix, args.pooling)
        log["val"].append({"epoch": epoch, **res})
        print(f"epoch {epoch}  {args.eval_split}: " + "  ".join(f"{k}={v:.3f}" for k, v in res.items()))
        if res["MRR@10"] > best:            # keep the best epoch only (early-stopping style)
            best = res["MRR@10"]
            model.save_pretrained(args.out)
            tok.save_pretrained(args.out)
            print(f"  saved new best to {args.out}")
    if not any(Path(args.out).glob("*.safetensors")) and not any(Path(args.out).glob("*.bin")):
        model.save_pretrained(args.out)
        tok.save_pretrained(args.out)
    log["minutes"] = round((time.time() - t0) / 60, 2)
    log["best_val_mrr"] = best
    out = RESULTS / "train_logs" / f"{run_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(log, open(out, "w"), indent=1)
    print(f"log -> {out}   best {args.eval_split} MRR@10 = {best:.4f}")
    return log


if __name__ == "__main__":
    main()
