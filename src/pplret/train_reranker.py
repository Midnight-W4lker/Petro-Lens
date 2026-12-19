"""Fine-tune a cross-encoder reranker (e.g. cross-encoder/ms-marco-MiniLM-L-6-v2).

A cross-encoder reads the query and passage together and outputs one relevance
logit. Training data: (query, positive) labelled 1 and (query, hard negative)
labelled 0, with binary cross-entropy loss.

Evaluation: rerank the BM25 top-N on the validation split and report MRR@10.

Example (GPU):
  python -m pplret.train_reranker --model cross-encoder/ms-marco-MiniLM-L-6-v2 \
         --out models/reranker-ppl --epochs 2 --lr 2e-5 --batch 16
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from .config import PROCESSED, RESULTS, SEED
from .data import load_qa, load_split_chunks, qrels_from, read_jsonl
from .metrics import evaluate_run
from .retrievers import BM25Retriever


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_examples(pairs, n_neg):
    ex = []
    for p in pairs:
        ex.append((p["query"], p["positive"], 1.0))
        for n in p["hard_negatives"][:n_neg]:
            ex.append((p["query"], n, 0.0))
    random.shuffle(ex)
    return ex


@torch.no_grad()
def rerank_eval(model, tok, split, device, max_len, top_n=20) -> dict:
    model.eval()
    qa = load_qa(split)
    chunks = load_split_chunks(split)
    ids = [c["chunk_id"] for c in chunks]
    id2text = {c["chunk_id"]: c["text"] for c in chunks}
    first = BM25Retriever(ids, [c["text"] for c in chunks]).search([q["question"] for q in qa], k=100)
    run = {}
    for q, ranked in zip(qa, first):
        head = ranked[:top_n]
        b = tok([q["question"]] * len(head), [id2text[c] for c in head], padding=True,
                truncation=True, max_length=max_len, return_tensors="pt").to(device)
        s = model(**b).logits[:, 0].float().cpu().numpy()
        run[q["qid"]] = [head[i] for i in np.argsort(-s)] + ranked[top_n:]
    return evaluate_run(run, qrels_from(qa))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--out", default="models/reranker-ppl")
    ap.add_argument("--pairs", default=str(PROCESSED / "train_pairs.jsonl"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--negs", type=int, default=3, help="hard negatives per query")
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--top-n", type=int, default=20)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--eval-split", default="val")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args(argv)

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device}  model={args.model}  params={n_params:,}")

    pairs = read_jsonl(Path(args.pairs))
    if args.max_pairs:
        pairs = pairs[:args.max_pairs]
    examples = build_examples(pairs, args.negs)
    loader = DataLoader(examples, batch_size=args.batch, shuffle=True, collate_fn=lambda b: b)
    steps = len(loader) * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * steps), steps)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    run_name = args.run_name or Path(args.out).name
    log = {"args": vars(args), "params": n_params, "train_loss": [], "val": []}
    base = rerank_eval(model, tok, args.eval_split, device, args.max_len, args.top_n)
    log["val"].append({"epoch": 0, **base})
    print("epoch 0 (before training): " + "  ".join(f"{k}={v:.3f}" for k, v in base.items()))
    best = base["MRR@10"]
    Path(args.out).mkdir(parents=True, exist_ok=True)

    step, t0 = 0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in loader:
            q, p, y = zip(*batch)
            b = tok(list(q), list(p), padding=True, truncation=True, max_length=args.max_len,
                    return_tensors="pt").to(device)
            logits = model(**b).logits[:, 0]
            loss = loss_fn(logits, torch.tensor(y, device=device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            log["train_loss"].append({"step": step, "epoch": epoch, "loss": loss.item()})
            if step % args.log_every == 0:
                print(f"  step {step}/{steps}  loss={loss.item():.4f}")
        res = rerank_eval(model, tok, args.eval_split, device, args.max_len, args.top_n)
        log["val"].append({"epoch": epoch, **res})
        print(f"epoch {epoch}: " + "  ".join(f"{k}={v:.3f}" for k, v in res.items()))
        if res["MRR@10"] > best:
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
    print(f"log -> {out}   best MRR@10 = {best:.4f}")
    return log


if __name__ == "__main__":
    main()
