"""PetroLens demo: BM25 vs the PetroLens neural pipeline, side by side (Gradio).

Pipeline on the right, as in the report:
  BM25 + bge-base dense retriever -> reciprocal rank fusion -> MiniLM cross-encoder rerank

Runs locally from the repo (python app.py) or as a Hugging Face Space. On the Space the
repo's code (src/pplret) and processed data are downloaded from GitHub. Fine-tuning and the
test evaluation run the repo's own training/evaluation code (pplret.train_biencoder,
pplret.train_reranker, pplret.evaluate) through the hidden `lab` API endpoint; the trained
models land in models/ and the search box uses them automatically once they exist.
"""
import json
import os
import re
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path

import gradio as gr
import numpy as np

try:  # ZeroGPU on Hugging Face; a no-op decorator everywhere else
    import spaces

    def GPU(duration):
        return spaces.GPU(duration=duration)
except Exception:  # noqa: BLE001
    def GPU(duration):
        return lambda f: f

ROOT = Path(__file__).resolve().parent
RAW = "https://raw.githubusercontent.com/Midnight-W4lker/Petro-Lens/main/"
REPO_FILES = [
    "data/processed/chunks.jsonl", "data/processed/train_pairs.jsonl",
    "data/qa/test.jsonl", "data/qa/val.jsonl",
    *[f"src/pplret/{m}.py" for m in ("__init__", "config", "data", "metrics", "retrievers", "evaluate",
                                     "train_biencoder", "train_reranker")],
]
for rel in REPO_FILES:  # fetch anything missing (on the Space; a local clone already has them)
    p = ROOT / rel
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(RAW + rel, p)
sys.path.insert(0, str(ROOT / "src"))

from pplret.config import RESULTS  # noqa: E402
from pplret.data import read_jsonl  # noqa: E402
from pplret.retrievers import BM25Retriever, rrf_fuse, tokenize  # noqa: E402

BASE_BI = "BAAI/bge-base-en-v1.5"
BASE_CE = "cross-encoder/ms-marco-MiniLM-L-6-v2"
READER = "deepset/roberta-base-squad2"   # extractive QA: reads the top passages and pulls out the answer span
FT_BI, FT_CE = ROOT / "models" / "bge-ppl", ROOT / "models" / "reranker-ppl"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
YEARS = [2022, 2023, 2024, 2025]

CHUNKS = read_jsonl(ROOT / "data/processed/chunks.jsonl")
QUESTIONS = read_jsonl(ROOT / "data/qa/test.jsonl") + read_jsonl(ROOT / "data/qa/val.jsonl")
ID2I = {c["chunk_id"]: i for i, c in enumerate(CHUNKS)}
YEAR_ARR = np.array([c["year"] for c in CHUNKS])
Q_LABELS = [f"[FY{q['year']}] {q['question']}" for q in QUESTIONS]
Q_BY_LABEL = dict(zip(Q_LABELS, QUESTIONS))
BM25 = BM25Retriever([c["chunk_id"] for c in CHUNKS], [c["text"] for c in CHUNKS])


def has_weights(p):
    return p.is_dir() and (any(p.glob("*.safetensors")) or any(p.glob("*.bin")))


def current_models(use_ft=True):
    bi = str(FT_BI) if use_ft and has_weights(FT_BI) else BASE_BI
    ce = str(FT_CE) if use_ft and has_weights(FT_CE) else BASE_CE
    return bi, ce


# ---------------- neural models (CPU for single queries) ----------------
_CACHE, _lock = {}, threading.Lock()


def load(name, kind):
    key = (name, kind, os.path.getmtime(name) if os.path.isdir(name) else 0)
    with _lock:
        if key not in _CACHE:
            import torch  # noqa: F401
            from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(name)
            cls = AutoModel if kind == "bi" else AutoModelForSequenceClassification
            _CACHE[key] = (tok, cls.from_pretrained(name).eval())
    return _CACHE[key]


def encode(name, texts, device="cpu", batch=64):
    import torch
    tok, model = load(name, "bi")
    model.to(device)
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            b = tok(texts[i:i + batch], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            h = model(**b).last_hidden_state[:, 0]          # CLS pooling, as in training
            out.append(torch.nn.functional.normalize(h, dim=-1).float().cpu().numpy())
    model.to("cpu")
    return np.vstack(out)


def _encode_dev(name, texts):
    import torch
    return encode(name, texts, "cuda" if torch.cuda.is_available() else "cpu")


encode_gpu = GPU(60)(_encode_dev)


def emb_path(name):
    tag = re.sub(r"[^A-Za-z0-9_.-]", "_", name if not os.path.isdir(name) else f"{Path(name).name}_{int(os.path.getmtime(name))}")
    return ROOT / ".cache" / f"{tag}.npy"


def corpus_embeddings(name):
    """Embeddings of all 3,120 chunks for model `name`: shipped file -> disk cache -> computed once."""
    p = emb_path(name)
    shipped = p.with_suffix(".npy.b64")         # committed to the Space as text (HF rejects plain binary files)
    if not p.exists() and shipped.exists():
        import base64
        p.write_bytes(base64.b64decode(shipped.read_text()))
    if p.exists():
        return np.load(p).astype(np.float32)
    texts = [c["text"] for c in CHUNKS]
    t = time.time()
    try:
        emb = encode_gpu(name, texts)
        how = "GPU"
    except Exception as e:  # noqa: BLE001  (no GPU quota, or not on ZeroGPU)
        print("GPU encode failed, using CPU:", type(e).__name__, e, flush=True)
        emb = encode(name, texts)
        how = "CPU"
    print(f"embedded {len(texts)} chunks with {name} on {how} in {time.time() - t:.0f}s", flush=True)
    p.parent.mkdir(exist_ok=True)
    np.save(p, emb.astype(np.float16))
    return emb


def rerank_scores(name, query, texts):
    import torch
    tok, model = load(name, "ce")
    with torch.no_grad():
        b = tok([query] * len(texts), texts, padding=True, truncation=True, max_length=384, return_tensors="pt")
        logits = model(**b).logits
    return logits[:, 0].numpy() if logits.shape[-1] == 1 else logits.softmax(-1)[:, 1].numpy()


_QA = {}


def reader():
    with _lock:
        if "qa" not in _QA:
            from transformers import AutoModelForQuestionAnswering, AutoTokenizer
            _QA["qa"] = (AutoTokenizer.from_pretrained(READER), AutoModelForQuestionAnswering.from_pretrained(READER).eval())
    return _QA["qa"]


QUANT = re.compile(r"\b(how (much|many|long|big|large)|what (was|is|were|are) the (amount|value|total|number|rate|ratio|percentage|price|cost|revenue|profit|production|sales|dividend|eps|earnings)|"
                   r"amount|total|number of|percentage|ratio|revenue|profit|sales|production|dividend|eps|earnings|capex|expenditure|cost|price|rs\b|pkr|billion|million)",
                   re.I)
HAS_NUM = re.compile(r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|twenty|thirty|forty|fifty|hundred|thousand|million|billion|half|double|twice)\b", re.I)


CHART = re.compile(r"([A-Z][A-Z0-9 &/\-\.,']{3,60}?)\s*\(([^)]{1,25})\)\s*((?:20\d\d-\d\d\s+){4,6})((?:\(?-?\d[\d,\.]*\)?%?\s+){4,6})")
STOPQ = {"what", "was", "the", "how", "much", "many", "did", "ppl", "make", "made", "overall", "in", "of", "for", "is", "a", "total"}


def _chart_facts():
    """Year-by-year charts in the reports (e.g. 'PROFIT AFTER TAX (Rs. BILLION) 2019-20 ... 2024-25 50 ... 92'),
    parsed once into label -> {year: value}."""
    facts = []
    for c in CHUNKS:
        for m in CHART.finditer(c["text"] + " "):
            words = [w for w in m.group(1).split() if w.isalpha()]
            label = " ".join(words[-3:])
            years, vals = m.group(3).split(), m.group(4).split()
            if label and len(years) == len(vals) and not re.search(r"MILLION|BILLION|\bRS\b|OTHERS", label):
                facts.append({"label": label, "unit": m.group(2).strip(), "series": dict(zip(years, vals)), "chunk": c})
    return facts


FACTS = _chart_facts()


def chart_answer(query, years):
    q = set(re.findall(r"[a-z]+", query.lower())) - STOPQ
    best = None
    for f in FACTS:
        lw = set(f["label"].lower().split())
        hit = len(q & lw)
        if hit and f["chunk"]["year"] in years and (best is None or hit > best[0]):
            best = (hit, f)
    if not best:
        return None
    f = best[1]
    m = re.search(r"(20\d\d)", query)
    ys = list(f["series"])
    year = next((y for y in ys if m and y.endswith(m.group(1)[2:])), ys[-1])
    val, unit = f["series"][year], f["unit"]
    unit_txt = unit.lower().replace("rs.", "Rs").replace("rs ", "Rs ")
    series = " · ".join(f"{y}: {v}" for y, v in f["series"].items())
    c = f["chunk"]
    return (f"#### 💬 Answer: {val} ({unit_txt}) in {year}\n\n"
            f"> {f['label'].title()} ({unit}), year by year: {series}\n\n"
            f"<small>Source: PPL Annual Report FY{c['year']}, page {c['page']} · read from the report's year-by-year chart</small>")


def spans(question, context, max_len=40, k=20):
    """Candidate answer spans in one passage, best first: (score_vs_no_answer, start_char, end_char)."""
    import torch
    tok, model = reader()
    enc = tok(question, context, truncation="only_second", max_length=384, return_offsets_mapping=True,
              return_tensors="pt")
    offsets = enc.pop("offset_mapping")[0].tolist()
    seq = enc.sequence_ids(0)
    with torch.no_grad():
        out = model(**enc)
    st, en = out.start_logits[0], out.end_logits[0]
    ctx = [i for i, sid in enumerate(seq) if sid == 1]
    if not ctx:
        return []
    null = (st[0] + en[0]).item()
    top_s = sorted(ctx, key=lambda i: -st[i].item())[:k]
    top_e = sorted(ctx, key=lambda i: -en[i].item())[:k]
    cands = []
    for i in top_s:
        for j in top_e:
            if i <= j < i + max_len:
                a, b = offsets[i][0], offsets[j][1]
                cands.append((float(torch.sigmoid(st[i] + en[j] - null)), a, b))
    cands.sort(key=lambda c: -c[0])
    return cands


def extract(question, context, max_len=40):
    c = spans(question, context, max_len)
    if not c:
        return {"answer": "", "score": 0.0, "start": 0, "end": 0}
    sc, a, b = c[0]
    return {"answer": context[a:b], "score": sc, "start": a, "end": b}


def read_answer(query, idx):
    """Reader over the top 5 retrieved passages. For quantitative questions (how much / how many /
    profit / revenue ...), prefer the most confident span that contains a figure."""
    quant = bool(QUANT.search(query))
    pool = []
    for rank, i in enumerate(idx[:5], 1):
        c = CHUNKS[i]
        for sc, a, b in spans(query, c["text"])[:15]:
            pool.append({"score": sc * (1.0 - 0.04 * (rank - 1)), "raw": sc, "start": a, "end": b, "rank": rank, "chunk": c,
                         "answer": c["text"][a:b].strip()})
    if not pool:
        return "#### 💬 Answer\n\nNo confident answer in the top passages; read the passages below."
    pool.sort(key=lambda x: -x["score"])
    best = pool[0]
    if quant:
        many = bool(re.search(r"\bhow many\b", query, re.I))
        unit = re.compile(r"\b(rs|pkr|usd|us\$|billion|million|%|percent|bbl|mmscfd|boe|tonnes)\b|%", re.I)
        numeric = [x for x in pool if x["raw"] >= 0.02 and len(x["answer"].split()) <= 10
                   and (HAS_NUM.search(x["answer"]) if many else re.search(r"\d", x["answer"]))]
        numeric.sort(key=lambda x: -(x["score"] + (0.15 if unit.search(x["answer"]) else 0)))
        if numeric:
            best = numeric[0]
    if best["raw"] < 0.02 or not best["answer"]:
        return "#### 💬 Answer\n\nNo confident answer in the top passages; read the passages below."
    c, t = best["chunk"], best["chunk"]["text"]
    s0, e0 = best["start"], best["end"]
    left = max(t.rfind(". ", 0, s0), t.rfind(" | ", 0, s0))
    a = left + 2 if left >= 0 else 0
    a = max(a, s0 - 220)
    b = t.find(". ", e0)
    b = min(b + 1 if b > 0 else len(t), e0 + 220)
    sentence = (("…" if a > 0 else "") + t[a:s0] + f"**{t[s0:e0]}**" + t[e0:b] + ("…" if b < len(t) else "")).strip()
    others = []
    if quant:
        for x in pool:
            if x is best or not re.search(r"\d", x["answer"]) or x["raw"] < 0.02 or len(x["answer"].split()) > 10:
                continue
            tag = f"{x['answer']} (FY{x['chunk']['year']} p.{x['chunk']['page']})"
            if x["answer"] != best["answer"] and tag not in others:
                others.append(tag)
            if len(others) == 3:
                break
    more = ("\n\n<small>Other figures found: " + " · ".join(others) + "</small>") if others else ""
    return (f"#### 💬 Answer: {best['answer']}\n\n> {sentence}\n\n"
            f"<small>Source: PPL Annual Report FY{c['year']}, page {c['page']} · passage #{best['rank']} · "
            f"reader confidence {best['raw']:.2f} ({READER.split('/')[-1]})</small>{more}")


def _warm():
    try:
        bi, ce = current_models()
        load(bi, "bi"), load(ce, "ce"), reader()
    except Exception as e:  # noqa: BLE001
        print("warm-up skipped:", e)


threading.Thread(target=_warm, daemon=True).start()


def _auto_finetune():
    """After a restart the Space disk is empty, so re-run the same short fine-tuning (about 3 minutes on CPU)
    and build the fine-tuned corpus embeddings. Until it finishes, searches use the pre-trained models."""
    time.sleep(20)
    try:
        if not has_weights(FT_BI):
            print("auto fine-tune: bi-encoder", flush=True)
            print(lab("bi 2e-5 1 1 320 128")[:300], flush=True)
        if not has_weights(FT_CE):
            print("auto fine-tune: reranker", flush=True)
            print(lab("ce 2e-5 1 200 256")[:300], flush=True)
        if has_weights(FT_BI):
            corpus_embeddings(str(FT_BI))
            print("auto fine-tune: done, fine-tuned models active", flush=True)
    except Exception as e:  # noqa: BLE001
        print("auto fine-tune failed:", e, flush=True)


if os.environ.get("SPACE_ID") and os.environ.get("PETROLENS_AUTOTRAIN", "1") == "1":
    threading.Thread(target=_auto_finetune, daemon=True).start()


# ---------------- search ----------------
def render(idx, scores, label, query, gold):
    terms = {w for w in tokenize(query) if len(w) > 3}
    lines = []
    if gold:
        hit = next((r for r, i in enumerate(idx, 1) if CHUNKS[i]["chunk_id"] in gold), None)
        lines.append(f"### ✅ Correct passage at rank {hit}" if hit else "### ❌ Correct passage not in the top results")
    for r, (i, s) in enumerate(zip(idx, scores), 1):
        c = CHUNKS[i]
        mark = " ✅" if c["chunk_id"] in gold else ""
        text = c["text"][:700] + ("…" if len(c["text"]) > 700 else "")
        for w in terms:
            text = re.sub(rf"\b({re.escape(w)})\b", r"**\1**", text, flags=re.I)
        lines.append(f"**#{r}{mark}** · FY{c['year']} · page {c['page']} · {label} `{s:.3f}`\n\n> {text}\n")
    return "\n".join(lines)


def search(query, picked, years, use_fusion, use_rerank, top_k, use_ft=True):
    query = (query or "").strip()
    gold, expected = set(), ""
    q = Q_BY_LABEL.get(picked)
    if q and query == q["question"]:
        gold, expected = set(q["relevant"]), "**Expected answer:** " + q["answers"][0]
    if not query:
        return "", "", "Type a question or pick a labelled one.", ""
    allowed = np.isin(YEAR_ARR, [int(y) for y in (years or YEARS)])
    top_k = int(top_k)

    s = BM25.scores(query)
    s[~allowed] = -np.inf
    bm_rank = np.argsort(-s)
    left = "#### BM25 · keyword baseline\n\n" + render(bm_rank[:top_k], s[bm_rank[:top_k]], "BM25", query, gold)

    bi, ce = current_models(use_ft)
    tag = lambda n: ("fine-tuned " + Path(n).name) if os.path.isdir(n) else n.split("/")[-1]  # noqa: E731
    try:
        t = time.time()
        emb = corpus_embeddings(bi)
        qv = encode(bi, [QUERY_PREFIX + query])[0]
        sims = emb @ qv
        sims[~allowed] = -np.inf
        dense_rank = np.argsort(-sims)
        if use_fusion:
            ids = rrf_fuse([[[CHUNKS[i]["chunk_id"] for i in bm_rank[:100]]],
                            [[CHUNKS[i]["chunk_id"] for i in dense_rank[:100]]]], k=100)[0]
            cand = np.array([ID2I[d] for d in ids])
        else:
            cand = dense_rank[:100]
        if use_rerank:
            head = cand[:20]
            sc = rerank_scores(ce, query, [CHUNKS[i]["text"] for i in head])
            order = np.argsort(-sc)[:top_k]
            idx, scores, label = head[order], sc[order], "rerank"
        else:
            idx, scores, label = cand[:top_k], sims[cand[:top_k]], "cosine"
        how = ("BM25 + dense fused (RRF)" if use_fusion else "dense only") + (", top 20 reranked" if use_rerank else "")
        try:
            chart = chart_answer(query, [int(y) for y in (years or YEARS)]) if QUANT.search(query) else None
            answer = chart or read_answer(query, idx)
        except Exception as e:  # noqa: BLE001
            answer = f"#### 💬 Answer\n\nThe answer reader could not run ({type(e).__name__}: {e})."
        right = (f"#### PetroLens · neural\n\n<small>{how} · {time.time() - t:.1f}s · {tag(bi)}"
                 f"{' + ' + tag(ce) if use_rerank else ''}</small>\n\n" + render(idx, scores, label, query, gold))
    except Exception as e:  # noqa: BLE001
        right = f"#### PetroLens · neural\n\nThe neural models could not load ({type(e).__name__}: {e})."
        answer = ""
    return answer, expected, left, right


def pick(label):
    q = Q_BY_LABEL.get(label)
    return q["question"] if q else gr.update()


# ---------------- experiments (hidden `lab` API) ----------------
def _test_table():
    """Final FY2025 test evaluation with the repo's own harness (same as scripts/04_run_baselines.py)."""
    from pplret.evaluate import by_type, corpus_for, load_split, score
    from pplret.retrievers import CrossEncoderReranker, DenseRetriever
    qa = load_split("test")
    ids, texts, _ = corpus_for("test")
    queries = [q["question"] for q in qa]
    runs = {"BM25": BM25Retriever(ids, texts).search(queries)}
    zs = DenseRetriever(BASE_BI, ids, texts).search(queries)
    runs["bge-base, as is"] = zs
    runs["RRF(BM25 + bge as is) -> MiniLM as is"] = CrossEncoderReranker(BASE_CE, dict(zip(ids, texts))).rerank(
        queries, rrf_fuse([runs["BM25"], zs]), top_n=20)
    if has_weights(FT_BI):
        ft = DenseRetriever(str(FT_BI), ids, texts).search(queries)
        runs["bge-base, fine-tuned"] = ft
        runs["RRF(BM25 + bge fine-tuned)"] = rrf_fuse([runs["BM25"], ft])
        abl = ROOT / "models" / "bge-ppl-hn0"
        if has_weights(abl):
            runs["bge fine-tuned, no hard negatives"] = DenseRetriever(str(abl), ids, texts).search(queries)
        if has_weights(FT_CE):
            runs["RRF(BM25 + bge fine-tuned) -> MiniLM fine-tuned"] = CrossEncoderReranker(
                str(FT_CE), dict(zip(ids, texts))).rerank(queries, runs["RRF(BM25 + bge fine-tuned)"], top_n=20)
    rows, types = [], {}
    for name, ranked in runs.items():
        row, run = score(name, ranked, qa)
        rows.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
        types[name] = by_type(run, qa)["MRR@10"].round(3).to_dict()
    return {"split": "test FY2025", "n_questions": len(qa), "n_chunks": len(ids), "rows": rows, "mrr_by_type": types}


def _summ(log):
    return {"val_by_epoch": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()} for e in log["val"]],
            "best_val_mrr": round(log["best_val_mrr"], 4), "minutes": log["minutes"], "params": log["params"],
            "steps": len(log["train_loss"]), "final_loss": round(log["train_loss"][-1]["loss"], 4) if log["train_loss"] else None}


def _bi_run(lr, epochs, hard_negs, out, max_pairs=0, max_len=256):
    from pplret import train_biencoder
    return train_biencoder.main(["--model", BASE_BI, "--out", str(out), "--epochs", str(epochs), "--lr", str(lr),
                                 "--hard-negs", str(hard_negs), "--batch", "32", "--max-len", str(max_len),
                                 "--max-pairs", str(max_pairs), "--run-name", Path(out).name, "--log-every", "2"])


def _ce_run(lr, epochs, max_pairs=0, max_len=384):
    from pplret import train_reranker
    return train_reranker.main(["--model", BASE_CE, "--out", str(FT_CE), "--epochs", str(epochs), "--lr", str(lr),
                                "--negs", "3", "--batch", "16", "--max-len", str(max_len), "--max-pairs", str(max_pairs),
                                "--run-name", "reranker-ppl", "--log-every", "10"])


_GPU_FN = {"bi": GPU(240)(_bi_run), "ce": GPU(240)(_ce_run), "test": GPU(180)(_test_table)}
_CPU_FN = {"bi": _bi_run, "ce": _ce_run, "test": _test_table}


def gpu_then_cpu(key, *args):
    """Try the free ZeroGPU first; when there is no GPU or the quota is used up, run the same code on CPU."""
    try:
        return _GPU_FN[key](*args)
    except Exception as e:  # noqa: BLE001
        print(f"{key}: GPU unavailable ({type(e).__name__}: {str(e)[:120]}); running on CPU", flush=True)
        import torch
        real = torch.cuda.is_available
        torch.cuda.is_available = lambda: False   # ZeroGPU reports CUDA outside a GPU call; force the CPU path
        try:
            return _CPU_FN[key](*args)
        finally:
            torch.cuda.is_available = real


def _bi(lr, epochs, hard_negs, out, max_pairs=0, max_len=256):
    return gpu_then_cpu("bi", lr, epochs, hard_negs, out, max_pairs, max_len)


def _ce(lr, epochs, max_pairs=0, max_len=384):
    return gpu_then_cpu("ce", lr, epochs, max_pairs, max_len)


def _test():
    return gpu_then_cpu("test")


def lab(cmd):
    """cmd: 'bi LR EPOCHS HARD_NEGS [MAX_PAIRS MAX_LEN]', 'ce LR EPOCHS [MAX_PAIRS MAX_LEN]', 'test', 'status'."""
    try:
        parts = (cmd or "status").split()
        if parts[0] == "bi":
            lr, ep, hn = float(parts[1]), int(parts[2]), int(parts[3])
            mp, ml = (int(parts[4]), int(parts[5])) if len(parts) > 5 else (0, 256)
            res = _summ(_bi(lr, ep, hn, FT_BI, mp, ml))
        elif parts[0] == "bi_hn0":
            res = _summ(_bi(float(parts[1]), int(parts[2]), 0, ROOT / "models" / "bge-ppl-hn0"))
        elif parts[0] == "ce":
            mp, ml = (int(parts[3]), int(parts[4])) if len(parts) > 4 else (0, 384)
            res = _summ(_ce(float(parts[1]), int(parts[2]), mp, ml))
        elif parts[0] == "embed":          # build (or load) the corpus embeddings and return them for shipping
            import base64
            bi, _ = current_models(parts[1:2] != ["base"])
            emb = corpus_embeddings(bi).astype(np.float16)
            p = emb_path(bi)
            res = {"file": f".cache/{p.name}", "shape": list(emb.shape), "b64": base64.b64encode(p.read_bytes()).decode()}
        elif parts[0] == "test":
            res = _test()
            (RESULTS / "final_test.json").parent.mkdir(parents=True, exist_ok=True)
            json.dump(res, open(RESULTS / "final_test.json", "w"), indent=1)
        else:
            res = {"fine_tuned_bi": has_weights(FT_BI), "fine_tuned_ce": has_weights(FT_CE),
                   "logs": sorted(p.name for p in (RESULTS / "train_logs").glob("*.json")) if (RESULTS / "train_logs").exists() else []}
        return json.dumps({"cmd": cmd, "ok": True, "result": res})
    except Exception as e:  # noqa: BLE001
        return json.dumps({"cmd": cmd, "ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]})


# ---------------- UI ----------------
CSS = """
.gradio-container {max-width: 1400px !important}
#hero {background: linear-gradient(120deg,#061A24,#0B2B3A 60%,#123F52); border-radius: 16px; padding: 22px 28px; color: #fff}
#hero h1 {color:#fff; margin:0; font-size:2.2em} #hero p {color:#CFE3E8; margin:4px 0 0}
#hero .chip {display:inline-block; background:#1B7F8C; color:#fff; border-radius:999px; padding:2px 12px; margin:10px 6px 0 0; font-size:.85em}
#hero .chip.a {background:#F2A33A; color:#0B2B3A}
#answer {background:#0B2B3A !important; border:2px solid #F2A33A; border-radius:12px; padding:8px 18px}
#answer, #answer * {color:#F4F7F8 !important}
#answer h4, #answer strong {color:#F2A33A !important}
#answer blockquote {border-left:3px solid #F2A33A !important; background:transparent !important}
#answer small {color:#BFCAD6 !important}
"""

HERO = """<div id="hero"><h1>PetroLens</h1>
<p>Domain-adapted neural search over Pakistan Petroleum Limited annual reports (FY2022–FY2025) · MGT488 Advanced Deep Learning, COMSATS</p>
<span class="chip">BM25</span><span class="chip">bge-base bi-encoder</span><span class="chip">RRF fusion</span><span class="chip a">MiniLM cross-encoder</span><span class="chip">RoBERTa answer reader</span>
<p style="margin-top:10px;font-size:.85em">3,120 chunks · 200 words, 40 overlap · 166 labelled questions · Muhammad Ali Abid · Zakariya Adil · Zaryab Noor</p></div>"""

THEME = gr.themes.Soft(primary_hue="teal", secondary_hue="amber")
GR6 = int(gr.__version__.split(".")[0]) >= 6
STYLE = dict(css=CSS, theme=THEME)

with gr.Blocks(title="PetroLens", **({} if GR6 else STYLE)) as demo:
    gr.HTML(HERO)
    with gr.Row():
        with gr.Column(scale=3):
            picked = gr.Dropdown(Q_LABELS, label="Pick a labelled question (the correct passage is known)", value=None)
            query = gr.Textbox(label="…or ask your own question", placeholder="e.g. How much did PPL earn after tax in FY2025?", lines=1)
        with gr.Column(scale=1):
            years = gr.CheckboxGroup([str(y) for y in YEARS], value=["2025"], label="Report years")
            use_ft = gr.Checkbox(True, label="Use fine-tuned models (when trained)")
            use_fusion = gr.Checkbox(True, label="Fuse with BM25 (RRF)")
            use_rerank = gr.Checkbox(True, label="Cross-encoder rerank")
            top_k = gr.Slider(3, 10, value=5, step=1, label="Results shown")
    btn = gr.Button("Search", variant="primary")
    answer = gr.Markdown(elem_id="answer")
    expected = gr.Markdown()
    with gr.Row(equal_height=False):
        left = gr.Markdown()
        right = gr.Markdown()
    gr.Markdown("<small>The first neural search embeds all 3,120 chunks once; after that searches are instant. "
                "Code and data: github.com/Midnight-W4lker/Petro-Lens</small>")

    inputs = [query, picked, years, use_fusion, use_rerank, top_k, use_ft]
    picked.change(pick, picked, query).then(search, inputs, [answer, expected, left, right])
    btn.click(search, inputs, [answer, expected, left, right], api_name="search")
    query.submit(search, inputs, [answer, expected, left, right])

    lab_in, lab_out = gr.Textbox(visible=False), gr.Textbox(visible=False)
    gr.Button(visible=False).click(lab, lab_in, lab_out, api_name="lab")

if __name__ == "__main__":
    demo.launch(**(STYLE if GR6 else {}))
