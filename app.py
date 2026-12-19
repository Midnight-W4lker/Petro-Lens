"""PetroLens demo: BM25 vs the PetroLens neural pipeline, side by side (Gradio).

Pipeline on the right, as in the report:
  BM25 + bge-base dense retriever -> reciprocal rank fusion -> MiniLM cross-encoder rerank

Runs locally from the repo (python app.py) or as a Hugging Face Space. On the Space,
the corpus and labelled questions are downloaded from the GitHub repo.
Fine-tuned checkpoints: set PETROLENS_BI / PETROLENS_CE to a local folder or Hub id.
"""
import json
import os
import re
import threading
import time
import urllib.request
from pathlib import Path

import gradio as gr
import numpy as np
from rank_bm25 import BM25Okapi

try:  # ZeroGPU on Hugging Face; a no-op decorator everywhere else
    import spaces
    GPU = spaces.GPU(duration=120)
except Exception:  # noqa: BLE001
    spaces = None
    GPU = lambda f: f  # noqa: E731

ROOT = Path(__file__).resolve().parent
RAW = "https://raw.githubusercontent.com/Midnight-W4lker/Petro-Lens/main/"
BI = os.environ.get("PETROLENS_BI", "BAAI/bge-base-en-v1.5")
CE = os.environ.get("PETROLENS_CE", "cross-encoder/ms-marco-MiniLM-L-6-v2")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
YEARS = [2022, 2023, 2024, 2025]


# ---------------- data ----------------
def local_or_download(rel):
    p = ROOT / rel
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(RAW + rel, p)
    return p


def read_jsonl(rel):
    with open(local_or_download(rel), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


CHUNKS = read_jsonl("data/processed/chunks.jsonl")
QUESTIONS = read_jsonl("data/qa/test.jsonl") + read_jsonl("data/qa/val.jsonl")
ID2I = {c["chunk_id"]: i for i, c in enumerate(CHUNKS)}
YEAR_ARR = np.array([c["year"] for c in CHUNKS])
Q_LABELS = [f"[FY{q['year']}] {q['question']}" for q in QUESTIONS]
Q_BY_LABEL = dict(zip(Q_LABELS, QUESTIONS))

# same tokenizer as src/pplret/retrievers.py
_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
STOP = set("""a an the of and or to in on for by with at from as is are was were be been being this that these those it its
into than then which who whom what when where why how our your their his her we you they he she i me my us them do does did
has have had not no during year years company""".split())


def tokenize(t):
    return [w for w in _TOKEN.findall(t.lower()) if w not in STOP]


BM25 = BM25Okapi([tokenize(c["text"]) for c in CHUNKS], k1=1.5, b=0.75)


def rrf(runs, c=60, k=100):
    score = {}
    for ranked in runs:
        for r, d in enumerate(ranked):
            score[d] = score.get(d, 0.0) + 1.0 / (c + r + 1)
    return [d for d, _ in sorted(score.items(), key=lambda x: -x[1])[:k]]


# ---------------- neural models ----------------
_M = {}
_lock = threading.Lock()


def models():
    with _lock:
        if not _M:
            import torch
            from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
            _M["torch"] = torch
            _M["bi_tok"] = AutoTokenizer.from_pretrained(BI)
            _M["bi"] = AutoModel.from_pretrained(BI).eval()
            _M["ce_tok"] = AutoTokenizer.from_pretrained(CE)
            _M["ce"] = AutoModelForSequenceClassification.from_pretrained(CE).eval()
    return _M


def _encode(texts, device="cpu", batch=64):
    m = models()
    torch, tok, model = m["torch"], m["bi_tok"], m["bi"].to(device)
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            b = tok(texts[i:i + batch], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            h = model(**b).last_hidden_state[:, 0]          # CLS pooling, as in training
            out.append(torch.nn.functional.normalize(h, dim=-1).float().cpu().numpy())
    model.to("cpu")
    return np.vstack(out)


@GPU
def encode_corpus_gpu(texts):
    import torch
    return _encode(texts, "cuda" if torch.cuda.is_available() else "cpu")


EMB_PATH = ROOT / ".cache" / (re.sub(r"[^A-Za-z0-9_.-]", "_", BI) + ".npy")


def corpus_embeddings():
    if "emb" not in _M:
        if EMB_PATH.exists():
            _M["emb"] = np.load(EMB_PATH)
        else:
            texts = [c["text"] for c in CHUNKS]
            try:
                emb = encode_corpus_gpu(texts)
            except Exception:  # noqa: BLE001  (no GPU quota or not on ZeroGPU)
                emb = _encode(texts, "cpu")
            EMB_PATH.parent.mkdir(exist_ok=True)
            np.save(EMB_PATH, emb)
            _M["emb"] = emb
    return _M["emb"]


def rerank_scores(query, texts):
    m = models()
    torch = m["torch"]
    with torch.no_grad():
        b = m["ce_tok"]([query] * len(texts), texts, padding=True, truncation=True, max_length=384, return_tensors="pt")
        logits = m["ce"](**b).logits
    return logits[:, 0].numpy() if logits.shape[-1] == 1 else logits.softmax(-1)[:, 1].numpy()


# warm up in the background so the first search is quick
def _warm():
    try:
        models()
        if EMB_PATH.exists():
            corpus_embeddings()
    except Exception as e:  # noqa: BLE001
        print("warm-up skipped:", e)


threading.Thread(target=_warm, daemon=True).start()


# ---------------- rendering ----------------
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


def search(query, picked, years, use_fusion, use_rerank, top_k):
    query = (query or "").strip()
    gold, expected = set(), ""
    q = Q_BY_LABEL.get(picked)
    if q and query == q["question"]:
        gold, expected = set(q["relevant"]), "**Expected answer:** " + q["answers"][0]
    if not query:
        return "", "Type a question or pick a labelled one.", ""
    years = [int(y) for y in (years or YEARS)]
    allowed = np.isin(YEAR_ARR, years)
    top_k = int(top_k)

    s = BM25.get_scores(tokenize(query))
    s[~allowed] = -np.inf
    bm_rank = np.argsort(-s)
    left = "#### BM25 · keyword baseline\n\n" + render(bm_rank[:top_k], s[bm_rank[:top_k]], "BM25", query, gold)

    try:
        t = time.time()
        emb = corpus_embeddings()
        qv = _encode([QUERY_PREFIX + query])[0]
        sims = emb @ qv
        sims[~allowed] = -np.inf
        dense_rank = np.argsort(-sims)
        if use_fusion:
            ids = rrf([[CHUNKS[i]["chunk_id"] for i in bm_rank[:100]], [CHUNKS[i]["chunk_id"] for i in dense_rank[:100]]])
            cand = np.array([ID2I[d] for d in ids])
        else:
            cand = dense_rank[:100]
        if use_rerank:
            head = cand[:20]
            sc = rerank_scores(query, [CHUNKS[i]["text"] for i in head])
            order = np.argsort(-sc)[:top_k]
            idx, scores, label = head[order], sc[order], "rerank"
        else:
            idx, scores, label = cand[:top_k], sims[cand[:top_k]], "cosine"
        how = ("BM25 + dense fused (RRF)" if use_fusion else "dense only") + (", top 20 reranked" if use_rerank else "")
        right = (f"#### PetroLens · neural\n\n<small>{how} · {time.time() - t:.1f}s · "
                 f"{BI.split('/')[-1]} + {CE.split('/')[-1]}</small>\n\n" + render(idx, scores, label, query, gold))
    except Exception as e:  # noqa: BLE001
        right = f"#### PetroLens · neural\n\nThe neural models could not load ({type(e).__name__}: {e})."
    return expected, left, right


def pick(label):
    q = Q_BY_LABEL.get(label)
    return q["question"] if q else gr.update()


CSS = """
.gradio-container {max-width: 1400px !important}
#hero {background: linear-gradient(120deg,#061A24,#0B2B3A 60%,#123F52); border-radius: 16px; padding: 22px 28px; color: #fff}
#hero h1 {color:#fff; margin:0; font-size:2.2em} #hero p {color:#CFE3E8; margin:4px 0 0}
#hero .chip {display:inline-block; background:#1B7F8C; color:#fff; border-radius:999px; padding:2px 12px; margin:10px 6px 0 0; font-size:.85em}
#hero .chip.a {background:#F2A33A; color:#0B2B3A}
"""

HERO = """<div id="hero"><h1>PetroLens</h1>
<p>Domain-adapted neural search over Pakistan Petroleum Limited annual reports (FY2022–FY2025) · MGT488 Advanced Deep Learning, COMSATS</p>
<span class="chip">BM25</span><span class="chip">bge-base bi-encoder</span><span class="chip">RRF fusion</span><span class="chip a">MiniLM cross-encoder</span>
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
            use_fusion = gr.Checkbox(True, label="Fuse with BM25 (RRF)")
            use_rerank = gr.Checkbox(True, label="Cross-encoder rerank")
            top_k = gr.Slider(3, 10, value=5, step=1, label="Results shown")
    btn = gr.Button("Search", variant="primary")
    expected = gr.Markdown()
    with gr.Row(equal_height=False):
        left = gr.Markdown()
        right = gr.Markdown()
    gr.Markdown("<small>The first neural search embeds all 3,120 chunks once (a few seconds on GPU, a few minutes on CPU); after that searches are instant. "
                "Code and data: github.com/Midnight-W4lker/Petro-Lens</small>")

    inputs = [query, picked, years, use_fusion, use_rerank, top_k]
    picked.change(pick, picked, query).then(search, inputs, [expected, left, right])
    btn.click(search, inputs, [expected, left, right])
    query.submit(search, inputs, [expected, left, right])

if __name__ == "__main__":
    demo.launch(**(STYLE if GR6 else {}))
