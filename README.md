# PetroLens: Domain-Adapted Neural Search over PPL Annual Reports

MGT488 · Track C (LLMs & RAG)

**PetroLens** fine-tunes the two neural search models inside a Retrieval-Augmented Generation (RAG) pipeline so that questions about PPL's finances and operations find the right passage, with a page citation.

MGT488 Advanced Deep Learning, BS Business Data Analytics, COMSATS University Islamabad.

## Live demo

**https://huggingface.co/spaces/Midnight-W4lker/PetroLens**: ask a question, or pick one of the 166 labelled questions, and compare BM25 (left) with PetroLens (right: BM25 + bge-base fused with RRF, reranked by a MiniLM cross-encoder). A ✅ marks the correct passage and its rank.

Run it locally: `pip install -r requirements.txt gradio` then `python app.py`.

Team: Muhammad Ali Abid (FA23-BBD-085) · Zakariya Adil (FA23-BBD-160) · Zaryab Noor (FA23-BBD-162)

## Results so far (Milestone 1)

FY2025 test set, 130 hand-labelled questions, 799 passages:

| System | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|
| BM25 | 0.646 | 0.908 | 0.938 | 0.751 | 0.777 |
| TF-IDF (1-2 gram) | 0.577 | 0.862 | 0.923 | 0.700 | 0.740 |
| RRF(BM25 + TF-IDF) | 0.638 | 0.885 | 0.938 | 0.747 | 0.771 |
| Fine-tuned bge-base + BM25 | *Milestone 2-3 (notebook 03)* | | | | |
| + fine-tuned MiniLM reranker | *Milestone 3 (notebook 04)* | | | | |

Training-loop smoke test (CPU, tiny 2-layer transformer trained from scratch on our pairs): validation MRR@10 rose from 0.098 to 0.275 by epoch 2, then fell to 0.217 by epoch 4 (overfitting, which is why the best epoch is kept). This only proves the code learns; the project models are pre-trained transformers fine-tuned on a GPU.

## Pipeline

```
PDF reports ──► page text ──► clean headers ──► 200-word chunks (40 overlap, year + page)
                                                   │
          ┌────────────────────────────────────────┴───────────────┐
          ▼                                                        ▼
   BM25 (keywords)                                bge-base bi-encoder (fine-tuned, MNRL loss)
          └──────────────► reciprocal rank fusion ◄────────────────┘
                                     │ top 20
                                     ▼
                     MiniLM cross-encoder reranker (fine-tuned, BCE loss)
                                     │ top 5 passages + page numbers
                                     ▼
                           LLM writes a cited answer
```

## Data

| Item | Detail |
|---|---|
| Corpus | PPL annual reports FY2022, FY2023, FY2024, FY2025 (public, ppl.com.pk investor section / PSX data portal). 753 PDF pages, 3,120 chunks |
| Split | by report year: train FY2022-FY2023, validation FY2024, test FY2025 |
| Labelled questions | `data/qa/test.jsonl` (130, FY2025) and `data/qa/val.jsonl` (36, FY2024). Each has verbatim answer spans; relevant chunks = all chunks of that year containing a span (`scripts/03_build_qa.py`) |
| Training pairs | 1,885 Inverse Cloze Task pairs from FY2022-FY2023 with 3 BM25 hard negatives each. Pairs containing any val/test answer span are removed |

The PDFs are not committed (about 200 MB). Put them in `data/raw/` as `PPL_AR_2022.pdf` … `PPL_AR_2025.pdf`. The processed corpus and labels are committed, so notebooks 02-04 run without the PDFs.

## Repository layout

```
src/pplret/          library: ingest, chunking, ICT pairs, retrievers, metrics, training loops
scripts/             01 build corpus · 02 build training pairs · 03 build QA labels
                     04 run/evaluate retrievers · 05 offline smoke test of both training loops
notebooks/           01 EDA (executed) · 02 baselines + smoke test (executed)
                     03 fine-tune bi-encoder (Colab GPU) · 04 fine-tune reranker (Colab GPU)
data/processed/      pages.jsonl, chunks.jsonl, train_pairs.jsonl
data/qa/             val.jsonl, test.jsonl, drafts/ (hand-written questions before validation)
results/             metrics CSVs, ranked runs, training logs, figures
tests/               unit tests (pytest)
```

## Reproduce

```bash
pip install -r requirements.txt
python scripts/01_build_corpus.py          # needs the PDFs in data/raw/
python scripts/03_build_qa.py data/qa/drafts/test_fy2025_draft.json test
python scripts/03_build_qa.py data/qa/drafts/val_fy2024_draft.json val
python scripts/02_build_train_pairs.py     # after the QA files, so overlaps can be removed
python scripts/04_run_baselines.py         # BM25 / TF-IDF / RRF on val and test
python scripts/05_smoke_test_tiny_model.py # offline check of both training loops (~2 min CPU)
python -m pytest -q tests
python scripts/search.py "How much did PPL spend on CSR in 2024-25?"   # live demo: top passages + page
```

GPU fine-tuning: open `notebooks/03_finetune_biencoder_colab.ipynb` and `04_finetune_reranker_colab.ipynb` in Google Colab (T4 GPU), set `REPO_URL` or upload this folder as a zip, and run all cells. Fine-tuned weights go to `models/` (git-ignored); upload them to the Hugging Face Hub or Google Drive and put the link here.

## Experiments

| ID | Experiment | Where |
|---|---|---|
| E1 | BM25 vs TF-IDF vs zero-shot dense vs fine-tuned dense | notebooks 02, 03 |
| E2 | No reranker vs off-the-shelf reranker vs fine-tuned reranker | notebook 04 |
| E3 | Learning rate {1e-5, 2e-5, 5e-5} × epochs {1, 2, 3}, linear warmup 10% | notebook 03 |
| E4 | Ablation: hard negatives vs in-batch negatives only | notebook 03 |
| E5 | Answer faithfulness of the full RAG pipeline | Milestone 4 |
| E6 | Error analysis by question type | notebook 02 |

Model selection uses the FY2024 validation set only; the FY2025 test set is scored once at the end.

## Known limitations

- Tables lose their structure in text extraction (7.5% of chunks are mostly numbers).
- 26 chunks have letter-spaced text (`t h e  C o m p a n y`) from justified PDF layouts; some FY2022-FY2023 pages are OCR scans.
- Test questions were written while reading the passages, so they share wording with them and favour keyword search. A teammate will add paraphrased questions written without seeing the passages.

## Prior work and citations

This project builds on an earlier prototype by the same author (PPL-v8, a RAG chatbot over PPL reports built with pre-trained models only). Everything in this repository was written for MGT488; the prior prototype is cited, not copied, with the instructor's approval.

- Robertson & Zaragoza (2009). The Probabilistic Relevance Framework: BM25 and Beyond.
- Lee, Chang & Toutanova (2019). Latent Retrieval for Weakly Supervised Open Domain Question Answering (Inverse Cloze Task).
- Karpukhin et al. (2020). Dense Passage Retrieval for Open-Domain Question Answering.
- Henderson et al. (2017). Efficient Natural Language Response Suggestion for Smart Reply (multiple negatives ranking loss).
- Cormack, Clarke & Buettcher (2009). Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods.
- Xiao et al. (2023). C-Pack: Packaged Resources To Advance General Chinese Embedding (BGE models).
- Wang et al. (2020). MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers.
- Lewis et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.
- Libraries: PyTorch, Hugging Face Transformers, rank-bm25, scikit-learn, PyMuPDF.
- Data: Pakistan Petroleum Limited Annual Reports 2022-2025.
