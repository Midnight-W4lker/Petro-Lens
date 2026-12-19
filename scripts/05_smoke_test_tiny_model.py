"""Offline smoke test of the full training loop, no internet or GPU needed.

Builds a TINY BERT (2 layers, hidden 128) with a WordPiece tokenizer trained on
our own corpus, then runs train_biencoder and train_reranker on it. This proves
the training, evaluation, checkpointing and logging code works end to end
before spending GPU time on bge-base / MiniLM in Colab.

It is NOT the project model: a randomly initialised network has no language
knowledge, so its scores are far below BM25. Real runs use pre-trained models.

Usage: python scripts/05_smoke_test_tiny_model.py [--epochs 4]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch                                                         # noqa: E402
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers  # noqa: E402
from transformers import (BertConfig, BertForSequenceClassification,  # noqa: E402
                          BertModel, PreTrainedTokenizerFast)

from pplret import train_biencoder, train_reranker                   # noqa: E402
from pplret.data import load_chunks                                  # noqa: E402

TINY = ROOT / "models" / "tiny-bert-scratch"


def build_tiny(vocab_size=8000):
    texts = [c["text"] for c in load_chunks()]
    tk = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tk.normalizer = normalizers.BertNormalizer(lowercase=True)
    tk.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tk.train_from_iterator(texts, trainers.WordPieceTrainer(
        vocab_size=vocab_size, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]))
    from tokenizers.processors import TemplateProcessing
    tk.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", tk.token_to_id("[CLS]")), ("[SEP]", tk.token_to_id("[SEP]"))])
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]",
                                   cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")
    cfg = BertConfig(vocab_size=fast.vocab_size, hidden_size=128, num_hidden_layers=2,
                     num_attention_heads=2, intermediate_size=512, max_position_embeddings=512)
    torch.manual_seed(42)
    for sub, cls in [("encoder", BertModel), ("cross", BertForSequenceClassification)]:
        out = TINY / sub
        cross_cfg = BertConfig(vocab_size=fast.vocab_size, hidden_size=128, num_hidden_layers=2,
                               num_attention_heads=2, intermediate_size=512,
                               max_position_embeddings=512, num_labels=1)
        m = cls(cfg) if sub == "encoder" else cls(cross_cfg)
        m.save_pretrained(out)
        fast.save_pretrained(out)
    print(f"tiny BERT: {sum(p.numel() for p in BertModel(cfg).parameters()):,} parameters, "
          f"vocab {fast.vocab_size}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    build_tiny()
    train_biencoder.main(["--model", str(TINY / "encoder"), "--out", str(TINY / "encoder-trained"),
                          "--epochs", str(args.epochs), "--lr", "5e-4", "--batch", "32",
                          "--hard-negs", "1", "--max-len", "128", "--pooling", "mean",
                          "--prefix", "", "--log-every", "20", "--run-name", "smoke_tiny_biencoder"])
    train_reranker.main(["--model", str(TINY / "cross"), "--out", str(TINY / "cross-trained"),
                         "--epochs", "1", "--lr", "3e-4", "--batch", "32", "--negs", "1",
                         "--max-len", "192", "--log-every", "50", "--run-name", "smoke_tiny_reranker"])


if __name__ == "__main__":
    main()
