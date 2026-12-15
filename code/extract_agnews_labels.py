"""Recover the AG-News topic label of every sentence in the shipped pool.

The pool data/bert_agnews_8000.pt (code/extract_bert_embeddings.py) keeps
only the embeddings. Its sentences were selected from the AG-News training
split in stored order (first sentence of each item, 5 to 30 words, first
8,000 kept) and then shuffled with Python's random module at seed 0. The
shuffle permutation depends only on the list length and the generator
state, so shuffling (sentence, label) pairs with the same seed reproduces
the pool order with the labels attached.

The labels are human topic annotations of the source articles (World,
Sports, Business, Sci/Tech). They are independent of the encoder and of
the nearest-neighbor construction of E12, so they give an independently
labeled downstream task.

Check. The first --check sentences are re-encoded exactly as in
extract_bert_embeddings.py and compared with the shipped pool. A maximum
absolute difference near 1e-5 confirms the order and hence the labels.

Output: data/agnews_8000_labels.npy (int64, 8000), data/agnews_labels_notes.txt
Usage:  python3 code/extract_agnews_labels.py --dataset wangrongsheng/ag_news
"""
import argparse
import os
import random

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def load_pairs(dataset, max_sentences, min_len=5, max_len=30):
    from datasets import load_dataset
    pairs = []
    for ex in load_dataset(dataset, split="train"):
        first = ex["text"].split(".")[0].strip()
        if min_len <= len(first.split()) <= max_len:
            pairs.append((first, int(ex["label"])))
        if len(pairs) >= max_sentences:
            break
    return pairs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="wangrongsheng/ag_news")
    p.add_argument("--check", type=int, default=512)
    args = p.parse_args()

    random.seed(0)
    pairs = load_pairs(args.dataset, 8000)
    random.shuffle(pairs)
    labels = np.array([l for _, l in pairs], dtype=np.int64)
    notes = [f"dataset {args.dataset}, {len(pairs)} sentences",
             "label counts " + " ".join(
                 f"{k}:{int((labels == k).sum())}" for k in range(4))]

    from transformers import BertModel, BertTokenizer
    from extract_bert_embeddings import encode_batch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = BertTokenizer.from_pretrained("bert-base-uncased")
    model = BertModel.from_pretrained("bert-base-uncased").to(dev).eval()
    sents = [s for s, _ in pairs[:args.check]]
    emb = torch.cat([encode_batch(model, tok, sents[i:i + 64], dev)
                     for i in range(0, len(sents), 64)])
    pool = torch.load(os.path.join(DATA, "bert_agnews_8000.pt"),
                      map_location="cpu", weights_only=False)
    diff = float((emb - pool[:args.check]).abs().max())
    notes.append(f"re-encoded first {args.check} sentences, max abs diff "
                 f"to shipped pool {diff:.2e}")
    print("\n".join(notes))
    if diff > 1e-3:
        raise SystemExit("order check failed, labels not written")
    np.save(os.path.join(DATA, "agnews_8000_labels.npy"), labels)
    with open(os.path.join(DATA, "agnews_labels_notes.txt"), "w") as f:
        f.write("\n".join(notes) + "\n")


if __name__ == "__main__":
    main()
