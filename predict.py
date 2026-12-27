"""Score new URLs or HDFS event sequences with the trained detectors.

Usage:  python predict.py --input new_urls.csv --output scored.csv

The input CSV needs a column "url" (CNN is used) or "events" (LSTM is used).
The output has the same rows plus "score" (0 to 1) and "alert" (0 or 1).
URLs are treated as strings only: nothing is ever opened or resolved.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

MODEL_DIR = Path(__file__).resolve().parent / "models"


class CharCNN(nn.Module):
    def __init__(self, vocab_size, emb=32, filters=128, kernel=5, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.conv = nn.Conv1d(emb, filters, kernel)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(filters, 1)

    def forward(self, x):                      # x: (batch, L)
        h = self.emb(x).transpose(1, 2)        # (batch, emb, L)
        h = torch.relu(self.conv(h))           # (batch, filters, L-4)
        h = h.max(dim=2).values                # global max pooling
        return self.fc(self.drop(h)).squeeze(1)


class LogLSTM(nn.Module):
    def __init__(self, vocab_size, emb=16, hidden=64):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.rnn = nn.LSTM(emb, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.emb(x), lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        _, (h, _) = self.rnn(packed)           # h: last real hidden state
        return self.fc(h[-1]).squeeze(1)


def parse_events(text):
    """'E5 E22 E5' or '[E5,E22,E5]' -> ['E5', 'E22', 'E5']"""
    return re.findall(r"E\d+", str(text))


def encode(tokens_list, vocab, L):
    """Map tokens to ids (0 = padding, 1 = unknown), cut or pad to length L."""
    X = np.zeros((len(tokens_list), L), dtype=np.int64)
    lengths = np.ones(len(tokens_list), dtype=np.int64)   # empty input -> length 1
    for i, tokens in enumerate(tokens_list):
        ids = [vocab.get(t, 1) for t in tokens[:L]]
        X[i, :len(ids)] = ids
        lengths[i] = max(len(ids), 1)
    return torch.from_numpy(X), torch.from_numpy(lengths)


def load_cnn(path=MODEL_DIR / "cnn.pt"):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = CharCNN(len(ckpt["vocab"]) + 2)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt


def load_lstm(path=MODEL_DIR / "lstm.pt"):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = LogLSTM(len(ckpt["vocab"]) + 2)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt


@torch.no_grad()
def score_urls(urls, model, ckpt, batch=1024):
    X, _ = encode([str(u) for u in urls], ckpt["vocab"], ckpt["L"])
    out = [torch.sigmoid(model(X[i:i + batch])) for i in range(0, len(X), batch)]
    return torch.cat(out).numpy() if out else np.array([])


@torch.no_grad()
def score_events(sequences, model, ckpt, batch=1024):
    X, n = encode(sequences, ckpt["vocab"], ckpt["L"])
    out = [torch.sigmoid(model(X[i:i + batch], n[i:i + batch]))
           for i in range(0, len(X), batch)]
    return torch.cat(out).numpy() if out else np.array([])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.input, keep_default_na=False)
    if "url" in df.columns:
        model, ckpt = load_cnn()
        scores = score_urls(df["url"].str.strip(), model, ckpt)
    elif "events" in df.columns:
        model, ckpt = load_lstm()
        scores = score_events(df["events"].map(parse_events), model, ckpt)
    else:
        sys.exit("Input needs a column named 'url' or 'events'.")

    df["score"] = scores.astype(float).round(6)
    df["alert"] = (scores >= ckpt["threshold"]).astype(int)
    df.to_csv(args.output, index=False)
    print(f"{len(df)} rows scored, {df['alert'].sum()} alerts "
          f"(threshold {ckpt['threshold']:.4f}) -> {args.output}")


if __name__ == "__main__":
    main()
