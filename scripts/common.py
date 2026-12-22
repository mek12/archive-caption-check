"""Shared helpers: data loading, entity mention index, SigLIP2 text encoder and metrics."""
import collections, json, re
from pathlib import Path
import numpy as np, torch

MODEL, MODEL_REV = "google/siglip2-base-patch16-256", "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab"  # pinned revisions
NER, NER_REV = "dslim/bert-base-NER", "d1a3e8f13f8c3566299d95fcfc9a8d2382a9affc"
DUP = 0.95  # photos at or above this cosine similarity count as copies and are never used as evidence


def device():
    return "cuda:0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(p, rows):
    Path(p).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")


def words(t):
    return re.findall(r"\w+", t.lower())


class Archive:
    """Training-split news pairs used as the evidence archive."""

    def __init__(self, data):
        self.rows = read_jsonl(Path(data) / "rows.jsonl")
        self.ids = np.array([i for i, r in enumerate(self.rows) if r["split"] == "train"])
        self.pos = {int(r): k for k, r in enumerate(self.ids)}
        self.text = [" " + " ".join(words(self.rows[i]["text"])) + " " for i in self.ids]
        self.inv = collections.defaultdict(list)
        for k, t in enumerate(self.text):
            for w in set(t.split()):
                self.inv[w].append(k)
        self.cache = {}

    def mention(self, ent):
        """Archive positions whose caption contains the entity as a phrase."""
        e = " ".join(words(ent))
        if e not in self.cache:
            lists = [self.inv.get(w, []) for w in e.split()]
            self.cache[e] = np.array([k for k in min(lists, key=len, default=[]) if f" {e} " in self.text[k]], int)
        return self.cache[e]


class TextEncoder:
    def __init__(self):
        from transformers import AutoModel, AutoProcessor
        self.dev = device()
        self.m = AutoModel.from_pretrained(MODEL, revision=MODEL_REV, dtype=torch.float32 if self.dev == "cpu" else torch.float16).to(self.dev).eval()
        self.p = AutoProcessor.from_pretrained(MODEL, revision=MODEL_REV, use_fast=True)

    @torch.inference_mode()
    def __call__(self, texts, bs=128):
        uniq = list(dict.fromkeys(t.lower() for t in texts)); out = []
        for i in range(0, len(uniq), bs):
            b = self.p(text=uniq[i:i + bs], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(self.dev)
            out.append(torch.nn.functional.normalize(self.m.get_text_features(**b).float(), dim=-1).cpu().numpy())
        E = np.concatenate(out).astype("float32"); at = {t: i for i, t in enumerate(uniq)}
        return E[[at[t.lower()] for t in texts]]


def auc(score, y):
    _, inv, c = np.unique(score, return_inverse=True, return_counts=True)
    rank = (np.cumsum(c) - (c - 1) / 2)[inv]; p, n = y.sum(), (1 - y).sum()
    return float(100 * (rank[y == 1].sum() - p * (p + 1) / 2) / max(p * n, 1))


def accuracy_at(conf, correct, coverage):
    """Accuracy on the most confident share of examples, plus the confidence threshold used."""
    k = max(1, int(round(coverage * len(conf)))); o = np.argsort(-conf, kind="stable")[:k]
    return float(100 * correct[o].mean()), float(conf[o[-1]])


def aurc(conf, correct):
    """Area under the risk-coverage curve (lower is better), in percent."""
    e = 1 - correct[np.argsort(-conf, kind="stable")].astype(float)
    return float(100 * np.mean(np.cumsum(e) / np.arange(1, len(e) + 1)))
