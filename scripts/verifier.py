"""Evidence verifier: joins photo, caption and archive records with attention and scores one person or place in the
caption as supported (0) or conflict (1). Low confidence, or no archive record naming it, means "cannot verify".
Three-class variants (2 = cannot verify) are the first design, kept as a comparison."""
from pathlib import Path
import numpy as np, torch
from torch import nn
from common import Archive, read_jsonl

# variant: (classes, uses photo, uses archive, share of each evidence condition in training)
VARIANTS = {
    "robust": (2, True, True, dict(intact=.55, removed=.15, mislabeled1=.3)),
    "mislabel_training_only": (2, True, True, dict(intact=.7, mislabeled1=.3)),
    "removal_training_only": (2, True, True, dict(intact=.85, removed=.15)),
    "standard": (2, True, True, dict(intact=1.)),
    "no_archive": (2, True, False, dict(intact=1.)),
    "text_only": (2, False, False, dict(intact=1.)),
    "three_class_intact": (3, True, True, dict(intact=1.)),
    "three_class": (3, True, True, dict(intact=.6, removed=.25, irrelevant=.15)),
}
MODES = ("intact", "removed", "irrelevant", "mislabeled1", "mislabeled3", "wrong_caption")


class Verifier(nn.Module):
    def __init__(self, classes=3, image=True, archive=True, d=192, layers=2, p=.3):
        super().__init__(); self.image, self.archive = image, archive
        self.img, self.txt = nn.Linear(768, d), nn.Linear(768, d); self.kind = nn.Parameter(torch.randn(7, d) * .02)
        self.sim = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d)); self.fe = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
        self.drop = nn.Dropout(p); l = nn.TransformerEncoderLayer(d, 4, 2 * d, p, "gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(l, layers, enable_nested_tensor=False); self.out = nn.Sequential(nn.LayerNorm(d), nn.Dropout(p), nn.Linear(d, classes))

    def forward(self, b):
        q, cap, mask, ent = b["q"], b["cap"], b["mask"], b["ent"]; s = lambda x, y: (x * y).sum(-1)
        if not self.image: q = torch.zeros_like(q)
        sims = torch.stack([s(q, cap), s(q, mask), s(q, ent), s(mask, ent), s(q, cap) - s(q, mask)], -1) * 10
        tok = [self.kind[0].expand(len(q), -1), self.img(q * 10), self.txt(cap * 10), self.txt(mask * 10), self.txt(ent * 10), self.sim(sims)]
        tok = [tok[0]] + [t + self.kind[i] for i, t in enumerate(tok[1:], 1)]
        if not self.image: tok.pop(1)
        x = torch.stack(tok, 1); pad = torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device)
        if self.archive:
            f = b["f"].clone(); f[..., :2] = f[..., :2] * 4 - 2
            x = torch.cat([x, self.img(b["ei"] * 10) + self.txt(b["et"] * 10) + self.fe(f) + self.kind[6]], 1); pad = torch.cat([pad, b["pad"]], 1)
        return self.out(self.enc(self.drop(x), src_key_padding_mask=pad)[:, 0])


class Data:
    def __init__(self, data, ex, dev, evidence="evidence", img=None):
        self.ex = read_jsonl(Path(ex) / "examples.jsonl"); t = lambda a: torch.tensor(np.asarray(a), device=dev)
        A = Archive(data); I, T = np.load(Path(data) / "img.npy"), np.load(Path(data) / "txt.npy"); self.row = np.array([x["row"] for x in self.ex])
        Z = np.load(Path(ex) / f"{evidence}.npz"); AI = I[A.ids]
        self.AI, self.AT, self.Q = t(np.concatenate([AI, AI[Z["extra_src"]]])), t(np.concatenate([T[A.ids], Z["extra_txt"]])), t((np.load(img) if img else I)[self.row]); self.dev = dev
        self.cap, self.mask, self.ent = (t(np.load(Path(ex) / f"ex_{k}.npy")) for k in ("cap", "mask", "ent"))
        self.suff = Z["sufficient"]; self.idx = {m: t(Z[f"{m}_idx"].astype("int64")) for m in MODES}; self.f = {m: t(Z[f"{m}_f"]) for m in MODES}
        self.named = ((self.f["intact"][..., 2] > 0) & (self.idx["intact"] >= 0)).any(1).cpu().numpy()  # a record names the claimed entity
        self.y = np.array([x["y"] for x in self.ex]); self.split = np.array([x["split"] for x in self.ex]); self.type = np.array([x["type"] for x in self.ex])

    def batch(self, ids, mode="intact"):
        """mode: one condition name, or an integer array choosing a condition per example."""
        i = torch.as_tensor(ids, device=self.dev)
        if isinstance(mode, str): idx, f = self.idx[mode][i], self.f[mode][i]
        else:
            idx, f = self.idx["intact"][i].clone(), self.f["intact"][i].clone()
            for k in range(1, len(MODES)):
                w = torch.as_tensor(np.flatnonzero(mode == k), device=self.dev)
                if len(w): idx[w], f[w] = self.idx[MODES[k]][i[w]], self.f[MODES[k]][i[w]]
        g = idx.clamp(min=0)
        return dict(q=self.Q[i], cap=self.cap[i], mask=self.mask[i], ent=self.ent[i], ei=self.AI[g], et=self.AT[g], f=f, pad=idx < 0)


@torch.no_grad()
def predict(net, D, ids, mode="intact"):
    net.eval(); return np.concatenate([torch.softmax(net(D.batch(ids[k:k + 1024], mode)).float(), -1).cpu().numpy() for k in range(0, len(ids), 1024)])


def decide(p):
    """Return (conflict score, predicted label, confidence). Probability given to 'cannot verify' lowers confidence."""
    return p[:, 1] / (p[:, 0] + p[:, 1] + 1e-9), (p[:, 1] > p[:, 0]).astype(int), p[:, :2].max(1)


def dev_split(D, seed=0):
    """15% of training photos, the same for every seed and variant; used for early stopping and thresholds."""
    pairs = np.flatnonzero(D.split[::2] == "train"); np.random.default_rng(seed).shuffle(pairs); h = int(.15 * len(pairs))
    both = lambda z: np.sort(np.concatenate([2 * z, 2 * z + 1])); return both(pairs[h:]), both(pairs[:h])
