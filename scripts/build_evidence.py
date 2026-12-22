"""Retrieve 16 archive records per claim under several evidence conditions.

8 records = photos most similar to the query photo; 8 = most similar photos whose caption names the claimed entity.
intact      archive as it is (query itself, photo copies and the donor of a swapped name are excluded)
removed     every record naming the true or the claimed entity is deleted, then retrieval runs again
irrelevant  random records
mislabeled1 / mislabeled3  the 1 / 3 records of the true entity closest to the photo are rewritten to name the false
            entity of the pair. Both claims of a pair face the same corrupted archive, so corruption itself never
            reveals the answer. Rewritten captions are encoded again and stored as extra records.
wrong_caption  (never used in training) the closest record of the true entity receives a genuine caption of another archive
            photo that names the false entity, as when two captions are mixed up."""
import argparse, re
from pathlib import Path
import numpy as np, torch
from common import DUP, Archive, TextEncoder, device, read_jsonl, words

ap = argparse.ArgumentParser(); ap.add_argument("--data", type=Path, required=True); ap.add_argument("--ex", type=Path, required=True)
ap.add_argument("--img", type=Path, help="alternative query image embeddings, e.g. corrupted photos"); ap.add_argument("--name", default="evidence")
a = ap.parse_args(); K = 8; MODES = ("intact", "removed", "irrelevant", "mislabeled1", "mislabeled3", "wrong_caption")
A = Archive(a.data); I, T = np.load(a.data / "img.npy"), np.load(a.data / "txt.npy"); Q = np.load(a.img) if a.img else I
ex = read_jsonl(a.ex / "examples.jsonl"); EM = np.load(a.ex / "ex_mask.npy"); n = len(ex); rng = np.random.default_rng(0); dev = device()
AI, AT = torch.tensor(I[A.ids], device=dev), torch.tensor(T[A.ids], device=dev)
out = {m: dict(idx=np.full((n, 2 * K), -1, "int32"), f=np.zeros((n, 2 * K, 4), "float32")) for m in MODES}; suff = np.zeros(n, bool); N = len(A.ids); src, texts = [], []  # extra record k is stored at position N + k


def rename(text, old, new):
    return re.sub(r"\b" + r"\W+".join(map(re.escape, words(old))) + r"\b", lambda _: new, text, flags=re.I)


def put(mode, j, vis, claim, si, st, names):
    o = out[mode]; claim = claim[np.argsort(-si[np.array([src[k - N] if k >= N else k for k in claim], int)], kind="stable")][:K]
    for off, ids in ((0, vis), (K, claim)):
        o["idx"][j, off:off + len(ids)] = ids; b_ = np.array([src[k - N] if k >= N else k for k in ids], int); o["f"][j, off:off + len(ids)] = np.stack([si[b_], st[b_], np.isin(ids, names), np.full(len(ids), off > 0)], 1)


def top(s, dead):
    s = s.copy(); s[dead] = -9; t = np.argpartition(-s, K)[:K]; return t[np.argsort(-s[t])]


for b in range(0, n, 256):                       # examples come in (true, false) pairs of one photo
    js = np.arange(b, min(b + 256, n), 2); r = [ex[j]["row"] for j in js]
    SI = (torch.tensor(Q[r], device=dev) @ AI.T).cpu().numpy(); ST = (torch.tensor(EM[js], device=dev) @ AT.T).cpu().numpy()
    for j0, si, st in zip(js, SI, ST):
        dead = si >= DUP
        if ex[j0]["row"] in A.pos: dead[A.pos[ex[j0]["row"]]] = True
        t0 = A.mention(ex[j0]["true"]); t0 = t0[~dead[t0]]; best = [int(k) for k in t0[np.argsort(-si[t0])][:3] if int(k) != A.pos.get(ex[j0 + 1]["donor"], -1)]
        new = {k: N + len(src) + i for i, k in enumerate(best)}; src += best; texts += [rename(A.rows[A.ids[k]]["text"], ex[j0]["true"], ex[j0 + 1]["ent"]) for k in best]
        other = A.mention(ex[j0 + 1]["ent"]); other = [int(k) for k in other[np.argsort(-st[other])] if not dead[k] and int(k) not in best and int(k) != A.pos.get(ex[j0 + 1]["donor"], -1)]
        mixed = {}
        if best and other: mixed = {best[0]: N + len(src)}; src.append(best[0]); texts.append(A.rows[A.ids[other[0]]]["text"])
        for j in (j0, j0 + 1):
            x = ex[j]; d = dead.copy()
            if x["donor"] in A.pos: d[A.pos[x["donor"]]] = True
            claim, true = A.mention(x["ent"]), A.mention(x["true"]); c, t = claim[~d[claim]], true[~d[true]]; suff[j] = len(c) > 0 or len(t) > 0
            put("intact", j, top(si, d), c, si, st, claim)
            d2 = d.copy(); d2[claim] = True; d2[true] = True; put("removed", j, top(si, d2), claim[:0], si, st, claim)
            put("irrelevant", j, rng.choice(np.flatnonzero(~d2), K, replace=False), claim[:0], si, st, claim)
            for m, bad in (("mislabeled1", {k: new[k] for k in best[:1]}), ("mislabeled3", new), ("wrong_caption", mixed)):
                vis = np.array([bad.get(int(k), k) for k in top(si, d)], int); extra = np.array(list(bad.values()), int)
                cl = np.concatenate([c, extra]) if x["y"] else c[~np.isin(c, list(bad))]; put(m, j, vis, cl, si, st, np.concatenate([claim, extra]) if x["y"] else claim)
    if b % (256 * 20) == 0: print("evidence", b, "/", n, flush=True)
XT = TextEncoder()(texts) if texts else np.zeros((0, 768), "float32"); src = np.array(src, int)
for m in MODES[3:]:         # text similarity of the rewritten captions
    o = out[m]; r, c = np.nonzero(o["idx"] >= N)
    if len(r): o["f"][r, c, 1] = (EM[r] * XT[o["idx"][r, c] - N]).sum(1)
np.savez(a.ex / f"{a.name}.npz", sufficient=suff, extra_src=src, extra_txt=XT, **{f"{m}_{k}": v for m, o in out.items() for k, v in o.items()})
print("sufficient evidence %", round(100 * suff.mean(), 1))
