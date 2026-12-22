"""Can filtering at inference time replace training on wrong records? Applies two filters to the already trained `standard` model.

rerank       keep the m archive records whose captions best match the query photo (the idea behind cross-modal re-ranking)
consistency  drop archive records whose own photo and caption match worst
The setting of each filter is chosen on the dev part of train; nothing is trained."""
import argparse, json
from pathlib import Path
import numpy as np, torch
from common import accuracy_at, auc, device
from verifier import VARIANTS, Data, Verifier, decide, dev_split

ap = argparse.ArgumentParser(); ap.add_argument("--data", type=Path, required=True); ap.add_argument("--ex", type=Path, required=True); ap.add_argument("--models", type=Path, required=True)
ap.add_argument("--split", default="test"); ap.add_argument("--coverage", type=float, default=.6); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args()
dev = device(); D = Data(a.data, a.ex, dev); _, dv = dev_split(D); te = np.flatnonzero(D.split == a.split); N0 = len(D.AI) - len(np.load(a.ex / "evidence.npz")["extra_src"])
own = (D.AI * D.AT).sum(1); levels = torch.quantile(own[:N0].float(), torch.tensor([.1, .25, .5, .75], device=dev))
SETTINGS = {"none": [None], "rerank": [2, 4, 8, 12], "consistency": [float(x) for x in levels]}


@torch.no_grad()
def predict(net, ids, mode, kind, value):
    net.eval(); out = []
    for k in range(0, len(ids), 1024):
        i = ids[k:k + 1024]; b = D.batch(i, mode); pad = b["pad"].clone()
        if kind == "rerank":
            s = (b["q"][:, None] * b["et"]).sum(-1).masked_fill(pad, -9); cut = s.topk(value, 1).values[:, -1:]; pad |= s < cut
        if kind == "consistency": pad |= own[D.idx[mode][torch.as_tensor(i, device=dev)].clamp(min=0)] < value
        b["pad"] = pad; out.append(torch.softmax(net(b).float(), -1).cpu().numpy())
    return np.concatenate(out)


def load(f): k = torch.load(f, map_location=dev, weights_only=True); c, im, ar, _ = VARIANTS[k["variant"]]; n = Verifier(c, im, ar).to(dev); n.load_state_dict(k["state"]); return n


def hit(ids, m): return np.repeat((D.idx[m] >= N0).any(1).cpu().numpy()[ids].reshape(-1, 2).any(1), 2)


res, y, ydv = {}, D.y[te], D.y[dv]; hd, ht, hw = hit(dv, "mislabeled1"), hit(te, "mislabeled1"), hit(te, "wrong_caption")
for name, variant, kind in (("standard", "standard", "none"), ("standard + rerank", "standard", "rerank"), ("standard + consistency filter", "standard", "consistency"), ("robust", "robust", "none")):
    nets = [load(f) for f in sorted(a.models.glob(f"{variant}_s*.pt"))]; best = (-1, None)
    for v in SETTINGS[kind]:
        q = np.mean([auc(decide(predict(n, dv, "intact", kind, v))[0], ydv) + auc(decide(predict(n, dv, "mislabeled1", kind, v))[0][hd], ydv[hd]) for n in nets]) / 2
        if q > best[0]: best = (q, v)
    v, R = best[1], []
    for n in nets:
        thr = accuracy_at(decide(predict(n, dv, "intact", kind, v))[2], np.ones(len(dv)), a.coverage)[1]; s, _, _ = decide(predict(n, te, "intact", kind, v)); r = dict(auc_all=auc(s, y), auc_clean=auc(s[ht], y[ht]))
        for m, h in (("mislabeled1", ht), ("mislabeled3", ht), ("wrong_caption", hw)):
            s, l, c = (x[h] for x in decide(predict(n, te, m, kind, v))); r[f"auc_{m}"] = auc(s, y[h]); r[f"false_support_{m}"] = 100 * ((l == 0) & (c >= thr))[y[h] == 1].mean()
        R.append(r)
    res[name] = dict(setting=v, dev_objective=round(float(best[0]), 2), **{k: [round(float(np.mean([r[k] for r in R])), 2), round(float(np.std([r[k] for r in R], ddof=1)), 2) if len(R) > 1 else 0.] for k in R[0]}); print(name, json.dumps(res[name]), flush=True)
a.out.write_text(json.dumps(dict(split=a.split, results=res), indent=1))
