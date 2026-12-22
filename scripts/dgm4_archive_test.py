"""Does archive evidence help? Same small MLP, different input groups, 5 seeds, scored on the DGM4 validation split.

Early stopping uses 15% held out from train. The query itself and near-duplicate photos are removed from the archive."""
import argparse, json, re, collections
from pathlib import Path
import numpy as np, torch
from torch import nn
a = argparse.ArgumentParser(); a.add_argument("--data", type=Path, default=Path("data/dgm4/pilot")); a.add_argument("--out", type=Path, default=Path("results/archive_test.json")); a = a.parse_args(); a.out.parent.mkdir(parents=True, exist_ok=True)
D = a.data; DUP = .95; K = (5, 20, 100)
rows = [json.loads(l) for l in (D / "rows.jsonl").open()]; ex = [json.loads(l) for l in (D / "examples.jsonl").open()]
I, T = np.load(D / "img.npy"), np.load(D / "txt.npy"); EC, EM, EE = (np.load(D / f"ex_{k}.npy") for k in ("cap", "mask", "ent"))
arch = np.array([i for i, r in enumerate(rows) if r["split"] == "train"]); AI, AT = I[arch], T[arch]; pos = {r: k for k, r in enumerate(arch)}
low = [" " + " ".join(re.findall(r"\w+", rows[i]["text"].lower())) + " " for i in arch]; inv = collections.defaultdict(list)
for k, t in enumerate(low):
    for w in set(t.split()): inv[w].append(k)
cache = {}
def mention(e):
    e = " ".join(re.findall(r"\w+", e.lower()))
    if e not in cache: cache[e] = np.array([k for k in min((inv.get(w, []) for w in e.split()), key=len, default=[]) if f" {e} " in low[k]], int)
    return cache[e]
def evidence(sim, men, dead):
    """Where archive records mentioning the entity fall in the similarity ranking."""
    s = sim.copy(); s[dead] = -9; top = np.argpartition(-s, max(K))[:max(K)]; top = top[np.argsort(-s[top])]; hit = np.isin(top, men)
    ms = np.sort(s[men])[::-1] if len(men) else np.array([]); ms = ms[ms > -1]
    return [*(hit[:k].mean() for k in K), ms[0] if len(ms) else 0, ms[:3].mean() if len(ms) else 0, s[top[0]] - (ms[0] if len(ms) else 0), float(len(ms) > 0)]
rng = np.random.default_rng(0); n = len(ex); ri = np.array([x["row"] for x in ex]); y = np.array([x["y"] for x in ex]); tr = np.array([x["split"] == "train" for x in ex])
q = ri[::2]; perm = np.empty(len(q), int)                       # control: another query's photo and text
for s in (True, False): ix = np.flatnonzero(tr[::2] == s); perm[ix] = np.roll(rng.permutation(ix), 1)
FI, FT, FJ, FS, cnt, ndup = [], [], [], [], [], 0
for k in range(len(q)):
    r = q[k]; si, st = AI @ I[r], AT @ EM[2 * k]; dead = si > DUP
    if r in pos: dead[pos[r]] = True
    ndup += int(dead.sum() - (r in pos)); p = perm[k]; sp, spt = AI @ I[q[p]], AT @ EM[2 * p]
    for j in (2 * k, 2 * k + 1):
        men = mention(ex[j]["ent"]); men = men[men != pos.get(ex[j]["donor"], -1)]   # the donor record of a swapped entity is not evidence (mirrors removing the query itself)
        cnt.append((~dead[men]).sum())
        FI.append(evidence(si, men, dead)); FT.append(evidence(st, men, dead)); FJ.append(evidence(si + .5 * st, men, dead)); FS.append(evidence(sp, men, dead) + evidence(spt, men, dead) + evidence(sp + .5 * spt, men, dead))
    if k % 4000 == 0: print("evidence", k, "/", len(q), flush=True)
FI, FT, FJ, FS = (np.array(x, "float32") for x in (FI, FT, FJ, FS)); cnt = np.array(cnt); C = np.log1p(cnt)[:, None].astype("float32"); Q = I[ri]; ty = np.array([[x["type"] == "PER"] for x in ex], "float32")
cos = lambda A, B: (A * B).sum(1, keepdims=True)
text = [EC, EE, EM * EE, cos(EM, EE), ty]; img = [Q, Q * EC, Q * EE, cos(Q, EC), cos(Q, EE), cos(Q, EC) - cos(Q, EM)]
G = {"entity_frequency": [C, ty], "text_only": text, "image+text (no archive)": text + img, "text+text_archive (no image)": text + [FT, C],
     "image_archive_only": [FI, C, ty], "image+text+shuffled_archive": text + img + [FS, C], "image+text+archive": text + img + [FI, FT, FJ, C]}
def auc(s, t):
    o = np.argsort(s, kind="mergesort"); s2 = s[o]; rk = np.empty(len(s)); u, inv_, c = np.unique(s2, return_inverse=True, return_counts=True); e = np.cumsum(c); rk[o] = (e - (c - 1) / 2)[inv_]
    a, b = t.sum(), (1 - t).sum(); return 100 * (rk[t == 1].sum() - a * (a + 1) / 2) / (a * b)
def fit(X, seed):
    X = np.concatenate(X, 1).astype("float32"); mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; X = torch.tensor((X - mu) / sd); Y = torch.tensor(y, dtype=torch.float32)
    torch.manual_seed(seed); g = np.random.default_rng(seed); ids = np.flatnonzero(tr[::2]); g.shuffle(ids); h = int(.15 * len(ids)); pair = lambda z: np.sort(np.concatenate([2 * z, 2 * z + 1])); dv, tn = pair(ids[:h]), pair(ids[h:])
    net = nn.Sequential(nn.Dropout(.3), nn.Linear(X.shape[1], 128), nn.ReLU(), nn.Dropout(.4), nn.Linear(128, 1)); opt = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=.05); best, bad = (0, None), 0
    for ep in range(40):
        net.train()
        for b in np.array_split(g.permutation(tn), max(1, len(tn) // 256)):
            opt.zero_grad(); nn.functional.binary_cross_entropy_with_logits(net(X[b])[:, 0], Y[b]).backward(); opt.step()
        net.eval()
        with torch.no_grad(): d = auc(net(X[dv])[:, 0].numpy(), y[dv])
        if d > best[0] + .02: best, bad = (d, net(X[~tr])[:, 0].detach().numpy()), 0
        else: bad += 1
        if bad >= 5: break
    return best[1]
yv, cv, tv = y[~tr], cnt[~tr], ty[~tr][:, 0]; both = np.repeat((cv.reshape(-1, 2) > 0).all(1), 2); P = {}; res = {"examples": dict(train=int(tr.sum()), val=int((~tr).sum())), "archive_records": len(arch), "mean_near_duplicates_removed": round(ndup / len(q), 3), "both_entities_in_archive_%": round(100 * both.mean(), 1), "zero_shot_SigLIP_AUC": round(auc(-cos(Q, EC)[~tr][:, 0], yv), 2), "models": {}}
for name, X in G.items():
    S = [fit(X, s) for s in range(5)]; P[name] = np.mean(S, 0); A = [auc(s, yv) for s in S]
    pa = np.mean([(s.reshape(-1, 2)[:, 1] > s.reshape(-1, 2)[:, 0]).mean() for s in S])
    res["models"][name] = dict(AUC=round(np.mean(A), 2), std=round(np.std(A, ddof=1), 2), accuracy=round(100 * np.mean([((s > 0) == yv).mean() for s in S]), 2), pairwise_accuracy=round(100 * pa, 2),
        person_auc=round(np.mean([auc(s[tv == 1], yv[tv == 1]) for s in S]), 2), place_auc=round(np.mean([auc(s[tv == 0], yv[tv == 0]) for s in S]), 2), both_in_archive_auc=round(np.mean([auc(s[both], yv[both]) for s in S]), 2), missing_from_archive_auc=round(np.mean([auc(s[~both], yv[~both]) for s in S]), 2))
    print(name, res["models"][name], flush=True)
full = "image+text+archive"; m2 = len(yv) // 2; res["auc_gain_95ci"] = {}
for b in G:
    if b == full: continue
    d = []
    for _ in range(1000): z = rng.integers(0, m2, m2); ix = np.concatenate([2 * z, 2 * z + 1]); d.append(auc(P[full][ix], yv[ix]) - auc(P[b][ix], yv[ix]))
    res["auc_gain_95ci"][b] = [round(float(v), 2) for v in (auc(P[full], yv) - auc(P[b], yv), *np.percentile(d, [2.5, 97.5]))]
a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float)); print(json.dumps({k: v for k, v in res.items() if k != "models"}, ensure_ascii=False, indent=1, default=float))
