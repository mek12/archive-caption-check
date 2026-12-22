"""Score baselines and trained verifiers under every evidence condition.
Thresholds come from the dev part of train, never from the scored split. "Cited" verdicts also need an archive record naming the entity."""
import argparse, json
from pathlib import Path
import numpy as np, torch
from common import accuracy_at, auc, aurc, device
from verifier import VARIANTS, Data, Verifier, decide, dev_split, predict

ap = argparse.ArgumentParser(); ap.add_argument("--data", type=Path, required=True); ap.add_argument("--ex", type=Path, required=True); ap.add_argument("--models", type=Path, required=True)
ap.add_argument("--split", default="val"); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--coverage", type=float, default=.6); ap.add_argument("--boot", type=int, default=1000); ap.add_argument("--device", default=device())
a = ap.parse_args(); a.out.parent.mkdir(parents=True, exist_ok=True); D = Data(a.data, a.ex, a.device); _, dv = dev_split(D); te = np.flatnonzero(D.split == a.split); y = D.y[te]; n = len(te) // 2
COND = ("intact", "removed", "mislabeled1", "mislabeled3", "wrong_caption"); JIT = np.random.default_rng(1).random(len(D.y)) * 1e-6
N0 = len(D.AI) - len(np.load(a.ex / "evidence.npz")["extra_src"])
def corrupted(m): return np.repeat((D.idx[m] >= N0).any(1).cpu().numpy()[te].reshape(-1, 2).any(1), 2)  # photos whose archive could be corrupted
hit, hitw = corrupted("mislabeled1"), corrupted("wrong_caption")


def zero_shot(ids, mode):
    i = torch.as_tensor(ids, device=D.dev); return -(D.Q[i] * D.cap[i]).sum(1).cpu().numpy(), np.ones(len(ids))


def rule(ids, mode):
    """Best photo match among records naming the entity versus the best match among the other records."""
    i = torch.as_tensor(ids, device=D.dev); f = D.f[mode][i].cpu().numpy(); ok = (D.idx[mode][i] >= 0).cpu().numpy(); s, m = f[..., 0], f[..., 2] > 0
    c, o = np.where(ok & m, s, -1).max(1), np.where(ok & ~m, s, -1).max(1); return np.where(c > -1, o - c, 1.), (c > -1).astype(float)


def from_score(fn):
    s, has = fn(dv, "intact"); cut, sd = np.median(s[has > 0]), s[has > 0].std()
    def run(ids, mode):
        s, has = fn(ids, mode); return s, (s > cut).astype(int), np.abs(s - cut) / sd * has + JIT[ids]  # no evidence = no confidence; tiny noise breaks ties
    return run


def from_net(path):
    k = torch.load(path, map_location=a.device, weights_only=True); C, im, ar, _ = VARIANTS[k["variant"]]; net = Verifier(C, im, ar).to(a.device); net.load_state_dict(k["state"]); return lambda ids, mode: decide(predict(net, D, ids, mode))


def named(ids, mode):
    i = torch.as_tensor(ids, device=D.dev); return ((D.f[mode][i][..., 2] > 0) & (D.idx[mode][i] >= 0)).any(1).cpu().numpy()


def score(run):
    P = {m: run(te, m) for m in COND}; s, lab, conf = P["intact"]; cor = lab == y; thr = max(accuracy_at(run(dv, "intact")[2], np.ones(len(dv)), a.coverage)[1], 1e-5); on = conf >= thr; cite = on & named(te, "intact")
    r = dict(auc=auc(s, y), acc_all=100 * cor.mean(), **{f"acc@{int(c * 100)}": accuracy_at(conf, cor, c)[0] for c in (.8, .6, .4)}, aurc=aurc(conf, cor), decided=100 * on.mean(), acc_decided=100 * cor[on].mean(),
             cited_decided=100 * cite.mean(), cited_acc=100 * cor[cite].mean(), auc_person=auc(s[D.type[te] == "PER"], y[D.type[te] == "PER"]), auc_place=auc(s[D.type[te] == "LOC"], y[D.type[te] == "LOC"]), decided_removed=100 * (P["removed"][2] >= thr).mean(), auc_removed=auc(P["removed"][0], y))
    # clean/bad1/bad3 share one set of photos; cleanw/wrongcap share another
    for m, k, h in (("intact", "clean", hit), ("mislabeled1", "bad1", hit), ("mislabeled3", "bad3", hit), ("intact", "cleanw", hitw), ("wrong_caption", "wrongcap", hitw)):
        s, lab, conf = (v[h] for v in P[m]); yy = y[h]; on = conf >= thr; r[f"auc_{k}"] = auc(s, yy); r[f"acc_decided_{k}"] = 100 * (lab == yy)[on].mean(); r[f"false_support_{k}"] = 100 * ((lab == 0) & on)[yy == 1].mean(); r[f"decided_{k}"] = 100 * on.mean()
    return r, P


res, keep = {}, {}
for name, fn in (("zero_shot_siglip", zero_shot), ("metadata_rule", rule)): r, p = score(from_score(fn)); res[name] = {k: [round(float(v), 2), 0.] for k, v in r.items()}; keep[name] = [p]
for name in VARIANTS:
    fs = sorted(a.models.glob(f"{name}_s*.pt"))
    if not fs: continue
    R = [score(from_net(f)) for f in fs]; keep[name] = [p for _, p in R]; res[name] = {k: [round(float(np.mean([r[k] for r, _ in R])), 2), round(float(np.std([r[k] for r, _ in R], ddof=1)) if len(R) > 1 else 0., 2)] for k in R[0][0]}
rng = np.random.default_rng(0); Z = [rng.integers(0, n, n) for _ in range(a.boot)]; hp = np.flatnonzero(hit[::2]); H = [rng.choice(hp, len(hp)) for _ in range(a.boot)]; hw = np.flatnonzero(hitw[::2]); HW = [rng.choice(hw, len(hw)) for _ in range(a.boot)]; both = lambda z: np.concatenate([2 * z, 2 * z + 1]); diff = {}
# photo-level paired bootstrap of seed-averaged metrics
metric = {"auc": (lambda P, ix: auc(P["intact"][0][ix], y[ix]), Z, np.arange(n)), "acc@60": (lambda P, ix: accuracy_at(P["intact"][2][ix], (P["intact"][1] == y)[ix], .6)[0], Z, np.arange(n)), "aurc": (lambda P, ix: aurc(P["intact"][2][ix], (P["intact"][1] == y)[ix]), Z, np.arange(n)),
          "auc_bad1": (lambda P, ix: auc(P["mislabeled1"][0][ix], y[ix]), H, hp), "auc_bad3": (lambda P, ix: auc(P["mislabeled3"][0][ix], y[ix]), H, hp), "aurc_bad1": (lambda P, ix: aurc(P["mislabeled1"][2][ix], (P["mislabeled1"][1] == y)[ix]), H, hp), "auc_wrongcap": (lambda P, ix: auc(P["wrong_caption"][0][ix], y[ix]), HW, hw)}
for u, v in (("robust", "standard"), ("robust", "no_archive"), ("standard", "no_archive"), ("robust", "metadata_rule"), ("robust", "text_only"), ("robust", "mislabel_training_only"), ("robust", "removal_training_only"), ("standard", "three_class")):
    if u not in keep or v not in keep: continue
    diff[f"{u} - {v}"] = {}
    for m, (fn, S, al) in metric.items():
        d = lambda z: np.mean([fn(p, both(z)) for p in keep[u]]) - np.mean([fn(p, both(z)) for p in keep[v]]); diff[f"{u} - {v}"][m] = [round(float(x), 2) for x in (d(al), *np.percentile([d(z) for z in S], [2.5, 97.5]))]
out = dict(split=a.split, examples=len(te), photos=n, photos_with_corruptible_archive=len(hp), photos_with_wrong_caption=len(hw), claims_named_in_archive_pct=round(100 * named(te, "intact").mean(), 1), target_coverage=a.coverage, results=res, difference_95ci=diff); a.out.write_text(json.dumps(out, indent=1))
np.savez_compressed(a.out.with_suffix(".npz"), ids=te, y=y, hit=hit, hitw=hitw, **{f"{k}__{i}__{m}__{q}": v.astype("float32") for k, P in keep.items() for i, p in enumerate(P) for m in COND for q, v in zip(("score", "label", "conf"), p[m])})
print({k: v for k, v in out.items() if k not in ("results", "difference_95ci")})
for cols in (["auc", "acc_all", "acc@80", "acc@60", "acc@40", "aurc", "decided", "acc_decided", "cited_decided", "cited_acc"], ["auc_person", "auc_place", "auc_removed", "decided_removed"], ["auc_clean", "auc_bad1", "auc_bad3", "acc_decided_clean", "acc_decided_bad1", "acc_decided_bad3", "false_support_clean", "false_support_bad1", "false_support_bad3"], ["auc_cleanw", "auc_wrongcap", "acc_decided_cleanw", "acc_decided_wrongcap", "false_support_cleanw", "false_support_wrongcap"]):
    print("\n" + "variant".ljust(23), *[c.replace("false_support", "fsup").replace("acc_decided", "accdec").rjust(13) for c in cols])
    for k, r in res.items(): print(k.ljust(23), *[f"{r[c][0]:.2f}±{r[c][1]:.2f}".rjust(13) for c in cols])
print("\ndifference [estimate, 95% low, 95% high]")
for k, d in diff.items(): print(k.ljust(34), "  ".join(f"{m} {v}" for m, v in d.items()))
