"""Freeze the demo settings and export test cases for failure analysis and demo examples (robust ensemble, clean archive)."""
import argparse, json
from pathlib import Path
import numpy as np, torch
from common import Archive, accuracy_at, device
from verifier import VARIANTS, Data, Verifier, decide, dev_split, predict

ap = argparse.ArgumentParser(); ap.add_argument("--data", type=Path, required=True); ap.add_argument("--ex", type=Path, required=True); ap.add_argument("--models", type=Path, required=True); ap.add_argument("--split", default="test")
ap.add_argument("--coverage", type=float, default=.6); ap.add_argument("--cases", type=Path, required=True); ap.add_argument("--config", type=Path, required=True); a = ap.parse_args()
dev = device(); D = Data(a.data, a.ex, dev); _, dv = dev_split(D); A = Archive(a.data); nets, files = [], sorted(a.models.glob("robust_s*.pt"))
for f in files: k = torch.load(f, map_location=dev, weights_only=True); c, im, ar, _ = VARIANTS[k["variant"]]; n = Verifier(c, im, ar).to(dev); n.load_state_dict(k["state"]); nets.append(n)
run = lambda ids, m="intact": decide(np.mean([predict(n, D, ids, m) for n in nets], 0)); thr = accuracy_at(run(dv)[2], np.ones(len(dv)), a.coverage)[1]
a.config.parent.mkdir(parents=True, exist_ok=True); a.config.write_text(json.dumps(dict(threshold=thr, coverage=a.coverage, checkpoints=[f.name for f in files]), indent=1))
te = np.flatnonzero(D.split == a.split); y = D.y[te]; _, lab, conf = run(te); on = (conf >= thr) & D.named[te]; rng = np.random.default_rng(0)


def case(i):
    x = D.ex[te[i]]; idx, f = D.idx["intact"][te[i]].cpu().numpy(), D.f["intact"][te[i]].cpu().numpy(); ev = []
    for j in [*range(8, 16), *range(8)]:
        if idx[j] >= 0 and len(ev) < 5 and not (j >= 8 and len(ev) >= 2): r = A.rows[A.ids[idx[j]]]; ev.append(dict(caption=r["text"], image=r["image"], similarity=round(float(f[j, 0]), 3), names_entity=bool(f[j, 2])))
    return dict(image=A.rows[x["row"]]["image"], caption=x["cap"], entity=x["ent"], true_entity=x["true"], type=x["type"], label="conflict" if x["y"] else "supported", predicted="cannot_verify" if not on[i] else "conflict" if lab[i] else "supported", confidence=round(float(conf[i]), 3), evidence=ev)


wrong = np.flatnonzero(on & (lab != y)); p = np.arange(0, len(te), 2); good = p[on[p] & on[p + 1] & (lab[p] == 0) & (lab[p + 1] == 1)]; good = good[np.argsort(-np.minimum(conf[good], conf[good + 1]))][:60]
out = dict(split=a.split, threshold=thr, decided_pct=round(100 * on.mean(), 2), accuracy_decided=round(100 * (lab == y)[on].mean(), 2), accuracy_all=round(100 * (lab == y).mean(), 2), wrong_total=len(wrong), wrong_false_support=int((y[wrong] == 1).sum()),
           random_errors=[case(i) for i in rng.choice(wrong, min(60, len(wrong)), replace=False)], demo_pairs=[[case(i), case(i + 1)] for i in good])
a.cases.write_text(json.dumps(out, indent=1, ensure_ascii=False)); print({k: v for k, v in out.items() if not isinstance(v, list)})
