"""Train every verifier variant with several seeds. Uses only the training split; early stopping on its 15% dev part."""
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from torch import nn
from common import aurc, auc, device
from verifier import MODES, VARIANTS, Data, Verifier, decide, dev_split, predict

ap = argparse.ArgumentParser(); ap.add_argument("--data", type=Path, required=True); ap.add_argument("--ex", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--variants", nargs="+", default=list(VARIANTS)); ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--batch", type=int, default=256); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--patience", type=int, default=3); ap.add_argument("--device", default=device())
a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); D = Data(a.data, a.ex, a.device); tr, dv = dev_split(D)
for name in a.variants:
    C, image, archive, mix = VARIANTS[name]; probs = [mix.get(m, 0) for m in MODES]
    for seed in range(a.seeds):
        f = a.out / f"{name}_s{seed}.pt"
        if f.exists(): continue
        torch.manual_seed(seed); g = np.random.default_rng(seed); net = Verifier(C, image, archive).to(a.device); steps = a.epochs * (len(tr) // a.batch + 1)
        opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=.1); best, bad, hist, t = (1e9, None), 0, [], time.time()
        for ep in range(a.epochs):
            net.train(); tot = 0
            for ids in np.array_split(g.permutation(tr), len(tr) // a.batch + 1):
                mode = g.choice(len(MODES), len(ids), p=probs); y = D.y[ids].copy()
                if C == 3: y[np.isin(mode, (1, 2)) | ~D.suff[ids]] = 2
                loss = nn.functional.cross_entropy(net(D.batch(ids, mode)), torch.as_tensor(y, device=a.device), label_smoothing=.05)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step(); tot += loss.item() * len(ids)
            s, lab, conf = decide(predict(net, D, dv)); m = dict(epoch=ep, loss=round(tot / len(tr), 4), dev_auc=round(auc(s, D.y[dv]), 2), dev_aurc=round(aurc(conf, lab == D.y[dv]), 2)); hist.append(m)
            if m["dev_aurc"] < best[0]: best, bad = (m["dev_aurc"], {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}), 0
            else: bad += 1
            if bad >= a.patience: break
        torch.save(dict(state=best[1], variant=name, seed=seed, history=hist, args={k: str(v) for k, v in vars(a).items()}), f)
        print(name, seed, "best dev", min(hist, key=lambda h: h["dev_aurc"]), "epochs", len(hist), f"{time.time() - t:.0f}s", "params", sum(p.numel() for p in net.parameters()), flush=True)
