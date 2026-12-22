"""Write demo/config.json. Each ensemble's threshold is the confidence that decides 60% of the validation claims."""
import json
import numpy as np
Z = np.load("results/val_v3.npz"); out = {}
for v in ("robust", "standard"):
    s = np.mean([Z[f"{v}__{i}__intact__score"] for i in range(5)], 0)
    out[v] = dict(threshold=round(float(np.quantile(np.maximum(s, 1 - s), .4)), 4), checkpoints=[f"{v}_s{i}.pt" for i in range(5)])
json.dump(dict(models=out, coverage=.6), open("demo/config.json", "w"), indent=1); print(out)
