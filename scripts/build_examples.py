"""Build true/false caption pairs that differ in one person or place.

Replacements come from similar captions of the same split and are matched to the original on entity type,
name length and how often the name occurs in the archive, so that the wording alone gives little away."""
import argparse, collections, random
from pathlib import Path
import numpy as np
from common import Archive, TextEncoder, read_jsonl, words, write_jsonl

ap = argparse.ArgumentParser(); ap.add_argument("--data", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--splits", nargs="+", default=["train", "val"]); ap.add_argument("--n-train", type=int, default=20000)
ap.add_argument("--near", type=int, default=600); ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); rng = random.Random(a.seed)
A = Archive(a.data); rows, T = A.rows, np.load(a.data / "txt.npy")


def bucket(ent, skip):
    m = A.mention(ent); n = len(m) - int(skip in set(m.tolist()))
    return 0 if n == 0 else 1 if n < 5 else 2 if n < 50 else 3


ex, stats = [], collections.Counter()
for s in a.splits:
    pool = [i for i, r in enumerate(rows) if r["split"] == s and r["ents"]]; tp = T[pool]; q = pool[:]; rng.shuffle(q)
    if s == "train": q = q[:a.n_train]
    for i in q:
        e = rng.choice(rows[i]["ents"]); t = rows[i]["text"]; own = set(words(t)); me = A.mention(e["w"]); long = len(words(e["w"])) > 1
        be = bucket(e["w"], A.pos.get(i, -1)); near = np.argpartition(-(tp @ T[i]), min(a.near, len(pool) - 1))[:a.near]; cand = []
        for j in near:
            j = pool[j]
            if j == i: continue
            for g in rows[j]["ents"]:
                if g["t"] != e["t"] or (len(words(g["w"])) > 1) != long or set(words(g["w"])) & own: continue
                if bucket(g["w"], A.pos.get(j, -1)) != be: continue
                # names often seen together may both fit the photo (London/England, two leaders)
                if len(np.intersect1d(A.mention(g["w"]), me)) >= 3: continue
                cand.append((g["w"], j))
        if not cand: stats[f"{s}_no_match"] += 1; continue
        w, donor = rng.choice(cand); put = lambda x: t[:e["s"]] + x + t[e["e"]:]; mask = put("someone" if e["t"] == "PER" else "somewhere")
        base = dict(row=i, split=s, type=e["t"], true=e["w"], mask=mask)
        ex += [dict(base, ent=e["w"], cap=t, y=0, donor=-1), dict(base, ent=w, cap=put(w), y=1, donor=donor)]; stats[s] += 1
write_jsonl(a.out / "examples.jsonl", ex); enc = TextEncoder()
for k in ("cap", "mask", "ent"): np.save(a.out / f"ex_{k}.npy", enc([x[k] for x in ex]))
print("pairs per split", dict(stats), flush=True)
for x in ex[-6:]: print(x["y"], x["type"], x["ent"], "|", x["cap"][:130])
