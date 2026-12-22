"""Extract person/place entities from genuine DGM4 pairs, build single-entity swaps and compute SigLIP2 embeddings.

Images are read from an extracted folder or directly from the zip files."""
import argparse, io, json, random, re, time, zipfile
from pathlib import Path
import numpy as np, torch
from PIL import Image
from transformers import AutoModel, AutoProcessor, pipeline

a = argparse.ArgumentParser(); a.add_argument("--dgm4", type=Path, default=Path("data/dgm4"))
a.add_argument("--out", type=Path, default=Path("data/dgm4/pilot")); a.add_argument("--n-train", type=int, default=14000)
a.add_argument("--seed", type=int, default=42); a.add_argument("--splits", nargs="+", default=["train", "val"]); a.add_argument("--embed-only", action="store_true"); a.add_argument("--limit", type=int, default=0); a.add_argument("--workers", type=int, default=0)
a = a.parse_args(); a.out.mkdir(parents=True, exist_ok=True); rng = random.Random(a.seed); dev = "cuda:0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
from common import MODEL as M, MODEL_REV, NER, NER_REV

rows = []
for s in a.splits:
    seen = {}
    for x in json.load(open(a.dgm4 / f"metadata/{s}.json")):
        if x["fake_cls"] == "orig": seen.setdefault(x["image"], dict(id=x["id"], image=x["image"], text=x["text"], split=s))
    v = list(seen.values()); rows += v[:a.limit] if a.limit else v
print("pairs", len(rows), flush=True)

# 1) Named entities
f = a.out / "rows.jsonl"
if f.exists() and sum(1 for _ in f.open()) == len(rows): rows = [json.loads(l) for l in f.open()]
else:
    ner = pipeline("ner", model=NER, revision=NER_REV, aggregation_strategy="first", device=dev); t = time.time()
    for r, es in zip(rows, ner([r["text"] for r in rows], batch_size=64)):
        r["ents"] = [dict(t=e["entity_group"], s=int(e["start"]), e=int(e["end"]), w=r["text"][e["start"]:e["end"]])
                     for e in es if e["entity_group"] in ("PER", "LOC") and e["score"] > .9 and e["end"] - e["start"] >= 4]
    f.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows)); del ner; print("NER seconds", round(time.time() - t), flush=True)

m = AutoModel.from_pretrained(M, revision=MODEL_REV, dtype=torch.float32 if dev == "cpu" else torch.float16).to(dev).eval(); pr = AutoProcessor.from_pretrained(M, revision=MODEL_REV, use_fast=True)
norm = lambda v: torch.nn.functional.normalize(v.float(), dim=-1).cpu().numpy().astype("float32")
@torch.inference_mode()
def text_emb(T, bs=128):
    out = []
    for i in range(0, len(T), bs):
        b = pr(text=[t.lower() for t in T[i:i + bs]], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(dev)
        out.append(norm(m.get_text_features(**b)))
    return np.concatenate(out)

class DS(torch.utils.data.Dataset):
    def __init__(s): s.z = {}
    def __len__(s): return len(rows)
    def __getitem__(s, i):
        p = rows[i]["image"].split("/"); src = p[2]; f = a.dgm4 / "/".join(p[1:])
        if f.exists(): return s.prep(f)                 # extracted folder
        if src not in s.z:
            z = zipfile.ZipFile(a.dgm4 / f"origin/{src}.zip"); s.z[src] = (z, {"/".join(n.split("/")[-3:]): n for n in z.namelist()})
        z, names = s.z[src]
        return s.prep(io.BytesIO(z.read(names["/".join(p[-3:])])))
    def prep(s, f): return pr.image_processor(Image.open(f).convert("RGB").resize((256, 256), Image.BILINEAR), return_tensors="pt")["pixel_values"][0]

def main():
    p = a.out / "img.npy"
    if not (p.exists() and len(np.load(p, mmap_mode="r")) == len(rows)):
        # Saved every 3,200 images; an interrupted run resumes from the missing parts.
        t, step, parts = time.time(), 3200, a.out / "img_parts"; parts.mkdir(exist_ok=True)
        for k in range(0, len(rows), step):
            q = parts / f"{len(rows)}_{k:06d}.npy"
            if q.exists(): continue
            dl = torch.utils.data.DataLoader(torch.utils.data.Subset(DS(), range(k, min(k + step, len(rows)))), batch_size=64, num_workers=a.workers)
            with torch.inference_mode(): v = np.concatenate([norm(m.get_image_features(pixel_values=b.to(dev, m.dtype))) for b in dl])
            np.save(a.out / "tmp.npy", v); (a.out / "tmp.npy").rename(q); print("images", k + len(v), "/", len(rows), round(time.time() - t), "s", flush=True)
        np.save(p, np.concatenate([np.load(parts / f"{len(rows)}_{k:06d}.npy") for k in range(0, len(rows), step)]))
    p = a.out / "txt.npy"
    if not (p.exists() and len(np.load(p, mmap_mode="r")) == len(rows)): np.save(p, text_emb([r["text"] for r in rows]))
    T = np.load(p); print("base embeddings ready", flush=True)
    if a.embed_only: return

    # 2) Swap one entity with a same-type entity from a similar caption in the same split
    ex = []
    for s in ("train", "val"):
        pool = [i for i, r in enumerate(rows) if r["split"] == s and r["ents"]]; tp = T[pool]
        q = pool[:]; rng.shuffle(q); q = q[:a.n_train] if s == "train" else q
        for i in q:
            e = rng.choice(rows[i]["ents"]); low = rows[i]["text"].lower(); toks = set(re.findall(r"\w+", low))
            near = np.argpartition(-(tp @ T[i]), min(200, len(pool) - 1))[:200]
            c = [(g["w"], int(pool[j])) for j in near if pool[j] != i for g in rows[pool[j]]["ents"]
                 if g["t"] == e["t"] and not set(re.findall(r"\w+", g["w"].lower())) & toks]
            if not c: continue
            w, donor = rng.choice(c); t = rows[i]["text"]; put = lambda x: t[:e["s"]] + x + t[e["e"]:]
            mask = put("someone" if e["t"] == "PER" else "somewhere")
            ex += [dict(row=i, split=s, type=e["t"], ent=e["w"], cap=t, mask=mask, y=0, donor=-1), dict(row=i, split=s, type=e["t"], ent=w, cap=put(w), mask=mask, y=1, donor=donor)]
    (a.out / "examples.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ex))
    for k in ("cap", "mask", "ent"): np.save(a.out / f"ex_{k}.npy", text_emb([x[k] for x in ex]))
    print("examples", len(ex), {s: sum(x["split"] == s for x in ex) for s in ("train", "val")}, flush=True)
    for x in ex[-8:]: print(x["y"], x["type"], x["ent"], "|", x["cap"][:140])
main()
