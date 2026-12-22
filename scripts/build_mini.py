"""Build the small public example from openly licensed Wikimedia Commons photos (run once by the author).

Photos are resized to at most 480 px. Attribution is kept in examples/mini/ATTRIBUTION.csv."""
import argparse, csv, json, re
from pathlib import Path
import numpy as np, torch
from PIL import Image
from transformers import pipeline
from common import NER, NER_REV, TextEncoder, device

ap = argparse.ArgumentParser(); ap.add_argument("--source", type=Path, default=Path("data/pilot")); ap.add_argument("--out", type=Path, default=Path("examples/mini")); ap.add_argument("--n", type=int, default=80); a = ap.parse_args()
(a.out / "photos/wikimedia").mkdir(parents=True, exist_ok=True); ner = pipeline("ner", model=NER, revision=NER_REV, aggregation_strategy="first", device=device()); rows = []
for r in map(json.loads, open(a.source / "archive.jsonl")):
    t = " ".join(re.sub(r"<[^>]+>", " ", r["description"]).split()); t = re.split(r"(?<=[a-z\)])\. (?=[A-Z])", t)[0][:220]
    if not t.isascii() and sum(ord(c) > 0x24F for c in t): continue
    e = [dict(t=x["entity_group"], s=int(x["start"]), e=int(x["end"]), w=t[x["start"]:x["end"]]) for x in ner(t) if x["entity_group"] in ("PER", "LOC") and x["score"] > .9 and x["end"] - x["start"] >= 4]
    if e and len(t.split()) >= 6 and re.search(r"\b(the|of|in|at|with|and|during)\b", t): rows.append(dict(id=r["id"], image=f"mini/photos/wikimedia/{r['id']}.jpg", text=t, split="train", ents=e, meta=r))
rows.sort(key=lambda x: (-any(e["t"] == "PER" and " " in e["w"] for e in x["ents"]), x["id"])); rows = rows[:a.n]; enc = TextEncoder(); V = []
for r in rows:
    im = Image.open(a.source / f"images/{r['id']}.jpg").convert("RGB"); im.thumbnail((480, 480)); p = a.out / "photos/wikimedia" / f"{r['id']}.jpg"; im.save(p, quality=85)
    with torch.inference_mode():
        x = enc.p.image_processor([Image.open(p).convert("RGB").resize((256, 256), Image.BILINEAR)], return_tensors="pt")["pixel_values"].to(enc.dev, enc.m.dtype); V.append(torch.nn.functional.normalize(enc.m.get_image_features(pixel_values=x).float(), dim=-1)[0].cpu().numpy())
np.save(a.out / "img.npy", np.stack(V)); np.save(a.out / "txt.npy", enc([r["text"] for r in rows]))
with open(a.out / "ATTRIBUTION.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["file", "title", "author", "license", "license_url", "source", "changes"])
    for r in rows: m = r["meta"]; w.writerow([r["id"] + ".jpg", m["title"], re.sub(r"<[^>]+>", "", m["author"]).strip(), m["license"], m["license_url"], m["page_url"], "resized"])
with open(a.out / "rows.jsonl", "w") as f: f.writelines(json.dumps({k: v for k, v in r.items() if k != "meta"}, ensure_ascii=False) + "\n" for r in rows)
print(len(rows), "photos")
