"""Degrade query photos, retrieve evidence again and measure how the verifiers react. Thresholds come from clean dev data."""
import argparse, io, json, subprocess, sys, zipfile
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from common import MODEL, MODEL_REV, accuracy_at, auc, aurc, device, read_jsonl, write_jsonl
from verifier import VARIANTS, Data, Verifier, decide, dev_split, predict

ap = argparse.ArgumentParser(); ap.add_argument("--data", type=Path, required=True); ap.add_argument("--ex", type=Path, required=True); ap.add_argument("--models", type=Path, required=True); ap.add_argument("--dgm4", type=Path, default=Path("data/dgm4"))
ap.add_argument("--split", default="val"); ap.add_argument("--photos", type=int, default=1500); ap.add_argument("--coverage", type=float, default=.6); ap.add_argument("--variants", nargs="+", default=["robust", "standard", "no_archive"]); ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args(); dev = device(); D = Data(a.data, a.ex, dev); _, dv = dev_split(D)


def jpeg(im):
    b = io.BytesIO(); im.resize((96, 96)).save(b, "JPEG", quality=15); return Image.open(b).convert("RGB").resize(im.size)
def banner(im):
    im = im.copy(); w, h = im.size; d = ImageDraw.Draw(im); d.rectangle([0, int(.72 * h), w, h], fill=(170, 20, 25)); d.text((int(.05 * w), int(.8 * h)), "BREAKING NEWS  LIVE COVERAGE", fill="white"); return im
def crop(im): w, h = im.size; return im.crop((int(.25 * w), int(.2 * h), int(.85 * w), int(.8 * h)))
C = {"clean": lambda i: i, "blur": lambda i: i.filter(ImageFilter.GaussianBlur(max(i.size) / 60)), "low_quality_jpeg": jpeg, "crop": crop, "news_banner": banner, "dark": lambda i: ImageEnhance.Brightness(i).enhance(.2), "mirror": lambda i: i.transpose(Image.FLIP_LEFT_RIGHT), "blank_photo": lambda i: Image.new("RGB", i.size, (128, 128, 128))}
ids = np.flatnonzero(D.split == a.split)[: 2 * a.photos]; sub = a.out.parent / f"robustness_{a.split}"; sub.mkdir(parents=True, exist_ok=True); rows = read_jsonl(a.data / "rows.jsonl")
write_jsonl(sub / "examples.jsonl", [D.ex[i] for i in ids])
for k in ("cap", "mask", "ent"): np.save(sub / f"ex_{k}.npy", np.load(a.ex / f"ex_{k}.npy")[ids])
Z = {}
def photo(p):
    p = p.split("/"); f = a.dgm4 / "/".join(p[1:])
    if f.exists(): return Image.open(f).convert("RGB")
    if p[2] not in Z: z = zipfile.ZipFile(a.dgm4 / f"origin/{p[2]}.zip"); Z[p[2]] = z, {"/".join(n.split("/")[-3:]): n for n in z.namelist()}
    z, names = Z[p[2]]; return Image.open(io.BytesIO(z.read(names["/".join(p[-3:])]))).convert("RGB")
from transformers import AutoModel, AutoProcessor
enc = AutoModel.from_pretrained(MODEL, revision=MODEL_REV, dtype=torch.float32 if dev == "cpu" else torch.float16).to(dev).eval(); pr = AutoProcessor.from_pretrained(MODEL, revision=MODEL_REV, use_fast=True).image_processor; base = np.load(a.data / "img.npy")
nets = {}
for v in a.variants:
    for f in sorted(a.models.glob(f"{v}_s*.pt")):
        k = torch.load(f, map_location=dev, weights_only=True); c, im, ar, _ = VARIANTS[v]; n = Verifier(c, im, ar).to(dev); n.load_state_dict(k["state"]); thr = accuracy_at(decide(predict(n, D, dv))[2], np.ones(len(dv)), a.coverage)[1]; nets.setdefault(v, []).append((n, thr))
res = {}; un = D.row[ids[::2]]
for c, fn in C.items():
    E = base.copy()
    with torch.inference_mode():
        for b in range(0, len(un), 64):
            x = pr([fn(photo(rows[r]["image"])).resize((256, 256), Image.BILINEAR) for r in un[b:b + 64]], return_tensors="pt")["pixel_values"]; E[un[b:b + 64]] = torch.nn.functional.normalize(enc.get_image_features(pixel_values=x.to(dev, enc.dtype)).float(), dim=-1).cpu().numpy()
    np.save(sub / "img_q.npy", E); subprocess.run([sys.executable, str(Path(__file__).parent / "build_evidence.py"), "--data", a.data, "--ex", sub, "--img", sub / "img_q.npy", "--name", "ev"], check=True, stdout=subprocess.DEVNULL)
    S = Data(a.data, sub, dev, "ev", sub / "img_q.npy"); al = np.arange(len(ids)); res[c] = {"similarity_to_clean": round(float((E[un] * base[un]).sum(1).mean()), 3)}
    for v, L in nets.items():
        M = []
        for n, thr in L: s, l, q = decide(predict(n, S, al)); on = q >= thr; M.append([auc(s, S.y), aurc(q, l == S.y), 100 * on.mean(), 100 * (l == S.y)[on].mean() if on.any() else float("nan")])
        res[c][v] = {k: [round(float(m), 2), round(float(s), 2)] for k, m, s in zip(("auc", "aurc", "decided", "acc_decided"), np.mean(M, 0), np.std(M, 0, ddof=1) if len(M) > 1 else np.zeros(4))}
    print(c, json.dumps(res[c]), flush=True)
(sub / "img_q.npy").unlink(); a.out.write_text(json.dumps(dict(split=a.split, photos=len(un), target_coverage=a.coverage, results=res), indent=1))
