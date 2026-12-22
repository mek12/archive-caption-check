"""Caption checker used by the demo: photo + caption in, one verdict per person or place out."""
import io, json, sys, time, zipfile
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageFilter
sys.path.insert(0, str(Path(__file__).parent))
from common import DUP, NER, NER_REV, Archive, TextEncoder, device, words
from verifier import VARIANTS, Verifier, decide

K = 8
DEGRADE = {"none": lambda i: i, "blur": lambda i: i.filter(ImageFilter.GaussianBlur(max(i.size) / 60)), "blank": lambda i: Image.new("RGB", i.size, (128, 128, 128))}


class Checker:
    def __init__(self, data, models, config, dgm4="data/dgm4"):
        from transformers import pipeline
        cfg = json.loads(Path(config).read_text()); self.dev = device(); self.dgm4 = Path(dgm4); self.zips = {}
        self.A = Archive(data); I, T = np.load(Path(data) / "img.npy", mmap_mode="r"), np.load(Path(data) / "txt.npy", mmap_mode="r")
        self.I, self.T = np.array(I[self.A.ids]), np.array(T[self.A.ids]); self.enc = TextEncoder()
        self.ner = pipeline("ner", model=NER, revision=NER_REV, aggregation_strategy="first", device=self.dev); self.nets = {}  # name: (threshold, networks)
        for name, c_ in cfg["models"].items(): self.nets[name] = c_["threshold"], [self.load(Path(models) / f) for f in c_["checkpoints"]]

    def load(self, path):
            k = torch.load(path, map_location=self.dev, weights_only=True); c, im, ar, _ = VARIANTS[k["variant"]]
            n = Verifier(c, im, ar).to(self.dev); n.load_state_dict(k["state"]); return n.eval()

    def photo(self, path):
        """Open a DGM4 photo from its folder or zip file."""
        p = path.split("/"); f = self.dgm4 / "/".join(p[1:])
        if f.exists(): return Image.open(f).convert("RGB")
        if p[2] not in self.zips:
            z = zipfile.ZipFile(self.dgm4 / f"origin/{p[2]}.zip"); self.zips[p[2]] = z, {"/".join(n.split("/")[-3:]): n for n in z.namelist()}
        z, names = self.zips[p[2]]; return Image.open(io.BytesIO(z.read(names["/".join(p[-3:])]))).convert("RGB")

    def entities(self, caption):
        return [dict(type=e["entity_group"], start=int(e["start"]), end=int(e["end"]), text=caption[e["start"]:e["end"]]) for e in self.ner(caption)
                if e["entity_group"] in ("PER", "LOC") and e["score"] > .9 and e["end"] - e["start"] >= 4]

    @torch.inference_mode()
    def embed(self, im):
        x = self.enc.p.image_processor([im.resize((256, 256), Image.BILINEAR)], return_tensors="pt")["pixel_values"].to(self.enc.dev, self.enc.m.dtype)
        return torch.nn.functional.normalize(self.enc.m.get_image_features(pixel_values=x).float(), dim=-1)[0].cpu().numpy()

    def plant(self, e, si, dead):
        """Wrong archive record: rewrite the closest usable photo's caption so that it names entity e."""
        want = set(words(e["text"]))
        for k in np.argsort(-si)[:400]:
            r = self.A.rows[self.A.ids[k]]
            for x in () if dead[k] else r["ents"]:
                if x["t"] == e["type"] and not want & set(words(x["w"])): return int(k), r["text"][:x["s"]] + e["text"] + r["text"][x["e"]:], r["text"]
        return None

    def record(self, k, si, names, plant=None):
        if plant and k == len(self.A.ids): r = self.A.rows[self.A.ids[plant[0]]]; return dict(caption=plant[1], original=plant[2], planted=True, source=r["image"].split("/")[2], image=r["image"], similarity=round(float(si[k]), 3), names_entity=True)
        r = self.A.rows[self.A.ids[k]]; return dict(caption=r["text"], source=r["image"].split("/")[2], image=r["image"], similarity=round(float(si[k]), 3), names_entity=bool(names))

    @torch.inference_mode()
    def check(self, im, caption, remove_evidence=False, degrade="none", wrong_record=False):
        t0 = time.perf_counter(); caption = " ".join(caption.split()); im = DEGRADE[degrade](im.convert("RGB")); blank = float(np.asarray(im.convert("L"), "float32").std()) < 4; ents = self.entities(caption); t1 = time.perf_counter(); q = self.embed(im); t2 = time.perf_counter(); res = []
        si = self.I @ q; dead0 = si >= DUP; copies = [self.record(k, si, False) for k in np.argsort(-si)[:3] if dead0[k]]
        if ents:
            masks = [caption[:e["start"]] + ("someone" if e["type"] == "PER" else "somewhere") + caption[e["end"]:] for e in ents]
            E = self.enc([caption] + masks + [e["text"] for e in ents]); n = len(ents); cap, M, N = E[0], E[1:n + 1], E[n + 1:]
            idx, f = np.full((n, 2 * K), -1), np.zeros((n, 2 * K, 4), "float32")
            AI, AT, plants = np.concatenate([self.I, np.zeros((n, 768), "float32")]), np.concatenate([self.T, np.zeros((n, 768), "float32")]), [None] * n; R = len(self.A.ids); SI = []
            for i, e in enumerate(ents):
                st, men, dead = self.T @ M[i], self.A.mention(e["text"]), dead0.copy()
                if remove_evidence: dead[men] = True
                if wrong_record: plants[i] = self.plant(e, si, dead)
                s1 = si
                if plants[i]:                      # the rewritten record replaces the original one, for this entity only
                    k = plants[i][0]; AI[R + i], AT[R + i] = self.I[k], self.enc([plants[i][1]])[0]; dead[k] = True
                    s1, st, dead, men = np.append(si, si[k]), np.append(st, AT[R + i] @ M[i]), np.append(dead, False), np.append(men, R)
                SI.append(s1)
                s = np.where(dead, -9, s1); vis = np.argpartition(-s, K)[:K]; vis = vis[np.argsort(-s[vis])]; c = men[~dead[men]]; c = c[np.argsort(-s1[c])][:K]
                for off, ids in ((0, vis), (K, c)): idx[i, off:off + len(ids)] = ids; f[i, off:off + len(ids)] = np.stack([s1[ids], st[ids], np.isin(ids, men), np.full(len(ids), off > 0)], 1)
            g, t = np.where(idx == R, R + np.arange(n)[:, None], np.maximum(idx, 0)), lambda x: torch.tensor(np.asarray(x, "float32"), device=self.dev)
            b = dict(q=t(np.repeat(q[None], n, 0)), cap=t(np.repeat(cap[None], n, 0)), mask=t(M), ent=t(N), ei=t(AI[g]), et=t(AT[g]), f=t(f), pad=torch.tensor(idx < 0, device=self.dev))
            named = f[:, :, 2].any(1); out = {}
            for name, (thr, nets) in self.nets.items():
                p = np.mean([torch.softmax(net(b).float(), -1).cpu().numpy() for net in nets], 0); _, lab, conf = decide(p)
                out[name] = [dict(verdict="cannot_verify" if blank or conf[i] < thr or not named[i] else "conflict" if lab[i] else "supported", leaning="conflict" if lab[i] else "supported", confidence=round(float(conf[i]), 3)) for i in range(n)]
            for i, e in enumerate(ents):
                v = out["robust"][i]; why = "blank" if blank else "no_record" if not named[i] else "low_confidence" if v["verdict"] == "cannot_verify" else "decided"; order = [j for j in [*range(K, 2 * K), *range(K)] if idx[i, j] >= 0]; seen, ev = set(), []
                for j in order:                    # two records naming the entity, then the closest other photos
                    k = int(idx[i, j])
                    if k in seen or (j >= K and sum(x["names_entity"] for x in ev) >= 2) or len(ev) >= 5: continue
                    seen.add(k); ev.append(self.record(k, SI[i], f[i, j, 2], plants[i]))
                res.append(dict(entity=e["text"], type="person" if e["type"] == "PER" else "place", start=e["start"], end=e["end"], **v, reason=why, standard=out.get("standard", [None] * n)[i], records_naming_entity=int((f[i, K:, 3] > 0).sum()), evidence=ev))
        return dict(caption=caption, results=res, archive_copies=copies, ms=dict(entities=round(1e3 * (t1 - t0)), photo=round(1e3 * (t2 - t1)), retrieval_and_verdict=round(1e3 * (time.perf_counter() - t2)), total=round(1e3 * (time.perf_counter() - t0))))
