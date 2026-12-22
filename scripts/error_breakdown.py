"""Author-side step: build shareable files from the full outputs. The results hold numbers, entity names and photo ids, but no captions.

Reads results/test_final.npz, results/cases_test.json and results/robustness_test/examples.jsonl (not in the repository because they quote DGM4).
Writes results/test_predictions.npz, results/error_breakdown.json and results/error_cases.json."""
import json
from pathlib import Path
import numpy as np
from common import Archive, read_jsonl, words

Z = np.load("results/test_final.npz"); keep = {"y": Z["y"].astype("int8"), "hit": Z["hit"]}
for v, n in (("robust", 5), ("standard", 5), ("no_archive", 5), ("text_only", 5), ("metadata_rule", 1)):
    for i in range(n):
        for q in ("label", "conf"): keep[f"{v}__{i}__{q}"] = Z[f"{v}__{i}__intact__{q}"].astype("int8" if q == "label" else "float32")
np.savez_compressed("results/test_predictions.npz", **keep)
ex = read_jsonl("results/robustness_test/examples.jsonl"); n = len(ex); A = Archive("data/dgm4/full"); y = Z["y"][:n]; assert [x["y"] for x in ex] == y.tolist()
thr = json.load(open("results/cases_test.json"))["threshold"]; cnt = np.array([len(A.mention(x["ent"])) for x in ex]); one = np.array([len(words(x["ent"])) == 1 for x in ex]); typ = np.array([x["type"] for x in ex])
S = np.mean([Z[f"robust__{i}__intact__score"][:n] for i in range(5)], 0); lab, conf = (S > .5).astype(int), np.maximum(S, 1 - S); on = (conf >= thr) & (cnt > 0); ok = lab == y; B = []
for group, name, m in (("Entity type", "person", typ == "PER"), ("Entity type", "place", typ == "LOC"), ("Name length", "one word", one), ("Name length", "several words", ~one), ("Archive captions with the name", "0", cnt == 0), ("Archive captions with the name", "1-4", (cnt > 0) & (cnt < 5)),
                       ("Archive captions with the name", "5-49", (cnt >= 5) & (cnt < 50)), ("Archive captions with the name", "50 or more", cnt >= 50), ("Claim", "true name", y == 0), ("Claim", "false name", y == 1)):
    B.append(dict(group=group, name=name, claims=int(m.sum()), accuracy_all=round(100 * ok[m].mean(), 1), decided=round(100 * on[m].mean(), 1), accuracy_decided=round(100 * ok[m & on].mean(), 1) if (m & on).any() else None))
json.dump(dict(claims=n, note="first 1,500 test photos, five-seed robust ensemble, clean archive", rows=B), open("results/error_breakdown.json", "w"), indent=1)
c = json.load(open("results/cases_test.json")); pub = {k: v for k, v in c.items() if not isinstance(v, list)}; pub["random_errors"] = [{k: x[k] for k in ("image", "entity", "true_entity", "type", "label", "predicted", "confidence")} for x in c["random_errors"]]
json.dump(pub, open("results/error_cases.json", "w"), indent=1, ensure_ascii=False)
for b in B: print(b)
p = [x for x in pub["random_errors"]]; print("sample: false name accepted", sum(x["label"] == "conflict" for x in p), "true name rejected", sum(x["label"] == "supported" for x in p), "one-word names among rejected", sum(x["label"] == "supported" and len(words(x["entity"])) == 1 for x in p))
