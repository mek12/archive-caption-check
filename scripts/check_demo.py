"""Check the local demo: run its examples, compare its verdicts with the server's saved test cases, and measure latency and memory."""
import json, os, resource, sys, time
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1"); sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, torch
from engine import Checker

t0 = time.perf_counter(); C = Checker("data/dgm4/full", "models/v2", "demo/config.json"); load = time.perf_counter() - t0
for x in json.load(open("demo/examples.json")):
    r = C.check(C.photo(x["photo"]), x["caption"], x.get("remove_evidence", False), x.get("degrade", "none"), x.get("wrong_record", False)); print("\n" + x["title"], "|", x["caption"])
    for q in r["results"]: print(f"   {q['entity']:20s} {q['verdict']:14s} {q['confidence']:.3f} {q['reason']:15s} standard: {q['standard']['verdict']} {q['standard']['confidence']:.3f}")
cases = json.load(open("results/cases_test.json")); L = [x for p in cases["demo_pairs"][:30] for x in p] + cases["random_errors"]; same, gap, ms, missed, diff = 0, [], [], 0, []
for x in L:
    r = C.check(C.photo(x["image"]), x["caption"]); ms.append(r["ms"]); q = next((q for q in r["results"] if q["entity"].strip() == x["entity"].strip()), None)
    if q is None: missed += 1; continue
    same += q["verdict"] == x["predicted"]; gap.append(abs(q["confidence"] - x["confidence"]))
    if q["verdict"] != x["predicted"]: diff.append((x["entity"], x["predicted"], x["confidence"], q["verdict"], q["confidence"]))
n = len(L) - missed; lat = {k: dict(median=float(np.median([m[k] for m in ms])), p95=float(np.percentile([m[k] for m in ms], 95))) for k in ms[0]}
out = dict(device=C.dev, cases=len(L), entity_not_detected=missed, same_verdict=same, compared=n, confidence_gap_median=round(float(np.median(gap)), 4), confidence_gap_max=round(float(max(gap)), 4), load_seconds=round(load, 1), latency_ms=lat,
           peak_rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), mps_driver_gb=round(torch.mps.driver_allocated_memory() / 1e9, 2) if C.dev == "mps" else None)
Path("results/demo_check.json").write_text(json.dumps(out, indent=1)); print("\n", json.dumps(out)); print("different verdicts:", *diff, sep="\n  ")
