"""Small runnable example: checks six captions against 52 openly licensed photos and compares the verdicts with the recorded ones.

python scripts/run_mini.py      (first run downloads the two public encoders, about 2 GB)
Example 6 is a recorded error: the name is wrong, yet the model answers "supported"."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from engine import Checker

R = Path(__file__).resolve().parents[1]; C = Checker(R / "examples/mini", R / "models/v2", R / "demo/config.json", R / "examples/mini"); bad = 0
for x in json.loads((R / "examples/mini/examples.json").read_text()):
    r = C.check(C.photo(x["photo"]), x["caption"], x.get("remove_evidence", False), x.get("degrade", "none"), x.get("wrong_record", False)); name, want = x["expect"]
    q = next(q for q in r["results"] if q["entity"] == name); ok = q["verdict"] == want; bad += not ok
    print(f"{x['title']:40s} {name:17s} robust: {q['verdict']:14s} standard: {q['standard']['verdict']:14s} {r['ms']['total']:5d} ms  {'ok' if ok else 'DIFFERENT, expected ' + want}")
print("all verdicts match the recorded ones" if not bad else f"{bad} verdicts differ"); sys.exit(bool(bad))
