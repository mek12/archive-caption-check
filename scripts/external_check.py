"""Small out-of-domain probe: 9 Wikimedia Commons photos, each with its true name and one wrong name, checked against both archives.
The names were fixed before any verdict was seen. Nine photos are far too few for a rate; this only shows whether trouble exists."""
import json, os, sys
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1"); sys.path.insert(0, str(Path(__file__).parent))
from engine import Checker

Q = [("1a259df58d1b", "{} on state visit in Turkey", "Dmitry Medvedev", "Mike Pence"), ("a5feb4477507", "{} on state visit in Turkey", "Dmitry Medvedev", "Jim Mattis"), ("d8da0e850e50", "{} meets with a defense minister in Ankara", "Jim Mattis", "Dmitry Medvedev"),
     ("c5f9a9136683", "{} meets with a defense minister in Ankara", "Jim Mattis", "Mike Pence"), ("397dd6f56662", "{} during the welcoming ceremony in Ankara", "Bronisław Komorowski", "Dmitry Medvedev"), ("cf508cf21ad8", "{} during the welcoming ceremony in Ankara", "Bronisław Komorowski", "Jim Mattis"),
     ("8cc9d7ffa360", "{} at a joint press conference in Ankara", "Mike Pence", "Dmitry Medvedev"), ("71749ea587b9", "{} at a joint press conference in Ankara", "Mike Pence", "Dmitry Medvedev"), ("c8a6024135e6", "{} met with a president in Antalya", "Ilham Aliyev", "Jim Mattis")]
out = {}
for arch, data in (("large_archive_53077", "data/dgm4/full"), ("mini_archive_52", "examples/mini")):
    if not Path(data, "img.npy").exists(): continue
    C = Checker(data, "models/v2", "demo/config.json", "examples/mini"); out[arch] = []
    for i, t, a, b in Q:
        im = C.photo(f"mini/photos/wikimedia/{i}.jpg")
        for name, truth in ((a, "supported"), (b, "conflict")):
            q = next((q for q in C.check(im, t.format(name))["results"] if q["entity"] == name), None)
            out[arch].append(dict(photo=i, name=name, truth=truth, robust=q and q["verdict"], robust_confidence=q and q["confidence"], standard=q and q["standard"]["verdict"], records=q and q["records_naming_entity"]))
    for truth in ("supported", "conflict"): L = [x["robust"] for x in out[arch] if x["truth"] == truth]; print(arch, "truth", truth, {v: L.count(v) for v in set(L)})
Path("results/external_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
for x in out.get("large_archive_53077", []): print(x)
