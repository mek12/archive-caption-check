"""Local demo server: python demo/app.py (DGM4 archive) or python demo/app.py --mini (small public example). Opens on http://127.0.0.1:8765"""
import argparse, base64, io, json, os, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
from PIL import Image
from engine import DEGRADE, Checker

ap = argparse.ArgumentParser(); ap.add_argument("--data", default=ROOT / "data/dgm4/full"); ap.add_argument("--models", default=ROOT / "models/v2"); ap.add_argument("--config", default=ROOT / "demo/config.json")
ap.add_argument("--dgm4", default=ROOT / "data/dgm4"); ap.add_argument("--examples", default=ROOT / "demo/examples.json"); ap.add_argument("--mini", action="store_true", help="use the small public example instead of DGM4"); ap.add_argument("--port", type=int, default=8765); a = ap.parse_args()
if a.mini: a.data = a.dgm4 = ROOT / "examples/mini"; a.examples = ROOT / "examples/mini/examples.json"
print("loading models...", flush=True); C = Checker(a.data, a.models, a.config, a.dgm4); LOCK = threading.Lock(); EX = json.loads(Path(a.examples).read_text()); PATHS = {r["image"] for r in C.A.rows}
C.check(Image.new("RGB", (64, 64)), "Barack Obama visits Berlin")  # warm-up


class H(BaseHTTPRequestHandler):
    def send(self, body, kind="application/json", code=200):
        body = body if isinstance(body, bytes) else json.dumps(body).encode(); self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/": return self.send((ROOT / "demo/index.html").read_bytes(), "text/html; charset=utf-8")
        if u.path == "/examples": return self.send(EX)
        if u.path == "/photo":
            p = parse_qs(u.query).get("p", [""])[0]
            if p not in PATHS: return self.send({"error": "unknown photo"}, code=404)
            with LOCK: im = C.photo(p)
            im.thumbnail((900, 900)); b = io.BytesIO(); im.save(b, "JPEG", quality=88); return self.send(b.getvalue(), "image/jpeg")
        self.send({"error": "not found"}, code=404)

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > 25_000_000: return self.send({"error": "The photo is too large (25 MB limit)."}, code=413)
            q = json.loads(self.rfile.read(n)); cap = str(q.get("caption", "")).strip()[:600]
            if not cap: return self.send({"error": "Enter a caption."}, code=400)
            if q.get("photo") in PATHS:
                with LOCK: im = C.photo(q["photo"])
            elif q.get("upload"): im = Image.open(io.BytesIO(base64.b64decode(q["upload"].split(",")[-1])))
            else: return self.send({"error": "Choose a photo."}, code=400)
            with LOCK: self.send(C.check(im, cap, bool(q.get("remove_evidence")), q.get("degrade") if q.get("degrade") in DEGRADE else "none", bool(q.get("wrong_record"))))
        except Exception as e: self.send({"error": f"Could not check this input: {type(e).__name__}"}, code=400)

    def log_message(self, *x): pass


print(f"ready: http://127.0.0.1:{a.port}", flush=True); ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
