"""Vercel serverless CPU endpoint: POST /decide {"state": "..."} -> typed answers.
Pure stdlib, no numpy: sparse hashed features, weights in weights.json (exported
from artifacts/model.npz, rounded to 6dp; parity-tested against decision_model.py).
"""
import base64, hashlib, json, math, os, re, struct
from http.server import BaseHTTPRequestHandler

CHOICES = ["approve", "review", "block"]
SCORE_LEVELS = ["can wait", "this week", "today", "right now"]
DIM = 2048
_raw = json.load(open(os.path.join(os.path.dirname(__file__), "weights.json")))

def _decode(spec):
    rows, cols = (spec["shape"] + [1])[:2]
    vals = struct.unpack("<%dh" % (rows * cols), base64.b85decode(spec["data"]))
    s = spec["scale"]
    if len(spec["shape"]) == 1:
        return [v * s for v in vals]
    return [[vals[r * cols + c] * s for c in range(cols)] for r in range(rows)]

_W = {"Wc": _decode(_raw["Wc"]), "Ws": _decode(_raw["Ws"]), "Wn": _decode(_raw["Wn"]),
      "bc": _raw["bc"], "bs": _raw["bs"], "bn": _raw["bn"]}

def _sparse(text):
    toks = re.findall(r"[a-z0-9]+", text.lower())
    feats = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
    x = {}
    for f in feats:
        h = int(hashlib.md5(f.encode()).hexdigest(), 16)
        x[h % DIM] = x.get(h % DIM, 0.0) + (1.0 if (h >> 8) % 2 == 0 else -1.0)
    n = math.sqrt(sum(v * v for v in x.values()))
    return {k: v / n for k, v in x.items()} if n else x

def _softmax(z):
    m = max(z); e = [math.exp(v - m) for v in z]; s = sum(e)
    return [v / s for v in e]

def decide(state):
    x = _sparse(state)
    zc = list(_W["bc"]); zs = list(_W["bs"]); zn = _W["bn"]
    for i, v in x.items():
        wc, ws = _W["Wc"][i], _W["Ws"][i]
        for j in range(3): zc[j] += v * wc[j]
        for j in range(4): zs[j] += v * ws[j]
        zn += v * _W["Wn"][i]
    pc, ps = _softmax(zc), _softmax(zs)
    pn = 1 / (1 + math.exp(-zn))
    best = max(range(3), key=lambda j: pc[j])
    return {
        "choice": {"choice": CHOICES[best],
                   "probabilities": {c: round(p, 4) for c, p in zip(CHOICES, pc)},
                   "confidence": round(pc[best], 4)},
        "score": {"score": round(sum(p * i for i, p in enumerate(ps)), 3),
                  "probabilities": {str(i): round(p, 4) for i, p in enumerate(ps)},
                  "legend": {str(i): s for i, s in enumerate(SCORE_LEVELS)}},
        "noul": {"noul": round(pn, 4)},
    }

class handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        b = json.dumps(obj, indent=2).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(b)))
        self.send_header("access-control-allow-origin", "*")
        self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        self._send(200, {"ok": True, "runtime": "vercel-serverless", "model": "decisions-tiny-triage",
                         "usage": "POST /decide {\"state\": \"...\"} (triage only; general questions at https://decision-model.nissarnahfid.workers.dev/decide)"})
    def do_POST(self):
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
            if data.get("questions"):
                return self._send(400, {"error": "general questions are only on the Cloudflare version: https://decision-model.nissarnahfid.workers.dev/decide (this Vercel copy is triage-only)"})
            if not isinstance(data.get("state"), str):
                raise ValueError("state must be a string on this triage-only copy")
            state = data["state"].strip()
            if not state: raise ValueError("empty state")
        except Exception as e:
            return self._send(400, {"error": f"bad request: {e}"})
        self._send(200, decide(state))
    def log_message(self, *a): pass
