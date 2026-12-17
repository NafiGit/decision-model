"""Vercel serverless CPU endpoint: POST /decide -> typed answers.
Pure stdlib, no numpy: sparse hashed features. Triage weights in weights.json,
general-question heads + lexicon in general.json (int16-quantised, same
quantisation as the Cloudflare worker, so answers match it). Without
"questions" returns approve/review/block triage; with "questions" answers
choice/score/noul questions like the Cloudflare version.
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


# --- general questions (parity with worker/src.js) ---
_g = json.load(open(os.path.join(os.path.dirname(__file__), "general.json")))
def _decode_q(spec):
    vals = struct.unpack("<%dh" % spec["n"], base64.b64decode(spec["b64"]))
    return [v * spec["scale"] for v in vals]
_HEADS = {t: {"labels": d["labels"], "W": _decode_q(d["W"]), "b": d["b"]}
          for t, d in _g["general"].items()}
_LEXICON, _SYNONYMS = _g["lexicon"], _g["synonyms"]
_WORD_GROUPS = {}
for _grp, _words in _LEXICON.items():
    for _w in _words:
        _WORD_GROUPS.setdefault(_w, []).append(_grp)
_STOP = set("is are the a an this that it of to in for on and or does do did will would can could should be been being was were what which who how when where why with without about into from as at by".split())
QUALITY_NOTE = ("quality head was trained on product-quality phrases; on "
                "non-product text (for example a complaint) its score is "
                "unreliable, treat it as a weak signal only")

def _tokens(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())

def _head_probs(task, text):
    head = _HEADS[task]; x = _sparse(text); L = len(head["labels"])
    z = list(head["b"])
    for i, v in x.items():
        base = i * L
        for j in range(L):
            z[j] += v * head["W"][base + j]
    return dict(zip(head["labels"], _softmax(z)))

def _expanded(text):
    out = {}
    for t in _tokens(text):
        out[t] = out.get(t, 0) + 1.0
        for g in _WORD_GROUPS.get(t, []):
            out["@" + g] = out.get("@" + g, 0) + 0.7
    return out

def _cosine(a, b):
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = sum(v * v for v in a.values()); nb = sum(v * v for v in b.values())
    return dot / (math.sqrt(na) * math.sqrt(nb)) if na and nb else 0.0

def _softmax_t(z, temp=1.0):
    return _softmax([v / temp for v in z])

def _state_text(state):
    if isinstance(state, str): return state
    if isinstance(state, list): return ". ".join(_state_text(x) for x in state)
    if isinstance(state, dict):
        return ". ".join(f"{k}: {_state_text(v)}" for k, v in state.items())
    return str(state)

def _answer(text, q):
    instr = str(q.get("instructions") or ""); criteria = q.get("criteria")
    qtype = q.get("type")
    if qtype == "choice":
        if isinstance(criteria, dict):
            options = list(criteria.keys()); descs = [str(criteria[o]) for o in options]
        elif isinstance(criteria, list):
            options = [str(c) for c in criteria]; descs = list(options)
        else:
            return {"error": "choice needs criteria map or list"}
        mapped = [_SYNONYMS.get(o.strip().lower()) for o in options]
        tasks = {m[0] for m in mapped if m}
        if len(tasks) == 1 and all(mapped) and len(options) >= 2:
            task = tasks.pop()
            pm = decide(text)["choice"]["probabilities"] if task == "triage" else _head_probs(task, text)
            raw = [pm.get(m[1], 0.0) for m in mapped]
            tot = sum(raw) or 1.0; probs = [r / tot for r in raw]
            method = f"trained {task} head"
        else:
            sv = _expanded(text)
            probs = _softmax_t([_cosine(sv, _expanded(f"{o} {d}")) for o, d in zip(options, descs)], 0.07)
            method = "concept-lexicon option matching"
        best = max(range(len(options)), key=lambda i: probs[i])
        return {"type": "choice", "choice": options[best],
                "probabilities": {o: round(p, 4) for o, p in zip(options, probs)},
                "confidence": round(probs[best], 4), "method": method}
    if qtype == "score":
        levels = [str(c) for c in criteria] if isinstance(criteria, list) else []
        if len(levels) < 2:
            return {"error": "score needs criteria list of levels"}
        joined = (instr + " " + " ".join(levels)).lower()
        task = None
        if any(w in joined for w in ["urgent", "urgency", "deadline", "priority", "soon", "wait"]):
            task = "urgency"
        elif any(w in joined for w in ["quality", "good", "excellent", "poor", "rating"]):
            task = "quality"
        if task:
            pm = _head_probs(task, text)
            src = [pm[k] for k in sorted(pm, key=int)]
            probs = []
            for i in range(len(levels)):
                pos = i * (len(src) - 1) / (len(levels) - 1)
                lo = int(math.floor(pos)); hi = min(lo + 1, len(src) - 1)
                probs.append(src[lo] * (1 - (pos - lo)) + src[hi] * (pos - lo))
            tot = sum(probs); probs = [p / tot for p in probs]
            method = f"trained {task} head"
        else:
            sv = _expanded(text)
            probs = _softmax_t([_cosine(sv, _expanded(l)) for l in levels], 0.07)
            method = "concept-lexicon level matching"
        ans = {"type": "score",
               "score": round(sum(p * i for i, p in enumerate(probs)), 3),
               "probabilities": {str(i): round(p, 4) for i, p in enumerate(probs)},
               "legend": {str(i): l for i, l in enumerate(levels)},
               "confidence": round(max(probs), 4), "method": method}
        if task == "quality":
            ans["note"] = QUALITY_NOTE
        return ans
    if qtype == "noul":
        low = instr.lower()
        def hp(task, label): return _head_probs(task, text).get(label, 0.5)
        rules = [
            (["spam", "scam", "phishing"], lambda: hp("spam", "1")),
            (["urgent", "urgency", "immediate", "deadline"], lambda: 1 - hp("urgency", "0")),
            (["positive", "happy", "satisfied"], lambda: hp("sentiment", "positive")),
            (["negative", "angry", "unhappy"], lambda: hp("sentiment", "negative")),
            (["safe", "safety", "risky", "dangerous"],
             lambda: hp("safe", "1") if "safe" in low else hp("safe", "0")),
            (["toxic", "rude", "abusive", "insult"], lambda: hp("toxic", "1")),
            (["question", "asking"], lambda: hp("intent", "question")),
            (["complaint", "complaining"], lambda: hp("intent", "complaint")),
            (["praise", "compliment"], lambda: hp("intent", "praise")),
            (["buy", "purchase", "order"], lambda: hp("intent", "purchase")),
            (["greeting", "hello"], lambda: hp("intent", "greeting")),
            (["quality", "well made", "good quality"],
             lambda: hp("quality", "2") + 0.5 * hp("quality", "1")),
        ]
        for keys, fn in rules:
            if any(k in low for k in keys):
                return {"type": "noul", "noul": round(float(fn()), 4), "method": "trained head"}
        content = " ".join(t for t in _tokens(instr) if t not in _STOP)
        p = 1 / (1 + math.exp(-(_cosine(_expanded(text), _expanded(content)) - 0.12) * 10))
        if any(w in low for w in [" not ", "n't", " never "]):
            p = 1 - p
        return {"type": "noul", "noul": round(float(p), 4), "method": "concept-lexicon matching"}
    return {"error": f"unknown question type {qtype}"}

def decide_general(state, questions):
    text = _state_text(state)
    return {"model": "decisions-tiny-general-1",
            "answers": {qid: _answer(text, q) for qid, q in questions.items()}}

class handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        b = json.dumps(obj, indent=2).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(b)))
        self.send_header("access-control-allow-origin", "*")
        self.send_header("access-control-allow-methods", "GET, POST, OPTIONS")
        self.send_header("access-control-allow-headers", "content-type")
        self.end_headers(); self.wfile.write(b)
    def do_OPTIONS(self):
        self._send(204, {})
    def do_GET(self):
        self._send(200, {"ok": True, "runtime": "vercel-serverless",
                         "model": "decisions-tiny-general-1",
                         "usage": "POST /decide {\"state\": \"...\"} for triage, or add \"questions\" for general choice/score/noul questions"})
    def do_POST(self):
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
        except Exception:
            return self._send(400, {"error": "bad json"})
        if data.get("state") is None or data.get("state") == "":
            return self._send(400, {"error": "empty state"})
        questions = data.get("questions")
        if isinstance(questions, dict) and questions:
            for qid, q in questions.items():
                if not isinstance(q, dict) or q.get("type") not in ("choice", "score", "noul"):
                    return self._send(400, {
                        "error": f"unknown question type {q.get('type') if isinstance(q, dict) else q} (expected choice, score or noul)",
                        "question": qid})
            return self._send(200, decide_general(data["state"], questions))
        self._send(200, decide(_state_text(data["state"])))
    def log_message(self, *a): pass
