"""General-purpose typed decisions: multi-task tiny heads + option matching.

API shape follows the Jev/SystemOne pattern seen in open examples
(jaredpalmer/kev, receptron/laya, mithril-lang/typed-decisions):
state + {id: choice|score|noul question} -> answers with probabilities,
questions answered independently, one softmax over the option list.

Honest scope: this is a tiny hashed-encoder model with heads trained on
synthetic data for common tasks (sentiment/topic/intent/spam/urgency/
quality/safety/toxicity) plus concept-lexicon matching for arbitrary
user-supplied options. It does not generalise like Jev.
"""
import json, math, re
import numpy as np
from decision_model import featurize, DIM
from general_data import SENTIMENT, TOPIC, INTENT, SPAM, URGENCY, QUALITY, SAFETY, TOXIC, gen_task, TASKS

# concept lexicon: group -> words (for option matching / synonym expansion)
LEXICON = {}
for name, table in [("sentiment", SENTIMENT), ("topic", TOPIC)]:
    for label, words in table.items():
        LEXICON[f"{name}:{label}"] = words
for label, phrases in INTENT.items():
    LEXICON[f"intent:{label}"] = sorted({w for p in phrases for w in p.split()})
for name, table in [("spam", SPAM), ("urgency", URGENCY), ("quality", QUALITY), ("safe", SAFETY), ("toxic", TOXIC)]:
    for k, phrases in table.items():
        LEXICON[f"{name}:{k}"] = sorted({w for p in phrases for w in p.split() if len(w) > 2})

SYNONYMS = {
 "positive": ("sentiment", "positive"), "pos": ("sentiment", "positive"), "happy": ("sentiment", "positive"),
 "negative": ("sentiment", "negative"), "neg": ("sentiment", "negative"), "unhappy": ("sentiment", "negative"),
 "neutral": ("sentiment", "neutral"),
 "technology": ("topic", "technology"), "tech": ("topic", "technology"), "software": ("topic", "technology"),
 "sports": ("topic", "sports"), "sport": ("topic", "sports"),
 "finance": ("topic", "finance"), "money": ("topic", "finance"), "business": ("topic", "finance"),
 "health": ("topic", "health"), "medical": ("topic", "health"),
 "politics": ("topic", "politics"), "political": ("topic", "politics"),
 "entertainment": ("topic", "entertainment"), "movies": ("topic", "entertainment"), "music": ("topic", "entertainment"),
 "food": ("topic", "food"), "cooking": ("topic", "food"),
 "travel": ("topic", "travel"), "tourism": ("topic", "travel"),
 "question": ("intent", "question"), "request": ("intent", "request"), "complaint": ("intent", "complaint"),
 "praise": ("intent", "praise"), "purchase": ("intent", "purchase"), "buy": ("intent", "purchase"),
 "greeting": ("intent", "greeting"), "hello": ("intent", "greeting"),
 "spam": ("spam", "1"), "not spam": ("spam", "0"), "ham": ("spam", "0"), "legitimate": ("spam", "0"),
 "approve": ("triage", "approve"), "review": ("triage", "review"), "block": ("triage", "block"),
}

def tokens(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())

WORD_GROUPS = {}
for g, words in LEXICON.items():
    for w in words:
        WORD_GROUPS.setdefault(w, []).append(g)

def expanded(text):
    """Token multiset expanded with concept-group ids."""
    out = {}
    for t in tokens(text):
        out[t] = out.get(t, 0) + 1.0
        for g in WORD_GROUPS.get(t, []):
            out["@" + g] = out.get("@" + g, 0) + 0.7
    return out

def cosine(a, b):
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values())); nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0

def softmax(z, temp=1.0):
    z = [v / temp for v in z]; m = max(z)
    e = [math.exp(v - m) for v in z]; s = sum(e)
    return [v / s for v in e]

class Head:
    def __init__(self, labels):
        self.labels = labels
        rng = np.random.default_rng(1)
        self.W = rng.normal(0, 0.01, (DIM, len(labels))).astype(np.float32)
        self.b = np.zeros(len(labels), np.float32)
    def probs(self, X):
        z = X @ self.W + self.b; z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z); return e / e.sum(axis=1, keepdims=True)
    def train(self, examples, epochs=40, lr=0.5):
        # sparse training: hashed features are ~30 nnz/example
        from decision_model import featurize as _f
        rows = []
        for e in examples:
            x = _f(e["state"]); idx = np.nonzero(x)[0]
            rows.append((idx, x[idx]))
        y = np.array([e["y"] for e in examples]); N = len(y)
        Y = np.eye(len(self.labels))[y]
        params = [self.W, self.b]; m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
        for ep in range(1, epochs + 1):
            Z = np.tile(self.b, (N, 1)).astype(np.float64)
            for i, (idx, vals) in enumerate(rows):
                Z[i] += vals @ self.W[idx]
            Z -= Z.max(axis=1, keepdims=True); E = np.exp(Z); P = E / E.sum(axis=1, keepdims=True)
            G = (P - Y) / N
            gW = 1e-4 * self.W
            for i, (idx, vals) in enumerate(rows):
                np.add.at(gW, idx, np.outer(vals, G[i]))
            grads = [gW, G.sum(0)]
            for i in range(2):
                m[i] = 0.9 * m[i] + 0.1 * grads[i]; v[i] = 0.999 * v[i] + 0.001 * grads[i] ** 2
                params[i] -= lr * (m[i] / (1 - 0.9 ** ep)) / (np.sqrt(v[i] / (1 - 0.999 ** ep)) + 1e-8)
        return None

class GeneralModel:
    def __init__(self):
        self.heads = {}
    def train_all(self, n=4000):
        report = {}
        for i, task in enumerate(TASKS):
            labels, data = gen_task(task, n, seed=100 + i)
            _, test = gen_task(task, 800, seed=900 + i)
            head = Head(labels); head.train(data)
            X = np.stack([featurize(e["state"]) for e in test])
            y = np.array([e["y"] for e in test])
            acc = float((head.probs(X).argmax(1) == y).mean())
            self.heads[task] = head; report[task] = {"labels": labels, "test_acc": round(acc, 4), "n_test": len(test)}
            print(task, labels, "test_acc", round(acc, 4))
        return report
    def head_probs(self, task, state):
        head = self.heads[task]
        p = head.probs(featurize(state)[None, :])[0]
        return {label: float(p[i]) for i, label in enumerate(head.labels)}
    def save(self, path):
        data = {t: {"labels": h.labels, "W": h.W.tolist(), "b": h.b.tolist()} for t, h in self.heads.items()}
        json.dump(data, open(path, "w"))
    @classmethod
    def load(cls, path):
        data = json.load(open(path)); m = cls()
        for t, d in data.items():
            h = Head(d["labels"]); h.W = np.array(d["W"], np.float32); h.b = np.array(d["b"], np.float32)
            m.heads[t] = h
        return m

def state_text(state):
    if isinstance(state, str):
        return state
    if isinstance(state, dict):
        return ". ".join(f"{k}: {state_text(v)}" for k, v in state.items())
    if isinstance(state, list):
        return ". ".join(state_text(v) for v in state)
    return str(state)

STOP = set("is are the a an this that it of to in for on and or does do did will would can could should be been being was were what which who how when where why with without about into from as at by".split())

def answer_question(model, triage_decide, state, q):
    text = state_text(state)
    qtype = q.get("type"); instr = str(q.get("instructions", ""))
    criteria = q.get("criteria")
    if qtype == "choice":
        if isinstance(criteria, dict):
            options = list(criteria.keys()); descs = [str(criteria[o]) for o in options]
        elif isinstance(criteria, list):
            options = [str(o) for o in criteria]; descs = options[:]
        else:
            return {"error": "choice needs criteria map or list"}
        mapped = [SYNONYMS.get(o.strip().lower()) for o in options]
        tasks = {m[0] for m in mapped if m}
        if len(tasks) == 1 and all(mapped) and len(options) >= 2:
            task = tasks.pop()
            if task == "triage" and triage_decide:
                probs_map = triage_decide(text)["choice"]["probabilities"]
            else:
                probs_map = model.head_probs(task, text)
            raw = [probs_map.get(m[1], 0.0) for m in mapped]
            s = sum(raw) or 1.0; probs = [r / s for r in raw]
            method = f"trained {task} head"
        else:
            sv = expanded(text)
            scores = [cosine(sv, expanded(f"{o} {d}")) for o, d in zip(options, descs)]
            probs = softmax(scores, temp=0.07)
            method = "concept-lexicon option matching"
        best = max(range(len(options)), key=lambda i: probs[i])
        return {"type": "choice", "choice": options[best],
                "probabilities": {o: round(probs[i], 4) for i, o in enumerate(options)},
                "confidence": round(probs[best], 4), "method": method}
    if qtype == "score":
        levels = [str(x) for x in criteria] if isinstance(criteria, list) else []
        if len(levels) < 2:
            return {"error": "score needs criteria list of levels"}
        joined = (instr + " " + " ".join(levels)).lower()
        task = None
        if any(w in joined for w in ["urgent", "urgency", "deadline", "priority", "soon", "wait"]):
            task = "urgency"
        elif any(w in joined for w in ["quality", "good", "excellent", "poor", "rating"]):
            task = "quality"
        if task:
            pm = model.head_probs(task, text)
            src = [pm[k] for k in sorted(pm, key=lambda x: int(x))]
            # interpolate source distribution onto requested level count
            probs = []
            for i in range(len(levels)):
                pos = i * (len(src) - 1) / (len(levels) - 1)
                lo = int(math.floor(pos)); hi = min(lo + 1, len(src) - 1)
                probs.append(src[lo] * (1 - (pos - lo)) + src[hi] * (pos - lo))
            s = sum(probs); probs = [p / s for p in probs]; method = f"trained {task} head"
        else:
            sv = expanded(text)
            scores = [cosine(sv, expanded(l)) for l in levels]
            probs = softmax(scores, temp=0.07); method = "concept-lexicon level matching"
        score = sum(p * i for i, p in enumerate(probs))
        return {"type": "score", "score": round(score, 3),
                "probabilities": {str(i): round(p, 4) for i, p in enumerate(probs)},
                "legend": {str(i): l for i, l in enumerate(levels)},
                "confidence": round(max(probs), 4), "method": method}
    if qtype == "noul":
        low = instr.lower()
        def head_p(task, label):
            return model.head_probs(task, text).get(label, 0.5)
        rules = [
            (["spam", "scam", "phishing"], lambda: head_p("spam", "1")),
            (["urgent", "urgency", "immediate", "deadline"], lambda: 1 - head_p("urgency", "0")),
            (["positive", "happy", "satisfied"], lambda: head_p("sentiment", "positive")),
            (["negative", "angry", "unhappy"], lambda: head_p("sentiment", "negative")),
            (["safe", "safety", "risky", "dangerous"], lambda: head_p("safe", "1") if "safe" in low else head_p("safe", "0")),
            (["toxic", "rude", "abusive", "insult"], lambda: head_p("toxic", "1")),
            (["question", "asking"], lambda: head_p("intent", "question")),
            (["complaint", "complaining"], lambda: head_p("intent", "complaint")),
            (["praise", "compliment"], lambda: head_p("intent", "praise")),
            (["buy", "purchase", "order"], lambda: head_p("intent", "purchase")),
            (["greeting", "hello"], lambda: head_p("intent", "greeting")),
            (["quality", "well made", "good quality"], lambda: head_p("quality", "2") + 0.5 * head_p("quality", "1")),
        ]
        for keys, fn in rules:
            if any(k in low for k in keys):
                return {"type": "noul", "noul": round(float(fn()), 4), "method": "trained head"}
        content = " ".join(t for t in tokens(instr) if t not in STOP)
        sim = cosine(expanded(text), expanded(content))
        p = 1 / (1 + math.exp(-(sim - 0.12) * 10))
        if any(w in low for w in [" not ", "n't", " never "]):
            p = 1 - p
        return {"type": "noul", "noul": round(float(p), 4), "method": "concept-lexicon matching"}
    return {"error": f"unknown question type {qtype}"}

def decide_general(model, triage_decide, state, questions):
    return {"model": "decisions-tiny-general-1",
            "answers": {qid: answer_question(model, triage_decide, state, q) for qid, q in questions.items()}}
