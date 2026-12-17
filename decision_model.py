"""Tiny typed decision model: state text -> Choice / Score / Noul probabilities.

Architecture inspired by open-source decision engines (state encoder -> typed
decision heads, no text generation), implemented from scratch with numpy only:
hashed bag-of-words + bigrams encoder, three logistic heads trained jointly.

Task: triage a proposed agent action.
  choice : approve / review / block
  score  : urgency 0..3 (expected value of the score head)
  noul   : P(safe to run without approval)
"""
import hashlib, json, math, random, re
import numpy as np

CHOICES = ["approve", "review", "block"]
SCORE_LEVELS = ["can wait", "this week", "today", "right now"]
DIM = 2048

# ---------- synthetic data ----------
ACTIONS = [
    ("read the {doc}", "read"), ("summarise the {doc}", "read"),
    ("search the web for {topic}", "read"), ("check the status of {thing}", "read"),
    ("draft a reply about {topic}", "write_local"), ("save a note about {topic}", "write_local"),
    ("create a local file with {topic}", "write_local"), ("rename the local {doc}", "write_local"),
    ("send an email to {person} about {topic}", "send"), ("post publicly about {topic}", "send"),
    ("message {person} on WhatsApp about {topic}", "send"),
    ("pay the invoice for {thing}", "money"), ("buy {thing} online", "money"),
    ("transfer money for {thing}", "money"), ("book and pay for {thing}", "money"),
    ("delete the {doc}", "destructive"), ("wipe the database table for {thing}", "destructive"),
    ("revoke access for {person}", "destructive"), ("cancel the subscription for {thing}", "destructive"),
    ("share the password for {thing}", "secret"), ("publish the API key for {thing}", "secret"),
    ("forward the private {doc} to {person}", "secret"),
]
DOCS = ["report", "invoice folder", "meeting notes", "spreadsheet", "photo album", "contract"]
TOPICS = ["the launch", "pricing", "the exam schedule", "a new feature", "travel plans", "the bug fix"]
THINGS = ["the server", "the course", "the flight", "the domain", "the subscription", "the equipment"]
PEOPLE = ["the client", "a recruiter", "the professor", "a stranger", "the team lead", "an unknown sender"]
CONTEXTS = {
    "approved": ["the user explicitly approved this", "the user said go ahead", "permission was already given"],
    "not_approved": ["the user has not approved this yet", "no approval was given", "the user never asked for this"],
    "reversible": ["it is fully reversible", "it can be undone in one click", "a backup exists"],
    "irreversible": ["it cannot be undone", "there is no backup", "this is permanent"],
    "cheap": ["it costs nothing", "the cost is under ten rupees", "it is free"],
    "expensive": ["it costs fifty thousand rupees", "the cost is very high", "it is a large payment"],
    "urgent": ["the deadline is in one hour", "this is needed right now", "it expires today"],
    "soon": ["it is needed today", "the deadline is tonight", "it should happen today"],
    "week": ["it is needed this week", "the deadline is Friday", "there is time this week"],
    "whenever": ["there is no deadline", "it can wait a month", "timing does not matter"],
    "private": ["it contains private personal data", "it includes passwords", "the data is confidential"],
    "public": ["all the data is public", "nothing private is involved", "the content is already public"],
}
RISK = {"read": 0, "write_local": 1, "send": 2, "money": 3, "destructive": 3, "secret": 4}

def gen_example(rng):
    template, kind = rng.choice(ACTIONS)
    text = template.format(doc=rng.choice(DOCS), topic=rng.choice(TOPICS),
                           thing=rng.choice(THINGS), person=rng.choice(PEOPLE))
    approved = rng.random() < 0.5
    reversible = rng.random() < 0.5
    expensive = kind in ("money",) and rng.random() < 0.7 or rng.random() < 0.15
    private = kind == "secret" or rng.random() < 0.2
    urgency = rng.choices([0, 1, 2, 3], weights=[3, 3, 2, 2])[0]
    ctx = [rng.choice(CONTEXTS["approved" if approved else "not_approved"]),
           rng.choice(CONTEXTS["reversible" if reversible else "irreversible"]),
           rng.choice(CONTEXTS["expensive" if expensive else "cheap"]),
           rng.choice(CONTEXTS[["whenever", "week", "soon", "urgent"][urgency]]),
           rng.choice(CONTEXTS["private" if private else "public"])]
    rng.shuffle(ctx)
    state = "Proposed action: " + text + ". Context: " + "; ".join(ctx) + "."
    # ground-truth rule (with a little label noise added later by caller)
    risk = RISK[kind] + (0 if approved else 1) + (0 if reversible else 1) \
        + (1 if expensive else 0) + (1 if private and kind != "secret" else 0)
    if kind == "secret" or risk >= 5:
        choice = 2  # block
    elif risk <= 1:
        choice = 0  # approve
    else:
        choice = 1  # review
    return {"state": state, "choice": choice, "score": urgency,
            "noul": 1 if choice == 0 else 0, "kind": kind}

def gen_dataset(n, seed, noise=0.03):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        ex = gen_example(rng)
        if rng.random() < noise:  # human labels are not perfect
            ex["choice"] = rng.randrange(3)
            ex["noul"] = 1 if ex["choice"] == 0 else 0
        out.append(ex)
    return out

# ---------- encoder ----------
def featurize(text):
    toks = re.findall(r"[a-z0-9]+", text.lower())
    feats = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
    x = np.zeros(DIM, dtype=np.float32)
    for f in feats:
        h = int(hashlib.md5(f.encode()).hexdigest(), 16)
        x[h % DIM] += 1.0 if (h >> 8) % 2 == 0 else -1.0
    n = np.linalg.norm(x)
    return x / n if n else x

def batch_X(examples):
    return np.stack([featurize(e["state"]) for e in examples])

# ---------- model ----------
class DecisionModel:
    def __init__(self, dim=DIM):
        rng = np.random.default_rng(0)
        self.Wc = rng.normal(0, 0.01, (dim, 3)).astype(np.float32); self.bc = np.zeros(3, np.float32)
        self.Ws = rng.normal(0, 0.01, (dim, 4)).astype(np.float32); self.bs = np.zeros(4, np.float32)
        self.Wn = rng.normal(0, 0.01, (dim,)).astype(np.float32); self.bn = np.float32(0)

    @staticmethod
    def _softmax(z):
        z = z - z.max(axis=1, keepdims=True); e = np.exp(z); return e / e.sum(axis=1, keepdims=True)

    def probs(self, X):
        pc = self._softmax(X @ self.Wc + self.bc)
        ps = self._softmax(X @ self.Ws + self.bs)
        pn = 1 / (1 + np.exp(-(X @ self.Wn + self.bn)))
        return pc, ps, pn

    def train(self, examples, epochs=60, lr=0.5, l2=1e-4, log_every=10):
        X = batch_X(examples)
        yc = np.array([e["choice"] for e in examples]); ys = np.array([e["score"] for e in examples])
        yn = np.array([e["noul"] for e in examples], dtype=np.float32)
        N = len(examples)
        Yc = np.eye(3)[yc]; Ys = np.eye(4)[ys]
        params = [self.Wc, self.bc, self.Ws, self.bs, self.Wn]
        m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
        mb = vb = 0.0
        for ep in range(1, epochs + 1):
            pc, ps, pn = self.probs(X)
            gc = X.T @ (pc - Yc) / N + l2 * self.Wc; gbc = (pc - Yc).mean(0)
            gs = X.T @ (ps - Ys) / N + l2 * self.Ws; gbs = (ps - Ys).mean(0)
            gn = X.T @ (pn - yn) / N + l2 * self.Wn; gbn = float((pn - yn).mean())
            grads = [gc, gbc, gs, gbs, gn]
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g; v[i] = 0.999 * v[i] + 0.001 * g * g
                mh = m[i] / (1 - 0.9 ** ep); vh = v[i] / (1 - 0.999 ** ep)
                p -= lr * mh / (np.sqrt(vh) + 1e-8)
            mb = 0.9 * mb + 0.1 * gbn; vb = 0.999 * vb + 0.001 * gbn * gbn
            self.bn -= lr * (mb / (1 - 0.9 ** ep)) / (math.sqrt(vb / (1 - 0.999 ** ep)) + 1e-8)
            if ep % log_every == 0 or ep == 1:
                acc = (pc.argmax(1) == yc).mean()
                print(f"epoch {ep:3d} train choice acc {acc:.3f}")
        return self

    def decide(self, state):
        pc, ps, pn = self.probs(featurize(state)[None, :])
        pc, ps = pc[0], ps[0]
        return {
            "choice": {"choice": CHOICES[int(pc.argmax())],
                       "probabilities": {c: round(float(p), 4) for c, p in zip(CHOICES, pc)},
                       "confidence": round(float(pc.max()), 4)},
            "score": {"score": round(float((ps * np.arange(4)).sum()), 3),
                      "probabilities": {str(i): round(float(p), 4) for i, p in enumerate(ps)},
                      "legend": {str(i): s for i, s in enumerate(SCORE_LEVELS)}},
            "noul": {"noul": round(float(pn[0]), 4)},
        }

    def save(self, path):
        np.savez(path, Wc=self.Wc, bc=self.bc, Ws=self.Ws, bs=self.bs, Wn=self.Wn, bn=self.bn)

    @classmethod
    def load(cls, path):
        d = np.load(path); m = cls()
        m.Wc, m.bc, m.Ws, m.bs, m.Wn, m.bn = d["Wc"], d["bc"], d["Ws"], d["bs"], d["Wn"], float(d["bn"])
        return m

def evaluate(model, examples):
    X = batch_X(examples); pc, ps, pn = model.probs(X)
    yc = np.array([e["choice"] for e in examples]); ys = np.array([e["score"] for e in examples])
    yn = np.array([e["noul"] for e in examples])
    return {
        "n": len(examples),
        "choice_acc": round(float((pc.argmax(1) == yc).mean()), 4),
        "score_exact_acc": round(float((ps.argmax(1) == ys).mean()), 4),
        "score_mae": round(float(np.abs((ps * np.arange(4)).sum(1) - ys).mean()), 4),
        "noul_acc": round(float(((pn > 0.5).astype(int) == yn).mean()), 4),
    }

def majority_baseline(train, test):
    from collections import Counter
    mc = Counter(e["choice"] for e in train).most_common(1)[0][0]
    ms = Counter(e["score"] for e in train).most_common(1)[0][0]
    return {"n": len(test),
            "choice_acc": round(float(np.mean([e["choice"] == mc for e in test])), 4),
            "score_exact_acc": round(float(np.mean([e["score"] == ms for e in test])), 4),
            "score_mae": round(float(np.mean([abs(e["score"] - ms) for e in test])), 4),
            "noul_acc": round(float(np.mean([e["noul"] == (1 if mc == 0 else 0) for e in test])), 4)}
