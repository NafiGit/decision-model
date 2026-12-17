#!/usr/bin/env python3
"""Build worker.js from src.js template + quantised triage/general weights."""
import base64, json, os, struct, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from general_model import LEXICON, SYNONYMS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")

def quant(arr):
    a = np.array(arr, dtype=np.float64).ravel()
    scale = float(np.max(np.abs(a)) / 32767) or 1.0
    q = np.round(a / scale).astype("<i2")
    return {"b64": base64.b64encode(q.tobytes()).decode(), "scale": scale}

triage = json.load(open(os.path.join(HERE, "weights.json")))
general_raw = json.load(open(os.path.join(ROOT, "artifacts/general_weights.json")))
general = {}
for task, d in general_raw.items():
    general[task] = {"labels": d["labels"], "W": quant(d["W"]), "b": d["b"]}

src = open(os.path.join(HERE, "src.js")).read()
out = (src.replace("/*__WEIGHTS__*/null", json.dumps(triage))
          .replace("/*__GENERAL__*/null", json.dumps(general))
          .replace("/*__LEXICON__*/null", json.dumps(LEXICON))
          .replace("/*__SYNONYMS__*/null", json.dumps(SYNONYMS)))
open(os.path.join(HERE, "worker.js"), "w").write(out)
print("worker.js bytes", len(out))
