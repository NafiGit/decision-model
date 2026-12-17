"""Train the same model bigger on a Modal T4.

Run from GitHub Actions (secrets MODAL_TOKEN_ID / MODAL_TOKEN_SECRET) or a
machine where `modal setup` was done:  modal run modal_train.py
Bounded: one T4, 10-minute timeout, ~20k examples. At the published T4 rate
(~$0.54-0.59/hour) a few minutes costs a few cents.
"""
import modal

app = modal.App("decision-model-train")
image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy") \
    .add_local_file("decision_model.py", "/root/decision_model.py")

@app.function(gpu="T4", image=image, timeout=600)
def train_gpu():
    import json, subprocess, sys, time
    sys.path.insert(0, "/root")
    print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
    from decision_model import DecisionModel, gen_dataset, evaluate, majority_baseline
    train = gen_dataset(20000, seed=42)
    test = gen_dataset(3000, seed=1234)
    t0 = time.time()
    model = DecisionModel().train(train, epochs=120)
    out = {"device": "Modal T4", "train_n": 20000, "epochs": 120,
           "train_seconds": round(time.time() - t0, 2),
           "model": evaluate(model, test),
           "majority_baseline": majority_baseline(train, test)}
    print(json.dumps(out, indent=2))
    return out

@app.local_entrypoint()
def main():
    print(train_gpu.remote())
