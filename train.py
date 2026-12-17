"""Train the tiny decision model and evaluate on held-out synthetic data."""
import argparse, json, os, time
from decision_model import DecisionModel, gen_dataset, evaluate, majority_baseline

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-n", type=int, default=6000)
    ap.add_argument("--test-n", type=int, default=1500)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--out", default="artifacts")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    train = gen_dataset(args.train_n, seed=42)
    test = gen_dataset(args.test_n, seed=1234)  # held out, different seed
    with open(os.path.join(args.out, "test_set.json"), "w") as f:
        json.dump(test, f)
    t0 = time.time()
    model = DecisionModel().train(train, epochs=args.epochs)
    secs = round(time.time() - t0, 2)
    model.save(os.path.join(args.out, "model.npz"))
    results = {"train_n": args.train_n, "epochs": args.epochs, "train_seconds": secs,
               "model": evaluate(model, test),
               "majority_baseline": majority_baseline(train, test)}
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
