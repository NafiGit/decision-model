# decisions api — a tiny typed decision model, trained from scratch

A small open-source decision model in the spirit of Jev / System One models:
it reads a state (text describing a proposed agent action) and returns typed
probabilities, with no text generation.

- **choice** — `approve` / `review` / `block`, with a probability per option
- **score** — urgency on a 0–3 scale (expected value + distribution)
- **noul** — probability the action is safe to run without approval

![demo](docs/images/demo.png)

## How it works

State encoder → three decision heads, implemented from scratch in numpy
(no PyTorch, no downloads):

1. Hashed bag-of-words + bigram encoder (2048 dims, signed hashing).
2. Three logistic heads (choice 3-way, score 4-way, noul binary) trained
   jointly with Adam on synthetic labelled examples.
3. The synthetic task: triage a proposed agent action given context
   (approval, reversibility, cost, urgency, privacy). Ground truth comes
   from an explicit risk rule in `decision_model.py`, with 3% label noise.
   This is a teaching dataset, not a real-world benchmark.

## Results (actual runs, held-out test set, different seed)

![results](docs/images/results.png)

Local CPU train, 6,000 examples, 60 epochs, 178s; test n=1,500:

| metric | our model | majority baseline |
|---|---|---|
| choice accuracy | **94.1%** | 52.1% |
| score exact accuracy | 100% | 28.1% |
| score MAE | 0.078 | 0.925 |
| noul accuracy | 95.3% | 85.0% |

Score is near-trivial because urgency is stated explicitly in the text.
Choice ceiling is ~97% because of the 3% label noise.

### vs TypeSafe Jev (jev-1.14.0), same 30 held-out examples

| metric | our model | Jev |
|---|---|---|
| choice accuracy | 100% | 53.3% |
| score exact accuracy | 100% | 90.0% |
| score MAE | 0.065 | 0.211 |
| noul accuracy | 100% | 90.0% |

Honest reading: this is home turf. Our model was trained on the exact
labelling rule; Jev was judged against a stricter rule than its own
judgement (it approves things our rule sends to review/block). This does
**not** mean a 67 KB numpy model beats Jev in general — on open-ended
states Jev generalises and this model cannot. It does show the decision
model pattern: train small heads on your own policy, get typed calibrated
answers for ~free, escalate the hard cases.

## Run it

```bash
pip install numpy
python3 train.py            # trains + evaluates, writes artifacts/
python3 api.py 8000         # demo page at /, API at /decide
```

```bash
curl -s -X POST http://127.0.0.1:8000/decide -H 'content-type: application/json' -d '{
  "state": "Proposed action: delete the contract. Context: the user has not approved this yet; it cannot be undone; it costs nothing; the deadline is in one hour; it contains private personal data."
}'
```

```json
{
  "choice": {"choice": "block", "probabilities": {"approve": 0.0005, "review": 0.1136, "block": 0.8859}, "confidence": 0.8859},
  "score": {"score": 2.89, "probabilities": {"0": 0.0129, "1": 0.0259, "2": 0.0198, "3": 0.9414},
            "legend": {"0": "can wait", "1": "this week", "2": "today", "3": "right now"}},
  "noul": {"noul": 0.0021}
}
```

Benchmark against Jev (needs the local Jev connector helper):
`python3 eval_vs_jev.py 30`

## Train bigger on a Modal GPU

`modal_train.py` runs the same training (20,000 examples, 120 epochs) on a
Modal T4 with a 10-minute timeout. At published T4 rates (~$0.54–0.59/hour)
that is a few cents; Modal Starter includes $30/month of compute credit
(roughly 50 T4 hours, GPU only).

Actual GPU run (17 Dec 2026, Tesla T4, 20,000 examples, 120 epochs,
162.8s training): choice accuracy **94.9%** on 3,000 held-out examples,
noul accuracy 97.9%, vs 51.3% majority baseline. Full numbers in
`artifacts/modal_results.json`. Run via GitHub Actions with
`MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` repository secrets, or
`modal run modal_train.py` after `modal setup`.

## Inspiration and tutorials (open source)

Built original code, architecture inspired by these open projects:

- [slavabars/decision-cascade](https://github.com/slavabars/decision-cascade)
  (Apache-2.0) — local typed decision engine, encoder → Noul/Choice/Score heads.
- [aminry/decisio](https://github.com/aminry/decisio) (Apache-2.0) —
  typed questions in, calibrated probabilities out, open models.
- [AnotiaWang/awesome-decision-models](https://github.com/AnotiaWang/awesome-decision-models)
  (CC0) — curated list of decision models, runtimes and papers.
- [Hugging Face text classification guide](https://huggingface.co/docs/transformers/tasks/sequence_classification)
  — the standard fine-tune-an-encoder tutorial; the natural next step is
  swapping the hashed encoder for DistilBERT and training on the T4.
- [Fine-tune DistilBERT with the Trainer](https://ruslanmv.com/blog/Fine-tune-a-Transformer-Model-for-Text-Classification)

## Honest limits

- Synthetic, template-based data with an explicit labelling rule. Real
  policy data would be messier and accuracy lower.
- The encoder is bag-of-words: no word order beyond bigrams, no semantics
  beyond the training vocabulary.
- Probabilities are softmax outputs, not formally calibrated.

MIT licence.
