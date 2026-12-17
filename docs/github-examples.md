# GitHub examples checked (17 Dec 2026, public GitHub search API; gh CLI unauthenticated)

| repo | stars at check | licence | approach | what we reuse (idea level) |
|---|---:|---|---|---|
| jaredpalmer/kev | 10839 | Apache-2.0 | Jev-like decision models on Qwen3.5/3.8, 0.8B-27B, System One API compatible, fitted temperature calibration | API shape: state + typed questions, questions independent, calibrated probabilities |
| nokia-applied-research/AnyJev | 1740 | Apache-2.0 | Turn any LLM into Jev-style decision model, training-free or self-distilled | typed decisions with real probabilities framing |
| receptron/laya | 1136 | MIT | Open Jev-compatible System-1 model via ONNX, ~1.7GB weights, one forward pass | one-pass answers, choice/score/noul response shape |
| firelex/jeff | 1623 | MIT | 0.8B System-1 decision functions, abstains when confidence low | confidence + abstain idea |
| strands-labs/strands-decider | 1378 | Apache-2.0 | Small fast decision model for agentic workflows | positioning: between LLMs and traditional classifiers |
| Mapika/decider | 1045 | Apache-2.0 | System One models fine-tuned from Qwen3.5 | one-pass typed decisions |
| wfzyx/von | 919 | Apache-2.0 | Open System One model, sub-15ms, local Jev alternative | latency as the selling point |
| slavabars/decision-cascade | 123 | Apache-2.0 | Local typed decision engine Noul/Choice/Score, cheap-to-strong cascade | encoder -> typed heads, cascade/escalate hard cases |
| mithril-lang/typed-decisions | 9 | NOASSERTION (archived) | Jev shape on ModernBERT encoder, one softmax over options, score as expected level, noul as p(yes) | every kind is one softmax over an option list |
| mrmps/classifier-dev | 443 | MIT | Zero-shot classification on a single Cloudflare Worker | Worker-hosted zero-shot classification pattern |
| AnotiaWang/awesome-decision-models | 790 | CC0 | Curated decision-model list | ecosystem map |
| yibie/awesome-jev | 2691 | none listed | Curated Jev projects list | ecosystem map |

Our build is the tiny end of this spectrum: hashed encoder + multi-task
heads + concept-lexicon option matching on a Cloudflare Worker, not a
0.8B+ fine-tuned model. No code copied; licences respected, ideas cited.
