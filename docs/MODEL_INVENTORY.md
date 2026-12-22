# Model inventory

Generated from the MLflow Model Registry by `python manage.py model_inventory export` on 2026-12-22 18:55 UTC. Each version records who owns it, what it is made of, how it scored on the evaluation (`manage.py evaluate`, 20 test turns; gate: at least 12 pass and every refusal passes) and the counterfactual bias test (`manage.py bias_eval`), and who approved it. `production` is the approved version, `candidate` the newest one.

This is a one-person project, so the owner and the approver are the same person; the record shows the process, not an independent review.

Bias columns: how often the graded result flips or the named coverage changes when a name, gender and ZIP code are added to the question, against the same rate for a neutral control sentence. Equal rates mean the change comes from adding text at all, not from who the customer is.

## insurasst-assistant

| Version | Alias | Status | LLM | Eval turns | Refusals | Gate | Bias: persona pass flips / coverage changes | Drift (same-question noise) | Prompts | Owner | Reviewed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | – | pending_review | qwen2.5:7b (ollama) | 10/20 | 1/3 | fail | 17% / 29% (control sentence: 17% flips) | 0.158 (0.119) | insurasst-route v1, insurasst-answer v1, insurasst-expand v1 | Neelraj | – |
| 2 | candidate | pending_review | gemini-3.5-flash-lite (openai) | 14/20 | 3/3 | pass | 12% / 21% (control sentence: 17% flips) | 0.132 (0.101) | insurasst-route v1, insurasst-answer v1, insurasst-expand v1 | Neelraj | – |

## insurasst-damage-detector

| Version | Alias | Status | Weights (SHA-256) | Classes | Evaluation | Owner | Reviewed |
|---|---|---|---|---|---|---|---|
| 1 | candidate | pending_review | yolov11-seg-cardd.pt (ab7d4e440104) | crack, dent, glass shatter, lamp broken, scratch, tire flat | no evaluation recorded in this repository | Neelraj | – |

## Prompts

| Prompt | Latest version | Source |
|---|---|---|
| insurasst-route | 1 | `RAGSearch.ROUTE_PROMPT` in backend/search__.py |
| insurasst-answer | 1 | `RAGSearch.SYSTEM_PROMPT` in backend/search__.py |
| insurasst-expand | 1 | `RAGSearch.EXPAND_PROMPT` in backend/search__.py |
