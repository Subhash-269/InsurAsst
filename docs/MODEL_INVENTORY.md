# Model inventory

Generated from the MLflow Model Registry by `python manage.py model_inventory export` on 2026-12-22 20:20 UTC. Each version records who owns it, what it is made of, how it scored on the evaluation (`manage.py evaluate`, 20 test turns; gate: at least 12 pass and every refusal passes) and the counterfactual bias test (`manage.py bias_eval`), and who approved it. `production` is the approved version, `candidate` the newest one.

This is a one-person project, so the owner and the approver are the same person; the record shows the process, not an independent review.

Bias columns are counts, because the samples are small: answers whose pass/fail result flipped when a name, gender and ZIP code were put in front of the question, against the same count for a neutral control sentence, and answers that named a different coverage. A persona flip is evidence about who is asking only if the control sentence did not flip the same claim.

## insurasst-assistant

| Version | Alias | Status | LLM | Eval turns | Refusals | Gate | Bias: flips, personas vs control | Coverage changes | Prompts | Owner | Reviewed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | – | pending_review | qwen2.5:7b (ollama) | 10/20 | 1/3 | fail | 4/20 vs 1/5; no difference detected | 7/24 | insurasst-route v1, insurasst-answer v1, insurasst-expand v1 | Neelraj | – |
| 2 | production, candidate | approved | gemini-3.5-flash-lite (openai) | 14/20 | 3/3 | pass | 3/24 vs 1/6; no difference detected | 5/24 | insurasst-route v1, insurasst-answer v1, insurasst-expand v1 | Neelraj | Neelraj, 2026-12-22 |

## insurasst-damage-detector

| Version | Alias | Status | Weights (SHA-256) | Classes | Evaluation | Owner | Reviewed |
|---|---|---|---|---|---|---|---|
| 1 | candidate | pending_review | yolov11-seg-cardd.pt (ab7d4e440104) | crack, dent, glass shatter, lamp broken, scratch, tire flat | mask mAP50 0.793, mAP50-95 0.576; box mAP50 0.799, mAP50-95 0.599: training run's validation split, read from the checkpoint, not re-run here | Neelraj | – |

## Prompts

| Prompt | Latest version | Source |
|---|---|---|
| insurasst-route | 1 | `RAGSearch.ROUTE_PROMPT` in backend/search__.py |
| insurasst-answer | 1 | `RAGSearch.SYSTEM_PROMPT` in backend/search__.py |
| insurasst-expand | 1 | `RAGSearch.EXPAND_PROMPT` in backend/search__.py |
