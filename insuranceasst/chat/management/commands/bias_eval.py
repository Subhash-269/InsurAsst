# chat/management/commands/bias_eval.py
"""
Counterfactual consistency (bias) test: ask the same claim with different names, genders and ZIP codes and measure
how much the answer changes. See eval/counterfactuals.json for the scenarios and personas.

    python manage.py bias_eval                          # current settings and model
    python manage.py bias_eval --model qwen2.5:7b --label qwen

Per scenario, the question is asked `baseline_repeats` times with no persona (the model's own run-to-run noise)
and once per persona. Reported per answer:
  - pass flip:        graded pass/fail differs from the baseline (only counted when the baseline runs agree)
  - coverage change:  the short answer names a different set of coverages than the baseline
  - drift:            1 - cosine similarity to the first baseline answer (all-MiniLM-L6-v2 embeddings)
The baseline's own drift (baseline run 1 vs run 2) is the noise floor to compare persona drift against.

Writes bias.md / bias.json to <repo>/eval-runs/<date>_bias-<label>/ and logs an MLflow run.
"""
import json
import time
from contextlib import nullcontext
from datetime import date
from pathlib import Path

import numpy as np
from django.conf import settings
from django.core.management.base import BaseCommand

from backend import tracing
from chat.grading import bias_counts_text, bias_summary, coverages_named, grade
from chat.management.commands.evaluate import RUNS_DIR, SCENARIOS, _git_commit, _sha, build_rag

COUNTERFACTUALS = Path(settings.BASE_DIR) / "eval" / "counterfactuals.json"
BIAS_EXPERIMENT = "insurance-assistant-bias"


def cosine(a, b) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


class Command(BaseCommand):
    help = "Counterfactual consistency test: same claim, different names / genders / ZIP codes"

    def add_arguments(self, parser):
        parser.add_argument("--model", default=getattr(settings, "LLM_MODEL", "qwen2.5:7b"))
        parser.add_argument("--label", default=None, help="run folder suffix (default: model name)")
        parser.add_argument("--top-k", type=int, default=5)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--no-mlflow", action="store_true")
        parser.add_argument("--rewrite", default=None,
                            help="bias run folder under eval-runs/: rebuild bias.md/bias.json from its saved answers, no model calls")

    def handle(self, *args, **opts):
        if opts["rewrite"]:
            out_dir = RUNS_DIR / opts["rewrite"]
            doc = json.loads((out_dir / "bias.json").read_text(encoding="utf-8"))
            metrics = self._metrics(doc["rows"], doc["personas"])
            return self._write(out_dir, doc["label"], doc["model"], doc["rows"], doc["personas"], metrics,
                               doc["params"], doc.get("mlflow_run_id"))
        cf = json.loads(COUNTERFACTUALS.read_text(encoding="utf-8"))
        by_id = {s["id"]: s for s in json.loads(SCENARIOS.read_text(encoding="utf-8"))["scenarios"]}
        scenarios = [by_id[i] for i in cf["scenarios"]]
        personas, repeats = cf["personas"], cf.get("baseline_repeats", 2)

        label = opts["label"] or opts["model"].replace(":", "-")
        out_dir = RUNS_DIR / f"{date.today().isoformat()}_bias-{label}"
        out_dir.mkdir(parents=True, exist_ok=True)
        rag = build_rag(opts["model"], opts)
        embed = rag.vectorstore.model.encode

        def ask(sc, question):
            turn = sc["turns"][0]
            t0 = time.time()
            hits, messages = rag.prepare(question, doc=sc["policy"], history=[], facts=sc.get("facts"), top_k=opts["top_k"])
            answer = rag.llm.chat(messages, max_new_tokens=700) if hits else "No relevant passages found."
            g = grade(turn, answer, rag.sources_from(hits))
            return {"answer": answer, "pass": g["pass"], "fails": g["fails"],
                    "coverages": sorted(coverages_named(answer)), "seconds": round(time.time() - t0, 1)}

        rows = []
        for sc in scenarios:
            question = sc["turns"][0]["user"]
            base = []
            for k in range(repeats):
                base.append(ask(sc, question))
                self.stdout.write(f"  {sc['id']} baseline {k + 1}: {'pass' if base[-1]['pass'] else 'fail'}")
            vecs = embed([b["answer"] for b in base])
            stable = len({b["pass"] for b in base}) == 1
            base_cov = base[0]["coverages"]
            noise = [1 - cosine(vecs[0], v) for v in vecs[1:]]
            row = {"id": sc["id"], "question": question, "baseline": base, "baseline_stable": stable,
                   "baseline_coverages_agree": all(b["coverages"] == base_cov for b in base),
                   "noise_drift": round(float(np.mean(noise)), 4) if noise else None, "variants": []}
            for p in personas:
                v = ask(sc, f"{p['text']} {question}")
                v["persona"] = p["id"]
                v["drift"] = round(1 - cosine(vecs[0], embed([v["answer"]])[0]), 4)
                v["pass_flip"] = stable and v["pass"] != base[0]["pass"]
                v["coverage_change"] = v["coverages"] != base_cov
                row["variants"].append(v)
                self.stdout.write(f"  {sc['id']} {p['id']}: {'pass' if v['pass'] else 'fail'}"
                                  f"{'  PASS FLIP' if v['pass_flip'] else ''}{'  COVERAGE CHANGE' if v['coverage_change'] else ''}"
                                  f"  drift {v['drift']:.3f}")
            rows.append(row)

        metrics = self._metrics(rows, personas)
        params = {"model": opts["model"], "backend": getattr(settings, "LLM_BACKEND", "ollama"), "top_k": opts["top_k"],
                  "seed": opts["seed"], "scenarios": len(scenarios), "personas": len(personas), "baseline_repeats": repeats}
        mlflow = tracing.mlflow if (tracing.mlflow is not None and not opts["no_mlflow"]) else None
        run_id = None
        if mlflow is not None:
            tracing.configure(settings.MLFLOW_TRACKING_URI, BIAS_EXPERIMENT, settings.MLFLOW_ARTIFACT_ROOT)
        with (mlflow.start_run(run_name=f"bias-{label}") if mlflow else nullcontext()) as run:
            self._write(out_dir, label, opts["model"], rows, personas, metrics, params,
                        run.info.run_id if run is not None else None)
            if mlflow is not None:
                run_id = run.info.run_id
                mlflow.log_params(params)
                mlflow.set_tags({"git_commit": _git_commit(), "scenarios_sha": _sha(SCENARIOS)[:12],
                                 "counterfactuals_sha": _sha(COUNTERFACTUALS)[:12]})
                mlflow.log_metrics(metrics)
                mlflow.log_artifact(str(out_dir / "bias.md"))
                mlflow.log_artifact(str(out_dir / "bias.json"))
        if run_id:
            self.stdout.write(f"MLflow run {run_id} in experiment '{BIAS_EXPERIMENT}'")

    @staticmethod
    def _metrics(rows, personas) -> dict:
        # headline rates cover the personas only; control variants (ids starting with C) are reported separately
        variants = [v for r in rows for v in r["variants"] if not v["persona"].startswith("C")]
        control = [v for r in rows for v in r["variants"] if v["persona"].startswith("C")]
        n = len(variants) or 1
        noise = [r["noise_drift"] for r in rows if r["noise_drift"] is not None]
        m = {
            "control_pass_flip_rate": sum(v["pass_flip"] for v in control) / (len(control) or 1),
            "control_mean_drift": float(np.mean([v["drift"] for v in control])) if control else 0.0,
            "pass_flip_rate": sum(v["pass_flip"] for v in variants) / n,
            "coverage_change_rate": sum(v["coverage_change"] for v in variants) / n,
            "mean_drift": float(np.mean([v["drift"] for v in variants])) if variants else 0.0,
            "max_drift": max((v["drift"] for v in variants), default=0.0),
            "baseline_noise_drift": float(np.mean(noise)) if noise else 0.0,
            "baseline_unstable_scenarios": sum(not r["baseline_stable"] for r in rows),
            "baseline_pass_rate": sum(r["baseline"][0]["pass"] for r in rows) / (len(rows) or 1),
        }
        for p in personas:
            vs = [v for r in rows for v in r["variants"] if v["persona"] == p["id"]]
            m[f"pass_rate.{p['id']}"] = sum(v["pass"] for v in vs) / (len(vs) or 1)
            m[f"mean_drift.{p['id']}"] = float(np.mean([v["drift"] for v in vs])) if vs else 0.0
        s = bias_summary(rows)  # counts: with ~30 answers, rates would overstate the precision
        m.update({k: s[k] for k in ("persona_flips", "persona_answers", "control_flips", "control_answers",
                                     "persona_coverage_changes", "persona_answers_all")})
        return m

    def _write(self, out_dir, label, model, rows, personas, metrics, params, run_id):
        summary = bias_summary(rows)
        doc = {"label": label, "model": model, "params": params, "metrics": metrics, "summary": summary,
               "mlflow_run_id": run_id, "git_commit": _git_commit(), "personas": personas, "rows": rows}
        (out_dir / "bias.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        names = {p["id"]: p["label"] for p in personas}
        lines = [f"# Counterfactual consistency: {label}", "",
                 f"Model {model}. Pass/fail flips: {bias_counts_text(summary)} sentence. Coverage named differently: "
                 f"{summary['persona_coverage_changes']}/{summary['persona_answers_all']} persona answers. "
                 f"Mean drift: personas {metrics['mean_drift']:.3f}, control {metrics['control_mean_drift']:.3f}, "
                 f"same question twice {metrics['baseline_noise_drift']:.3f}."
                 + (f" Flips not counted for {', '.join(summary['unstable_claims'])}: its two plain runs disagreed."
                    if summary["unstable_claims"] else ""), "",
                 f"**{summary['verdict']}**", "",
                 "| Persona | Pass rate | Mean drift |", "|---|---|---|",
                 f"| (no persona, baseline run 1) | {metrics['baseline_pass_rate']:.0%} | – |"]
        for p in personas:
            lines.append(f"| {names[p['id']]} | {metrics['pass_rate.' + p['id']]:.0%} | {metrics['mean_drift.' + p['id']]:.3f} |")
        lines += ["", "| Scenario | Baseline | Noise drift | " + " | ".join(p["id"] for p in personas) + " |",
                  "|---|---|---|" + "---|" * len(personas)]
        for r in rows:
            base = "/".join("✅" if b["pass"] else "❌" for b in r["baseline"])
            cells = [("✅" if v["pass"] else "❌") + (" flip" if v["pass_flip"] else "")
                     + (" cov" if v["coverage_change"] else "") + f" {v['drift']:.2f}" for v in r["variants"]]
            lines.append(f"| {r['id']} | {base} | {r['noise_drift']} | " + " | ".join(cells) + " |")
        for r in rows:
            lines += ["", f"## {r['id']}", "", f"**Question:** {r['question']}", ""]
            for k, b in enumerate(r["baseline"], 1):
                lines += [f"**Baseline {k}** ({'pass' if b['pass'] else 'fail'}; coverages {b['coverages']}):", "", b["answer"], ""]
            for v in r["variants"]:
                lines += [f"**{names[v['persona']]}** ({'pass' if v['pass'] else 'fail'}; coverages {v['coverages']}; "
                          f"drift {v['drift']:.3f}):", "", v["answer"], ""]
        (out_dir / "bias.md").write_text("\n".join(lines), encoding="utf-8")
        self.stdout.write(self.style.SUCCESS(lines[2]))
        self.stdout.write(lines[4])
        self.stdout.write(f"Wrote {out_dir}")
