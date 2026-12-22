# chat/management/commands/evaluate.py
"""
Run the policy Q&A test set (eval/scenarios.json) through the same RAG pipeline the chat uses and score each turn.

    python manage.py evaluate --label baseline
    python manage.py evaluate --model mistral --only A1 M1
    python manage.py evaluate --gate                       # exit with an error if the merge gate fails (CI)
    python manage.py evaluate --regrade <run-folder>       # re-score saved answers (logged as a new MLflow run)

Writes results.md / results.json to <repo>/eval-runs/<date>_<label>/ (git-ignored).
"""
import hashlib
import json
import subprocess
import time
from contextlib import nullcontext
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from backend import tracing
from chat.grading import GATE_MIN_PASS, gate, grade


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=settings.BASE_DIR, timeout=5).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


SCENARIOS = Path(settings.BASE_DIR) / "eval" / "scenarios.json"
RUNS_DIR = Path(settings.BASE_DIR).parent / "eval-runs"


def build_rag(model: str, opts: dict):
    """The chat's RAG pipeline with the current settings; opts may override hybrid/expand/neighbors/route ('on'/'off')."""
    from backend.search__ import RAGSearch  # heavy import (torch, FAISS); not needed for --regrade

    def flag(name, setting):
        return (opts[name] == "on") if opts.get(name) else getattr(settings, setting, False)

    rag = RAGSearch(
        persist_dir=settings.FAISS_DIR,
        backend=getattr(settings, "LLM_BACKEND", "ollama"),
        model_name=model,
        data_dir=settings.MEDIA_ROOT,
        hybrid=flag("hybrid", "RAG_HYBRID"),
        expand_query=flag("expand", "RAG_EXPAND_QUERY"),
        neighbors=flag("neighbors", "RAG_NEIGHBORS"),
        route=flag("route", "RAG_ROUTE"),
        base_url=getattr(settings, "LLM_BASE_URL", "") or None,
        api_key=getattr(settings, "LLM_API_KEY", "") or None,
    )
    rag.llm.seed = opts.get("seed", 42)
    if hasattr(rag.llm, "rate_limit_retries"):
        rag.llm.rate_limit_retries = 5  # batch run: wait out a free-tier per-minute quota instead of failing
    return rag


def run_params(rag, opts: dict, model: str, n_scenarios: int, n_turns: int) -> dict:
    llm = rag.llm
    base = getattr(llm, "base_url", None)
    return {
        "model": model,
        "backend": getattr(settings, "LLM_BACKEND", "ollama"),
        "llm_host": urlparse(base).netloc if base else "local",  # host only; never the key
        "route": rag.route, "neighbors": rag.neighbors, "hybrid": rag.hybrid, "expand_query": rag.expand_query,
        "top_k": opts["top_k"], "seed": opts["seed"],
        "chunk_size": rag.vectorstore.chunk_size, "chunk_overlap": rag.vectorstore.chunk_overlap,
        "embedding_model": rag.vectorstore.embedding_model,
        "num_ctx": getattr(llm, "NUM_CTX", None),
        "scenarios": n_scenarios, "turns": n_turns,
    }


def summary_metrics(results: list) -> dict:
    n = len(results) or 1

    def rate(pred):
        return sum(1 for r in results if pred(r)) / n

    return {
        "pass_rate": rate(lambda r: r["pass"]),
        "turns_passed": sum(r["pass"] for r in results),
        "retrieval_hit_rate": rate(lambda r: not any(f.startswith("retrieval") for f in r["fails"])),
        "citation_ok_rate": rate(lambda r: not any(f.startswith(("citation", "invalid citation")) for f in r["fails"])),
        "forbidden_statement_rate": rate(lambda r: any(f.startswith("forbidden") for f in r["fails"])),
        "reasked_question_rate": rate(lambda r: any(f.startswith("re-asked") for f in r["fails"])),
        "bad_question_rate": rate(lambda r: any(f.startswith("bad question") for f in r["fails"])),
        "insurer_voice_rate": rate(lambda r: r.get("insurer_voice")),
        "avg_seconds": sum(r["seconds"] for r in results) / n,
        "max_seconds": max((r["seconds"] for r in results), default=0),
    }


class Command(BaseCommand):
    help = "Score the RAG assistant against eval/scenarios.json"

    def add_arguments(self, parser):
        parser.add_argument("--model", default=getattr(settings, "LLM_MODEL", "qwen2.5:7b"))
        parser.add_argument("--label", default=None, help="run folder suffix (default: model name)")
        parser.add_argument("--only", nargs="*", default=None, help="scenario id prefixes, e.g. A1 M2")
        parser.add_argument("--hybrid", choices=["on", "off"], default=None, help="override settings.RAG_HYBRID")
        parser.add_argument("--expand", choices=["on", "off"], default=None, help="override settings.RAG_EXPAND_QUERY")
        parser.add_argument("--neighbors", choices=["on", "off"], default=None, help="override settings.RAG_NEIGHBORS")
        parser.add_argument("--route", choices=["on", "off"], default=None, help="override settings.RAG_ROUTE")
        parser.add_argument("--top-k", type=int, default=5)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--regrade", default=None,
                            help="run folder name under eval-runs/: re-score its saved answers without calling the LLM")
        parser.add_argument("--no-mlflow", action="store_true", help="don't log this run to MLflow")
        parser.add_argument("--gate", action="store_true",
                            help="fail (exit code 1) unless the merge gate passes: enough turns pass and every refusal passes")
        parser.add_argument("--min-pass", type=int, default=GATE_MIN_PASS, help="turns that must pass for --gate")

    def handle(self, *args, **opts):
        data = json.loads(SCENARIOS.read_text(encoding="utf-8"))
        scenarios = [s for s in data["scenarios"]
                     if not opts["only"] or any(s["id"].startswith(p) for p in opts["only"])]
        mlflow = tracing.mlflow if (tracing.mlflow is not None and not opts["no_mlflow"]) else None
        if mlflow is not None:
            tracing.configure(settings.MLFLOW_TRACKING_URI, settings.MLFLOW_EVAL_EXPERIMENT, settings.MLFLOW_ARTIFACT_ROOT)

        if opts["regrade"]:
            out_dir = RUNS_DIR / opts["regrade"]
            saved_doc = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
            turns = {(s["id"], i): t for s in scenarios for i, t in enumerate(s["turns"], 1)}
            results = [{**r, **grade(turns[(r["id"], r["turn"])], r["answer"], r["sources"])}
                       for r in saved_doc["results"] if (r["id"], r["turn"]) in turns]
            model = results[0].get("model", "?") if results else "?"
            params = {**saved_doc.get("params", {"model": model}), "regraded": True}
            with (mlflow.start_run(run_name=f"{opts['regrade']} (regraded)") if mlflow else nullcontext()) as run:
                if mlflow is not None:
                    mlflow.log_params(params)
                    mlflow.set_tags({"git_commit": _git_commit(), "scenarios_sha": _sha(SCENARIOS)[:12],
                                     "regraded_from": opts["regrade"],
                                     "regraded_from_run": saved_doc.get("mlflow_run_id") or "unknown"})
                self._write(out_dir, opts["regrade"], model, results, params, run)
                if mlflow is not None:
                    self._log_run(mlflow, results, out_dir)
            return self._gate(results, opts)

        label = opts["label"] or opts["model"].replace(":", "-")
        out_dir = RUNS_DIR / f"{date.today().isoformat()}_{label}"
        out_dir.mkdir(parents=True, exist_ok=True)

        rag = build_rag(opts["model"], opts)
        self.stdout.write(f"seed={opts['seed']} hybrid={rag.hybrid} expand_query={rag.expand_query} neighbors={rag.neighbors} route={rag.route} top_k={opts['top_k']}")
        params = run_params(rag, opts, opts["model"], len(scenarios), sum(len(s["turns"]) for s in scenarios))

        with (mlflow.start_run(run_name=label) if mlflow else nullcontext()) as run:
            if mlflow is not None:
                mlflow.log_params(params)
                mlflow.set_tags({"git_commit": _git_commit(), "scenarios_sha": _sha(SCENARIOS)[:12]})

            results = []
            for sc in scenarios:
                history = []
                for i, turn in enumerate(sc["turns"], 1):
                    t0 = time.time()
                    # each evaluated turn is its own trace, linked to this run in the MLflow UI
                    with tracing.span(f"eval_turn {sc['id']} t{i}", "CHAIN") as ts:
                        ts.set_inputs({"scenario": sc["id"], "turn": i, "question": turn["user"], "policy": sc["policy"]})
                        hits, messages = rag.prepare(turn["user"], doc=sc["policy"], history=history,
                                                     facts=sc.get("facts"), top_k=opts["top_k"])
                        answer = rag.llm.chat(messages, max_new_tokens=700) if hits else "No relevant passages found."
                        sources = rag.sources_from(hits)
                        g = grade(turn, answer, sources)
                        ts.set_outputs({"answer": answer, "pass": g["pass"], "fails": g["fails"]})
                    results.append({"id": sc["id"], "turn": i, "policy": sc["policy"], "model": opts["model"], "user": turn["user"],
                                    "truth": turn.get("truth", ""), "answer": answer, "sources": sources,
                                    "seconds": round(time.time() - t0, 1), **g})
                    self.stdout.write(f"  {sc['id']} turn {i}: {'pass' if g['pass'] else 'fail'} ({time.time() - t0:.0f}s)")
                    history += [{"role": "user", "content": turn["user"]}, {"role": "assistant", "content": answer}]

            self._write(out_dir, label, opts["model"], results, params, run)
            if mlflow is not None:
                self._log_run(mlflow, results, out_dir)
                self.stdout.write(f"MLflow run {run.info.run_id} in experiment '{settings.MLFLOW_EVAL_EXPERIMENT}' "
                                  f"(view: mlflow ui --backend-store-uri {settings.MLFLOW_TRACKING_URI})")
        return self._gate(results, opts)

    def _gate(self, results, opts):
        if not opts["gate"]:
            return
        ok, reasons = gate(results, min_pass=opts["min_pass"])
        if not ok:
            raise CommandError("Merge gate failed:\n  " + "\n  ".join(reasons))
        self.stdout.write(self.style.SUCCESS(f"Merge gate passed (at least {opts['min_pass']} turns, all refusals)."))

    @staticmethod
    def _log_run(mlflow, results, out_dir):
        mlflow.log_metrics(summary_metrics(results))
        # one 0/1 metric per test turn, so a single question can be followed across runs
        mlflow.log_metrics({f"pass.{r['id'].split('-')[0]}.t{r['turn']}": float(r["pass"]) for r in results})
        mlflow.log_table({
            "scenario": [r["id"] for r in results], "turn": [r["turn"] for r in results],
            "pass": [r["pass"] for r in results], "problems": ["; ".join(r["fails"]) for r in results],
            "question": [r["user"] for r in results], "answer": [r["answer"] for r in results],
            "retrieved_pages": [str(r["retrieved_pages"]) for r in results],
            "cited_pages": [str(r["cited_pages"]) for r in results], "seconds": [r["seconds"] for r in results],
        }, artifact_file="turns.json")
        mlflow.log_artifact(str(out_dir / "results.md"))
        mlflow.log_artifact(str(out_dir / "results.json"))

    def _write(self, out_dir, label, model, results, params=None, run=None):
        passed = sum(r["pass"] for r in results)
        retr = [r for r in results if r["truth"] and not any(f.startswith("retrieval") for f in r["fails"])]
        summary = (f"{passed}/{len(results)} turns pass · retrieval found an expected page in "
                   f"{len(retr)}/{len(results)} · model {model}")
        for r in results:
            if not r["pass"]:
                self.stdout.write(f"FAIL {r['id']} turn {r['turn']}  " + "; ".join(r["fails"]))
        self.stdout.write(self.style.SUCCESS(summary))

        # params, the scenario-file hash and the MLflow run id let `manage.py model_inventory` register this run
        doc = {"summary": summary, "label": label, "model": model, "params": params or {},
               "scenarios_sha": _sha(SCENARIOS)[:12], "git_commit": _git_commit(),
               "mlflow_run_id": run.info.run_id if run is not None else None, "results": results}
        (out_dir / "results.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
        lines = [f"# Eval run: {label}", "", f"**{summary}**", "",
                 "| Scenario | Turn | Result | Retrieved pages | Cited | Problems |", "|---|---|---|---|---|---|"]
        for r in results:
            lines.append(f"| {r['id']} | {r['turn']} | {'✅' if r['pass'] else '❌'} | {r['retrieved_pages']} | "
                         f"{r['cited_pages']} | {'<br>'.join(r['fails']) or '–'} |")
        for r in results:
            lines += ["", f"## {r['id']} · turn {r['turn']} {'✅' if r['pass'] else '❌'} ({r['seconds']}s)", "",
                      f"**Customer:** {r['user']}", "", f"**Correct answer:** {r['truth']}", "",
                      "**Sources:** " + ", ".join(f"[{n}] p.{s['page']}" for n, s in enumerate(r["sources"], 1)), "",
                      "**Assistant:**", "", r["answer"]]
        (out_dir / "results.md").write_text("\n".join(lines), encoding="utf-8")
        self.stdout.write(f"Wrote {out_dir}")
