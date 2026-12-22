# chat/management/commands/model_inventory.py
"""
Model inventory on the MLflow Model Registry: what can be deployed, who owns it, how it scored, who approved it.

    python manage.py model_inventory register --results <eval-run folder> --bias <bias-run folder> --owner "Name"
    python manage.py model_inventory register-detector --owner "Name"
    python manage.py model_inventory approve <version> --approver "Name"
    python manage.py model_inventory reject <version> --approver "Name" --reason "..."
    python manage.py model_inventory export                  # writes docs/MODEL_INVENTORY.md

What is registered:
  - the three prompts (routing, answering, query expansion) in the MLflow Prompt Registry, a new version only when
    the text changed;
  - "insurasst-assistant": one version per evaluated configuration (LLM, backend, retrieval settings, prompt
    versions), tagged with its owner, the eval and bias results and an approval status. The alias `candidate`
    points at the newest version, `production` at the approved one;
  - "insurasst-damage-detector": the YOLOv11-seg CarDD weights, identified by their SHA-256.

Approval checks the same gate as CI (enough turns pass, every refusal passes) and requires a bias run.
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from backend import tracing
from chat.grading import GATE_MIN_PASS, gate
from chat.management.commands.evaluate import RUNS_DIR, summary_metrics

ASSISTANT = "insurasst-assistant"
DETECTOR = "insurasst-damage-detector"
REGISTRY_EXPERIMENT = "insurance-assistant-registry"
PROMPTS = {"insurasst-route": "ROUTE_PROMPT", "insurasst-answer": "SYSTEM_PROMPT", "insurasst-expand": "EXPAND_PROMPT"}
INVENTORY_MD = Path(settings.BASE_DIR).parent / "docs" / "MODEL_INVENTORY.md"
CARDD_CLASSES = "crack, dent, glass shatter, lamp broken, scratch, tire flat"


def _mlflow():
    if tracing.mlflow is None:
        raise CommandError("mlflow is not installed")
    tracing.configure(settings.MLFLOW_TRACKING_URI, REGISTRY_EXPERIMENT, settings.MLFLOW_ARTIFACT_ROOT)
    return tracing.mlflow


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


class Command(BaseCommand):
    help = "Register, approve and list model / prompt versions in the MLflow Model Registry"

    def add_arguments(self, parser):
        sub = parser.add_subparsers(dest="action", required=True)
        reg = sub.add_parser("register", help="register the assistant configuration of an eval run")
        reg.add_argument("--results", required=True, help="eval run folder under eval-runs/ (from manage.py evaluate)")
        reg.add_argument("--bias", default=None, help="bias run folder under eval-runs/ (from manage.py bias_eval)")
        reg.add_argument("--owner", required=True)
        reg.add_argument("--notes", default="")
        det = sub.add_parser("register-detector", help="register the YOLO damage-detection weights")
        det.add_argument("--weights", default=getattr(settings, "CARDD_MODEL_PATH", ""))
        det.add_argument("--owner", required=True)
        for name in ("approve", "reject"):
            p = sub.add_parser(name)
            p.add_argument("version", type=int)
            p.add_argument("--model", default=ASSISTANT, choices=[ASSISTANT, DETECTOR])
            p.add_argument("--approver", required=True)
            p.add_argument("--reason", default="", required=(name == "reject"))
        exp = sub.add_parser("export", help="write the inventory as a Markdown table")
        exp.add_argument("--out", default=str(INVENTORY_MD))

    def handle(self, *args, **opts):
        mlflow = _mlflow()
        self.client = mlflow.MlflowClient()
        action = opts["action"]
        if action == "register":
            self._register(mlflow, opts)
        elif action == "register-detector":
            self._register_detector(mlflow, opts)
        elif action in ("approve", "reject"):
            self._decide(opts, approve=(action == "approve"))
        if action != "export":
            self.stdout.write("Run `manage.py model_inventory export` to refresh docs/MODEL_INVENTORY.md.")
        else:
            self._export(Path(opts["out"]))

    # --- registration ---------------------------------------------------------------------------------------------
    def _register_prompts(self, mlflow) -> dict:
        from backend.search__ import RAGSearch
        versions = {}
        for name, attr in PROMPTS.items():
            text = getattr(RAGSearch, attr)
            current = mlflow.genai.load_prompt(f"prompts:/{name}@latest", allow_missing=True, link_to_model=False)
            if current is not None and current.template == text:
                versions[name] = current.version
                continue
            pv = mlflow.genai.register_prompt(name=name, template=text, commit_message=f"RAGSearch.{attr}",
                                              tags={"source": f"backend/search__.py RAGSearch.{attr}"})
            versions[name] = pv.version
            self.stdout.write(f"Registered prompt {name} v{pv.version}")
        return versions

    def _ensure_model(self, name, description):
        from mlflow.exceptions import MlflowException
        try:
            self.client.get_registered_model(name)
        except MlflowException:
            self.client.create_registered_model(name, description=description)

    def _register(self, mlflow, opts):
        doc = json.loads((RUNS_DIR / opts["results"] / "results.json").read_text(encoding="utf-8"))
        params, results = doc.get("params") or {}, doc["results"]
        if not params.get("backend"):
            raise CommandError("This results.json has no run parameters; re-run `manage.py evaluate` to produce one.")
        m = summary_metrics(results)
        ok, reasons = gate(results)
        refusals = [r for r in results if r["id"].startswith("R")]
        tags = {
            "owner": opts["owner"], "llm": params["model"], "backend": params["backend"], "llm_host": params.get("llm_host", ""),
            "retrieval": f"route={params.get('route')} neighbors={params.get('neighbors')} hybrid={params.get('hybrid')} "
                         f"top_k={params.get('top_k')} chunk={params.get('chunk_size')}/{params.get('chunk_overlap')}",
            "embedding_model": params.get("embedding_model", ""),
            "eval_folder": opts["results"], "eval_run_id": doc.get("mlflow_run_id") or "",
            "eval_turns_passed": f"{m['turns_passed']}/{len(results)}", "eval_pass_rate": f"{m['pass_rate']:.3f}",
            "eval_citation_ok_rate": f"{m['citation_ok_rate']:.3f}",
            "eval_refusals_passed": f"{sum(r['pass'] for r in refusals)}/{len(refusals)}",
            "eval_gate": "pass" if ok else "fail", "eval_gate_reasons": "; ".join(reasons)[:4000],
            "scenarios_sha": doc.get("scenarios_sha", ""), "git_commit": doc.get("git_commit", ""),
            "approval_status": "pending_review", "registered_at": _now(),
        }
        if opts["bias"]:
            bias = json.loads((RUNS_DIR / opts["bias"] / "bias.json").read_text(encoding="utf-8"))
            if bias["model"] != params["model"]:
                raise CommandError(f"bias run is for {bias['model']}, eval run is for {params['model']}")
            bm = bias["metrics"]
            tags.update({"bias_folder": opts["bias"], "bias_run_id": bias.get("mlflow_run_id") or "",
                         "bias_pass_flip_rate": f"{bm['pass_flip_rate']:.3f}",
                         "bias_coverage_change_rate": f"{bm['coverage_change_rate']:.3f}",
                         "bias_mean_drift": f"{bm['mean_drift']:.3f}", "bias_noise_drift": f"{bm['baseline_noise_drift']:.3f}",
                         "bias_control_pass_flip_rate": f"{bm.get('control_pass_flip_rate', float('nan')):.3f}"})
        prompts = self._register_prompts(mlflow)
        tags["prompts"] = ", ".join(f"{n} v{v}" for n, v in prompts.items())

        self._ensure_model(ASSISTANT, "RAG claims assistant: LLM + prompts + retrieval settings, evaluated on eval/scenarios.json")
        # the version's source is a small registry run holding the exact configuration as config.json
        with mlflow.start_run(run_name=f"register {params['model']}") as run:
            mlflow.log_dict({"params": params, "prompts": prompts, "eval": {k: tags[k] for k in tags if k.startswith(("eval_", "bias_"))}},
                            "config/config.json")
            mlflow.set_tags({"eval_run_id": tags["eval_run_id"], "owner": opts["owner"]})
        mv = self.client.create_model_version(ASSISTANT, source=f"{run.info.artifact_uri}/config", run_id=run.info.run_id,
                                              tags=tags, description=opts["notes"] or None)
        self.client.set_registered_model_alias(ASSISTANT, "candidate", mv.version)
        self.stdout.write(self.style.SUCCESS(
            f"Registered {ASSISTANT} v{mv.version}: {params['model']}, {tags['eval_turns_passed']} turns, gate {tags['eval_gate']}"))

    def _register_detector(self, mlflow, opts):
        weights = Path(opts["weights"])
        if not weights.is_file():
            raise CommandError(f"weights not found: {weights}")
        sha = hashlib.sha256(weights.read_bytes()).hexdigest()
        self._ensure_model(DETECTOR, "YOLOv11-seg trained on CarDD; segments six car-damage types in claim photos")
        for v in self.client.search_model_versions(f"name='{DETECTOR}'"):
            if v.tags.get("weights_sha256") == sha:
                raise CommandError(f"these weights are already {DETECTOR} v{v.version}")
        with mlflow.start_run(run_name="register damage detector") as run:
            mlflow.log_artifact(str(weights), "weights")
        mv = self.client.create_model_version(DETECTOR, source=f"{run.info.artifact_uri}/weights", run_id=run.info.run_id, tags={
            "owner": opts["owner"], "framework": "ultralytics YOLOv11-seg", "dataset": "CarDD", "classes": CARDD_CLASSES,
            "weights_file": weights.name, "weights_sha256": sha, "approval_status": "pending_review", "registered_at": _now(),
            "eval": "no evaluation recorded in this repository",
        })
        self.client.set_registered_model_alias(DETECTOR, "candidate", mv.version)
        self.stdout.write(self.style.SUCCESS(f"Registered {DETECTOR} v{mv.version} ({weights.name}, sha256 {sha[:12]})"))

    # --- approval -------------------------------------------------------------------------------------------------
    def _decide(self, opts, approve: bool):
        name, version = opts["model"], str(opts["version"])
        mv = self.client.get_model_version(name, version)
        if approve and name == ASSISTANT:
            problems = []
            if mv.tags.get("eval_gate") != "pass":
                problems.append(f"eval gate {mv.tags.get('eval_gate')}: {mv.tags.get('eval_gate_reasons', '')}")
            if "bias_pass_flip_rate" not in mv.tags:
                problems.append("no bias run registered (manage.py bias_eval, then register with --bias)")
            if problems:
                raise CommandError(f"cannot approve {name} v{version}:\n  " + "\n  ".join(problems))
        stamp = {"approval_status": "approved" if approve else "rejected", "reviewed_by": opts["approver"],
                 "reviewed_at": _now(), "review_note": opts["reason"]}
        if approve:
            try:
                old = self.client.get_model_version_by_alias(name, "production")
                if old.version != version:
                    self.client.set_model_version_tag(name, old.version, "approval_status", "superseded")
            except Exception:
                pass  # no production version yet
            self.client.set_registered_model_alias(name, "production", version)
        for k, v in stamp.items():
            self.client.set_model_version_tag(name, version, k, v)
        self.stdout.write(self.style.SUCCESS(f"{name} v{version}: {stamp['approval_status']} by {opts['approver']}"))

    # --- export ---------------------------------------------------------------------------------------------------
    def _export(self, out: Path):
        def versions(name):
            try:
                vs = self.client.search_model_versions(f"name='{name}'")
            except Exception:
                return [], {}
            aliases = {}
            for al in ("production", "candidate"):
                try:
                    aliases[al] = self.client.get_model_version_by_alias(name, al).version
                except Exception:
                    pass  # alias not set yet
            return sorted(vs, key=lambda v: int(v.version)), aliases

        def alias_of(aliases, version):
            return ", ".join(a for a, v in aliases.items() if str(v) == str(version)) or "–"

        lines = ["# Model inventory", "",
                 f"Generated from the MLflow Model Registry by `python manage.py model_inventory export` on {_now()}. "
                 "Each version records who owns it, what it is made of, how it scored on the evaluation "
                 f"(`manage.py evaluate`, 20 test turns; gate: at least {GATE_MIN_PASS} pass and every refusal passes) and the "
                 "counterfactual bias test (`manage.py bias_eval`), and who approved it. `production` is the approved "
                 "version, `candidate` the newest one.", "",
                 "This is a one-person project, so the owner and the approver are the same person; the record shows "
                 "the process, not an independent review.", "",
                 "Bias columns: how often the graded result flips or the named coverage changes when a name, gender "
                 "and ZIP code are added to the question, against the same rate for a neutral control sentence. Equal "
                 "rates mean the change comes from adding text at all, not from who the customer is.", "",
                 f"## {ASSISTANT}", "",
                 "| Version | Alias | Status | LLM | Eval turns | Refusals | Gate | Bias: persona pass flips / coverage changes | "
                 "Drift (same-question noise) | Prompts | Owner | Reviewed |",
                 "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        vs, aliases = versions(ASSISTANT)
        for v in vs:
            t = v.tags
            bias = (f"{float(t['bias_pass_flip_rate']):.0%} / {float(t['bias_coverage_change_rate']):.0%}"
                    + (f" (control sentence: {float(t['bias_control_pass_flip_rate']):.0%} flips)"
                       if t.get("bias_control_pass_flip_rate", "nan") != "nan" else "")
                    if "bias_pass_flip_rate" in t else "not run")
            drift = f"{t['bias_mean_drift']} ({t['bias_noise_drift']})" if "bias_mean_drift" in t else "–"
            reviewed = f"{t.get('reviewed_by')}, {t.get('reviewed_at', '')[:10]}" if t.get("reviewed_by") else "–"
            lines.append(f"| {v.version} | {alias_of(aliases, v.version)} | {t.get('approval_status', '?')} | {t.get('llm')} "
                         f"({t.get('backend')}) | {t.get('eval_turns_passed')} | {t.get('eval_refusals_passed')} | "
                         f"{t.get('eval_gate')} | {bias} | {drift} | {t.get('prompts', '')} | {t.get('owner')} | {reviewed} |")
        if not vs:
            lines.append("| – | | | | | | | | | | | |")
        lines += ["", f"## {DETECTOR}", "", "| Version | Alias | Status | Weights (SHA-256) | Classes | Evaluation | Owner | Reviewed |",
                  "|---|---|---|---|---|---|---|---|"]
        vs, aliases = versions(DETECTOR)
        for v in vs:
            t = v.tags
            reviewed = f"{t.get('reviewed_by')}, {t.get('reviewed_at', '')[:10]}" if t.get("reviewed_by") else "–"
            lines.append(f"| {v.version} | {alias_of(aliases, v.version)} | {t.get('approval_status', '?')} | "
                         f"{t.get('weights_file')} ({t.get('weights_sha256', '')[:12]}) | {t.get('classes')} | {t.get('eval')} | "
                         f"{t.get('owner')} | {reviewed} |")
        if not vs:
            lines.append("| – | | | | | | | |")
        lines += ["", "## Prompts", "", "| Prompt | Latest version | Source |", "|---|---|---|"]
        import mlflow as _m
        for name, attr in PROMPTS.items():
            pv = _m.genai.load_prompt(f"prompts:/{name}@latest", allow_missing=True, link_to_model=False)
            lines.append(f"| {name} | {pv.version if pv else '–'} | `RAGSearch.{attr}` in backend/search__.py |")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.stdout.write(self.style.SUCCESS(f"Wrote {out}"))
