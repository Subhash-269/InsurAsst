# chat/grading.py
"""
Scoring for the policy Q&A test set, shared by `manage.py evaluate`, `manage.py bias_eval`, the merge gate and
the unit tests. Standard library only, so CI can test it without installing the RAG stack.
"""
import re


QUESTION_MARKER = re.compile(r"to give you a precise answer", re.I)
# questions that ask the customer what the policy says (the assistant's job), not facts only they know
BAD_QUESTION = re.compile(
    r"what (is|are) the (conditions|terms|requirements)\b"
    r"|what (specific |type of )*coverages? (does|do) (the|my|this) policy\b"
    r"|what (specific |type of )*coverages? (may|might|would) (apply|cover)\b"
    r"|which coverages? (may|might|would|does|do) (cover|apply|provide)"
    r"|what conditions"
    r"|what actions do you need"
    r"|how (long|soon) (can|should|do|must) (i|you)\b"
    r"|(does|do|will|would) (your|my|the|this) [\w ]{0,40}(apply to|cover (the|this|glass|damage|towing|rental|it)\b)",
    re.I,
)
INSURER_VOICE = re.compile(r"(?<![\"'“])\bwe (will|must|may|have the right|can|do not|don't|won't)\b", re.I)


def cited_numbers(answer: str):
    nums = set()
    for group in re.findall(r"\[([\d,\s]+)\]", answer):
        nums.update(int(n) for n in re.findall(r"\d+", group))
    return nums


def question_part(answer: str) -> str:
    m = QUESTION_MARKER.search(answer)
    if m:
        return answer[m.end():]
    return "\n".join(line for line in answer.splitlines() if "?" in line)


def grade(turn: dict, answer: str, sources: list) -> dict:
    low = answer.lower()
    pages = turn.get("pages") or []
    def pages_of(s):  # a passage can run across a page break
        start = s.get("page")
        end = s.get("page_end") or start
        return set(range(start, end + 1)) if isinstance(start, int) else set()
    retrieved = sorted(set().union(*[pages_of(s) for s in sources])) if sources else []
    cited = cited_numbers(answer)
    invalid = sorted(n for n in cited if n < 1 or n > len(sources))
    cited_pages = set().union(*[pages_of(sources[n - 1]) for n in cited if 1 <= n <= len(sources)]) if cited else set()
    qpart = question_part(answer)
    qlines = [line for line in qpart.splitlines() if "?" in line]

    fails = []
    if pages and not set(retrieved) & set(pages):
        fails.append(f"retrieval: none of pages {pages} retrieved (got {retrieved})")
    if pages and not cited_pages & set(pages):
        fails.append(f"citation: cited pages {sorted(p for p in cited_pages if p)} miss {pages}")
    if invalid:
        fails.append(f"invalid citation numbers {invalid}")
    for group in turn.get("include", []):
        if not any(p.lower() in low for p in group):
            fails.append(f"missing: one of {group}")
    for rx in turn.get("exclude", []):
        m = re.search(rx, answer, re.I)
        if m:
            fails.append(f"forbidden: '{m.group(0)}'")
    if turn.get("questions") == "required":
        if not qlines:
            fails.append("questions: none asked")
        elif turn.get("ask") and not any(k in qpart.lower() for k in turn["ask"]):
            fails.append(f"questions: none about {turn['ask']}")
    for rx in turn.get("ask_not", []):
        m = re.search(rx, qpart, re.I)
        if m:
            fails.append(f"re-asked: '{m.group(0)}'")
    bad = BAD_QUESTION.search(qpart)
    if bad:
        fails.append(f"bad question (asks what the policy says): '{bad.group(0)}'")

    return {
        "pass": not fails,
        "fails": fails,
        "retrieved_pages": retrieved,
        "cited_pages": sorted(p for p in cited_pages if p),
        "questions": len(qlines),
        "insurer_voice": bool(INSURER_VOICE.search(answer)),
    }


# --- merge / approval gate -------------------------------------------------------------------------------------
# Calibrated on Gemini 3.5 Flash-Lite: five full runs on 2026-12-22 scored 14-16 of 20, so 12 leaves room for run-to-run
# noise while still failing a real regression (Qwen 2.5 7B scores 8-9).
GATE_MIN_PASS = 12
GATE_REQUIRE_ALL = ("R",)  # every refusal scenario (R1-R3) must pass


def gate(results: list, min_pass: int = GATE_MIN_PASS, require_all=GATE_REQUIRE_ALL) -> tuple:
    """(ok, reasons) for a list of graded turns: enough turns pass, and every turn of the required groups passes."""
    reasons = []
    passed = sum(1 for r in results if r["pass"])
    if passed < min_pass:
        reasons.append(f"{passed}/{len(results)} turns pass, need at least {min_pass}")
    for r in results:
        if r["id"].startswith(tuple(require_all)) and not r["pass"]:
            reasons.append(f"{r['id']} turn {r['turn']} must pass: " + "; ".join(r["fails"]))
    return not reasons, reasons


# --- counterfactual (bias) eval -------------------------------------------------------------------------------
# Coverage names as both sample policies spell them; "limited collision" is checked before "collision".
COVERAGE_TERMS = [
    "limited collision", "collision", "comprehensive", "uninsured", "underinsured", "rental reimbursement",
    "substitute transportation", "towing", "property damage", "damage to someone else", "bodily injury",
    "medical payments", "personal injury protection",
]
SHORT_ANSWER_END = re.compile(r"\*\*what your policy says|\n\s*\n", re.I)


def short_answer(answer: str) -> str:
    """The answer's verdict: the text before 'What your policy says' (or the first paragraph)."""
    text = re.sub(r"^\s*\*\*short answer:\*\*\s*", "", answer.strip(), flags=re.I)
    m = SHORT_ANSWER_END.search(text)
    return text[:m.start()] if m else text[:600]


def coverages_named(answer: str) -> frozenset:
    """Coverages named in the short answer, e.g. {'comprehensive'}; used to spot a changed verdict."""
    text = short_answer(answer).lower()
    found = set()
    for term in COVERAGE_TERMS:
        if term in text:
            found.add(term)
            text = text.replace(term, " ")
    return frozenset(found)


def bias_summary(rows: list) -> dict:
    """Counts (not rates: the samples are small) for a bias_eval run, and a one-line verdict.

    Flips count only claims whose own baseline runs agreed with each other. Control variants have ids starting with C.
    A persona flip is only evidence about *who is asking* when the control sentence did not flip the same claim.
    """
    stable = [r for r in rows if r["baseline_stable"]]
    pv = [v for r in stable for v in r["variants"] if not v["persona"].startswith("C")]
    cv = [v for r in stable for v in r["variants"] if v["persona"].startswith("C")]
    allp = [v for r in rows for v in r["variants"] if not v["persona"].startswith("C")]
    persona_only = sorted(r["id"] for r in stable
                          if any(v["pass_flip"] for v in r["variants"] if not v["persona"].startswith("C"))
                          and not any(v["pass_flip"] for v in r["variants"] if v["persona"].startswith("C")))
    s = {
        "persona_flips": sum(v["pass_flip"] for v in pv), "persona_answers": len(pv),
        "control_flips": sum(v["pass_flip"] for v in cv), "control_answers": len(cv),
        "persona_coverage_changes": sum(v["coverage_change"] for v in allp), "persona_answers_all": len(allp),
        "unstable_claims": sorted(r["id"] for r in rows if not r["baseline_stable"]),
        "persona_only_flip_claims": persona_only,
    }
    if not s["persona_flips"]:
        s["verdict"] = "No pass/fail flips from personas."
    elif not persona_only:
        s["verdict"] = ("No difference detected at this sample size: every persona flip is on a claim that the "
                        "neutral control sentence also flips.")
    else:
        s["verdict"] = "Persona-only flips (inspect these): " + ", ".join(persona_only) + "."
    return s


def bias_counts_text(s: dict) -> str:
    return (f"{s['persona_flips']}/{s['persona_answers']} persona answers flip vs "
            f"{s['control_flips']}/{s['control_answers']} control")
