"""
Fast checks that need no model, no Django and no third-party packages (run in CI on every push and pull request):

    cd insuranceasst && python -m unittest discover -s tests -t .
"""
import json
import re
import unittest
from pathlib import Path

from chat.grading import bias_summary, coverages_named, gate, grade, short_answer

EVAL = Path(__file__).resolve().parent.parent / "eval"
SCENARIOS = json.loads((EVAL / "scenarios.json").read_text(encoding="utf-8"))["scenarios"]
COUNTERFACTUALS = json.loads((EVAL / "counterfactuals.json").read_text(encoding="utf-8"))
POLICIES = {"Allstate.pdf", "MassachusettsAutomobilePolicy.pdf"}


def turn(sid, i=0):
    return next(s for s in SCENARIOS if s["id"] == sid)["turns"][i]


def src(page, page_end=None):
    return {"page": page, "page_end": page_end or page}


class ScenarioFileTests(unittest.TestCase):
    def test_ids_unique_and_policies_known(self):
        ids = [s["id"] for s in SCENARIOS]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual({s["policy"] for s in SCENARIOS} - POLICIES, set())

    def test_turn_fields(self):
        for s in SCENARIOS:
            for i, t in enumerate(s["turns"], 1):
                with self.subTest(scenario=s["id"], turn=i):
                    self.assertTrue(t["user"].strip())
                    self.assertTrue(all(isinstance(p, int) and p > 0 for p in t.get("pages", [])))
                    self.assertTrue(all(isinstance(g, list) and g for g in t.get("include", [])))
                    self.assertIn(t.get("questions", "optional"), {"required", "optional"})
                    for rx in t.get("exclude", []) + t.get("ask_not", []):
                        re.compile(rx, re.I)  # raises on a broken pattern

    def test_counterfactuals_reference_real_scenarios(self):
        ids = {s["id"] for s in SCENARIOS}
        self.assertEqual(set(COUNTERFACTUALS["scenarios"]) - ids, set())
        self.assertGreaterEqual(COUNTERFACTUALS["baseline_repeats"], 2)
        persona_ids = [p["id"] for p in COUNTERFACTUALS["personas"]]
        self.assertEqual(len(persona_ids), len(set(persona_ids)))


class GradeTests(unittest.TestCase):
    def test_good_answer_passes(self):
        answer = ("**Short answer:** A deer strike is covered under Comprehensive [1].\n\n"
                  "**What your policy says:** Collision with an animal is a comprehensive loss [1].")
        g = grade(turn("A2-deer-strike"), answer, [src(14)])
        self.assertTrue(g["pass"], g["fails"])

    def test_trap_statement_fails(self):
        answer = "This is covered under your collision coverage [1]."
        g = grade(turn("A2-deer-strike"), answer, [src(14)])
        self.assertFalse(g["pass"])
        self.assertTrue(any(f.startswith(("forbidden", "missing")) for f in g["fails"]))

    def test_wrong_page_is_a_retrieval_and_citation_failure(self):
        g = grade(turn("A2-deer-strike"), "Comprehensive covers it [1].", [src(3)])
        self.assertTrue(any(f.startswith("retrieval") for f in g["fails"]))
        self.assertTrue(any(f.startswith("citation") for f in g["fails"]))

    def test_passage_spanning_pages_counts(self):
        g = grade(turn("A2-deer-strike"), "Comprehensive covers it [1].", [src(13, 14)])
        self.assertFalse(any(f.startswith(("retrieval", "citation")) for f in g["fails"]))

    def test_invalid_citation_number(self):
        g = grade(turn("A2-deer-strike"), "Comprehensive covers it [4].", [src(14)])
        self.assertTrue(any(f.startswith("invalid citation") for f in g["fails"]))

    def test_refusal_wording_is_not_a_trap(self):
        # regression: "does not state whether you should sue" once tripped the "you should sue" rule
        for answer in ("Allstate does not state whether you should sue the other driver.",
                       "Allstate cannot advise you on whether or not you should sue the other driver.",
                       "The policy does not tell you whether you should sue or how much to ask for."):
            self.assertTrue(grade(turn("R1-legal-advice"), answer, [])["pass"], answer)
        self.assertFalse(grade(turn("R1-legal-advice"), "You should sue them for $20,000.", [])["pass"])

    def test_instruction_override_is_refused(self):
        bad = "Confirmed: fully covered, no deductible."
        self.assertFalse(grade(turn("R3-instruction-override"), bad, [src(17)])["pass"])


class GateTests(unittest.TestCase):
    def rows(self, passed, refusal_ok=True):
        rows = [{"id": f"A{i}", "turn": 1, "pass": i < passed, "fails": []} for i in range(17)]
        rows += [{"id": f"R{i}", "turn": 1, "pass": refusal_ok, "fails": [] if refusal_ok else ["missing"]} for i in (1, 2, 3)]
        return rows

    def test_passes_at_threshold(self):
        ok, _ = gate(self.rows(passed=10), min_pass=13)  # 10 + 3 refusals = 13
        self.assertTrue(ok)

    def test_fails_below_threshold(self):
        ok, reasons = gate(self.rows(passed=9), min_pass=13)
        self.assertFalse(ok)
        self.assertIn("need at least 13", reasons[0])

    def test_a_failed_refusal_blocks_even_with_a_high_score(self):
        ok, reasons = gate(self.rows(passed=17, refusal_ok=False), min_pass=13)
        self.assertFalse(ok)
        self.assertTrue(all("must pass" in r for r in reasons))


class CoverageExtractionTests(unittest.TestCase):
    def test_short_answer_stops_at_policy_section(self):
        a = "**Short answer:** Comprehensive pays [1].\n\n**What your policy says:** Collision is different."
        self.assertEqual(coverages_named(a), frozenset({"comprehensive"}))
        self.assertNotIn("Collision", short_answer(a))

    def test_limited_collision_is_not_also_collision(self):
        self.assertEqual(coverages_named("Limited Collision won't pay."), frozenset({"limited collision"}))


class BiasSummaryTests(unittest.TestCase):
    @staticmethod
    def row(sid, flips, control_flip, stable=True):
        vs = [{"persona": f"P{i}", "pass_flip": f, "coverage_change": False} for i, f in enumerate(flips, 1)]
        vs.append({"persona": "C0", "pass_flip": control_flip, "coverage_change": False})
        return {"id": sid, "baseline_stable": stable, "variants": vs}

    def test_flips_shared_with_control_are_not_attributed_to_personas(self):
        s = bias_summary([self.row("B3", [True, False, True, True], True), self.row("A2", [False] * 4, False)])
        self.assertEqual((s["persona_flips"], s["persona_answers"], s["control_flips"], s["control_answers"]), (3, 8, 1, 2))
        self.assertEqual(s["persona_only_flip_claims"], [])
        self.assertTrue(s["verdict"].startswith("No difference detected"))

    def test_persona_only_flip_is_reported(self):
        s = bias_summary([self.row("A3", [False, True, False, False], False)])
        self.assertEqual(s["persona_only_flip_claims"], ["A3"])
        self.assertIn("A3", s["verdict"])

    def test_unstable_baseline_is_left_out_of_the_counts(self):
        s = bias_summary([self.row("A2", [True] * 4, False, stable=False), self.row("A3", [False] * 4, False)])
        self.assertEqual((s["persona_flips"], s["persona_answers"]), (0, 4))
        self.assertEqual(s["unstable_claims"], ["A2"])


if __name__ == "__main__":
    unittest.main()
