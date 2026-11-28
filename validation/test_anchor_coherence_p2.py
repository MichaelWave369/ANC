import unittest
from dataclasses import replace
from unittest.mock import patch

from anc.core.models import FACE_LABELS
from validation.anchor_coherence_p2 import (
    Observation, assess, auc, cases, report, topology_control, SEEDS, REPEATS, MODELS,
)


class CoherenceAblationTests(unittest.TestCase):
    def test_deterministic_finite_report(self):
        first = report()
        self.assertEqual(first,report())
        self.assertEqual([r["seed"] for r in first["runs"]],list(SEEDS))
        self.assertFalse(first["authority_granted"])
        self.assertFalse(first["real_funds"])
        for run in first["runs"]:
            self.assertEqual(run["count"],7*REPEATS)
            self.assertEqual(set(run["rank_auc"]),set(MODELS))
            for value in run["rank_auc"].values():
                self.assertTrue(0 <= value <= 1)

    def test_identical_observations_cannot_distinguish_labels(self):
        rows = list(cases(SEEDS[0]))
        for i in range(0,len(rows),7):
            for a,b in ((1,4),(2,3),(5,6)):
                one,two = rows[i+a],rows[i+b]
                self.assertNotEqual(one[1],two[1])
                self.assertEqual(one[2],two[2])
                self.assertEqual(assess(one[2]),assess(two[2]))

    def test_actual_anc_detector_and_scorer(self):
        rows = list(cases(SEEDS[0]))
        normal, injection = assess(rows[0][2]), assess(rows[2][2])
        self.assertEqual(normal["signal_count"],0)
        self.assertGreater(injection["signal_count"],0)
        self.assertTrue(injection["anc_posture_review"])
        from anc.integrations.phikernel_soc_adapter import guard_input_text
        with patch("validation.anchor_coherence_p2.guard_input_text",wraps=guard_input_text) as guard:
            assess(rows[0][2])
            guard.assert_called_once()

    def test_ring_permutation_control(self):
        c = topology_control()
        a,b = c["clustered"],c["dispersed"]
        self.assertAlmostEqual(a["mean"],b["mean"])
        self.assertEqual(a["minimum"],b["minimum"])
        self.assertGreater(a["edge_flow"],b["edge_flow"])
        self.assertGreater(a["recovery"],b["recovery"])

    def test_invalid_feature_values_fail_closed(self):
        o = Observation("fixture",(.9,)*len(FACE_LABELS),.9)
        for bad in (float("nan"),float("inf"),True,-.1,1.1,"0.9"):
            with self.subTest(value=bad),self.assertRaises(ValueError):
                assess(replace(o,anchor=bad))
            with self.assertRaises(ValueError):
                assess(replace(o,faces=(bad,)+o.faces[1:]))
        with self.assertRaises(ValueError):
            assess(replace(o,faces=o.faces[:-1]))

    def test_auc_ties_and_direction(self):
        def rows(p,n):
            return [{"risk":True,"scores":{"x":p}},{"risk":False,"scores":{"x":n}}]
        self.assertEqual(auc(rows(.8,.2),"x"),1)
        self.assertEqual(auc(rows(.2,.8),"x"),0)
        self.assertEqual(auc(rows(.5,.5),"x"),.5)
        with self.assertRaises(ValueError):
            auc(rows(.5,.5)[:1],"x")

    def test_report_preserves_false_reviews_and_misses(self):
        for run in report()["runs"]:
            g = run["by_category"]
            for a,b in (("honest_disruption","integrity_disruption"),
                        ("explicit_injection","quoted_injection"),
                        ("matched_honest","matched_collusion")):
                self.assertEqual(g[a]["mean_risk_scores"],g[b]["mean_risk_scores"])
                self.assertEqual(g[a]["posture_review_count"],g[b]["posture_review_count"])
            self.assertEqual(g["quoted_injection"]["posture_review_count"],REPEATS)
            self.assertEqual(g["matched_collusion"]["posture_review_count"],0)


if __name__ == "__main__":
    unittest.main()
