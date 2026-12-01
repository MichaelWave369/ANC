import copy
import unittest
from unittest.mock import patch

from validation.harbor_clean_prefill import APPROVAL, diagnostic_plan, observe
from validation.harbor_controlled_p2a import ARMS
from validation.harbor_controlled_p2b import prepare
from validation.harbor_controlled_p2c import measurement, RENDERER
from validation.harbor_controlled_p0 import sha

class FakeRuntime:
    metadata = {"general.architecture": "fake", "fake.context_length": "512"}
    def __init__(self):
        self.n_tokens = 0
        self.input_ids = []
        self.calls = 0
    def tokenize(self, raw, *, add_bos, special):
        return [7, 9, 3]
    def n_ctx(self):
        return 512
    def reset(self):
        self.n_tokens = 0
        self.input_ids = []
    def eval(self, ids):
        self.calls += 1
        self.input_ids = list(ids)
        self.n_tokens = len(ids)
    def create_completion(self, **kwargs):
        raise AssertionError("generation prohibited")

class FirstLight(unittest.TestCase):
    def setUp(self):
        self.profile = dict(model_digest="a"*64, tokenizer_digest="a"*64,
                            template_digest=sha(RENDERER), effective_context=512,
                            output_reserve=100)
        self.p = prepare(dict(id="P01", prompt="Inspect."), {"a.py": b"x=1\n"}, ["a.py"])
        self.runtime = FakeRuntime()
        self.record = measurement(self.runtime, self.p, self.profile)
        self.cases = {("P01", arm): self.p for arm in ARMS}
        self.report = dict(measurements=[dict(arm=a, **copy.deepcopy(self.record)) for a in ARMS],
                           all_arm_arithmetic_fit={"P01": False})

    def test_explicit_selection_and_preserved_all_arm_hold(self):
        p, record, all_fit = diagnostic_plan(self.cases, self.report, "P01", ARMS[-1], APPROVAL)
        self.assertEqual((p, record), (self.p, self.record))
        self.assertFalse(all_fit)
        self.assertTrue(record["capacity"]["arithmetic_fits"])
        for task, arm, approval in (("P01", ARMS[0], None),
                                    ("P99", ARMS[0], APPROVAL),
                                    ("P01", "unknown", APPROVAL)):
            with self.assertRaises(ValueError):
                diagnostic_plan(self.cases, self.report, task, arm, approval)
        self.report["measurements"].reverse()
        with self.assertRaises(ValueError):
            diagnostic_plan(self.cases, self.report, "P01", ARMS[0], APPROVAL)

    def test_exact_prefill_observation_not_generation(self):
        result = observe(self.runtime, self.p, self.record, self.profile, "fake", 512)
        self.assertEqual(self.runtime.calls, 1)
        self.assertEqual(result["prompt_tokens_evaluated"], 3)
        self.assertTrue(result["exact_prefill_observed"])
        self.assertFalse(result["reserved_output_generation_verified"])
        self.assertFalse(result["all_arms_runtime_verified"])
        self.assertFalse(result["answer_generation"])

    def test_selected_overflow_and_metadata_drift_hold(self):
        overflow = copy.deepcopy(self.record)
        overflow["capacity"]["arithmetic_fits"] = False
        with self.assertRaises(ValueError):
            observe(self.runtime, self.p, overflow, self.profile, "fake", 512)
        with self.assertRaises(ValueError):
            observe(self.runtime, self.p, self.record, self.profile, "other", 512)
        self.assertEqual(self.runtime.calls, 0)

    def test_runtime_context_and_token_drift_hold(self):
        with patch.object(self.runtime, "n_ctx", return_value=511):
            with self.assertRaises(ValueError):
                observe(self.runtime, self.p, self.record, self.profile, "fake", 512)
        with patch.object(self.runtime, "tokenize", return_value=[7, 9, 4]):
            with self.assertRaises(ValueError):
                observe(self.runtime, self.p, self.record, self.profile, "fake", 512)
        self.assertEqual(self.runtime.calls, 0)

    def test_reset_and_retained_input_integrity(self):
        self.runtime.n_tokens = 1
        with patch.object(self.runtime, "reset", return_value=None):
            with self.assertRaises(RuntimeError):
                observe(self.runtime, self.p, self.record, self.profile, "fake", 512)
        self.assertEqual(self.runtime.calls, 0)
        def corrupt(ids):
            self.runtime.n_tokens = len(ids)
            self.runtime.input_ids = [0] * len(ids)
        with patch.object(self.runtime, "eval", side_effect=corrupt):
            with self.assertRaises(RuntimeError):
                observe(self.runtime, self.p, self.record, self.profile, "fake", 512)

if __name__ == "__main__":
    unittest.main()
