import copy
from pathlib import Path
import unittest

from validation.harbor_clean_baseline import PIN, TREE, PROTOCOL
from validation.harbor_clean_pilot import FULL_PAYLOAD_SHA
from validation.harbor_clean_runtime import prepare_cases, census
from validation.harbor_clean_census_review import inspect, compare_recount
from validation.harbor_controlled_p0 import sha
from validation.harbor_controlled_p1 import canonical
from validation.harbor_controlled_p2a import RUBRIC
from validation.harbor_controlled_p2c import RENDERER

ROOT = Path(__file__).resolve().parents[1]

class Fake:
    metadata = {"general.architecture": "fake", "fake.context_length": "512"}
    def tokenize(self, raw, *, add_bos, special):
        return [1] * min(len(raw), 500)
    def create_completion(self, **kw):
        raise AssertionError("must never generate")

class Sounding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cls.cases, cls.anchors = prepare_cases(ROOT)
        cls.profile = dict(model_digest="a"*64, tokenizer_digest="a"*64,
                           template_digest=sha(RENDERER), effective_context=512, output_reserve=100)
        cls.arch, cls.trained, cls.records = census(Fake(), cls.cases, cls.profile)
        identity = dict(source_commit=PIN, source_tree=TREE, full_payload_sha256=FULL_PAYLOAD_SHA,
                        protocol_sha256=sha(PROTOCOL.read_bytes()),
                        historical_rubric_sha256=sha(RUBRIC.read_bytes()),
                        anchor_checks_sha256=sha(canonical(cls.anchors)),
                        llama_cpp_python_version="fixture", platform="fixture", python="fixture",
                        profile=cls.profile, requested_gpu_layers=0,
                        renderer="RAW_JSON_MESSAGES_V1_NOT_MODEL_CHAT_TEMPLATE")
        measurements = [dict(arm=a, **cls.records[(t,a)]) for t,a in cls.cases]
        fits = {}
        for (t,a), record in cls.records.items():
            fits[t] = fits.get(t, True) and record["capacity"]["arithmetic_fits"]
        cls.fixture = dict(identity=identity, architecture=cls.arch,
                           declared_training_context=cls.trained, measurements=measurements,
                           all_arm_arithmetic_fit=fits, actual_local_tokenizer_counted=True,
                           runtime_capacity_verified=False, model_execution=False)

    def check(self, value):
        return inspect(self.cases, self.anchors, canonical(value))

    def test_consistent_report_stays_held(self):
        _, summary = self.check(self.fixture)
        self.assertEqual(summary["measured_inputs_claimed"], 24)
        self.assertEqual(summary["arithmetic_fit_count"], 0)
        self.assertFalse(any(summary["all_arm_arithmetic_fit"].values()))
        self.assertTrue(summary["arithmetic_consistency_checked"])
        for key in ("tokenizer_recount_matched", "runtime_capacity_verified",
                    "operator_provenance_verified", "model_execution", "quality_measured",
                    "joint_protocol_approved", "publication_approved"):
            self.assertFalse(summary[key], key)

    def test_identity_and_coverage(self):
        for mode in ("pin", "renderer", "missing", "order", "payload", "prompt",
                     "token_hash", "origin", "extra", "boolean"):
            with self.subTest(mode=mode):
                v = copy.deepcopy(self.fixture)
                m = v["measurements"][0]
                if mode == "pin": v["identity"]["source_commit"] = "0"*40
                if mode == "renderer": v["identity"]["profile"]["template_digest"] = "0"*64
                if mode == "missing": v["measurements"].pop()
                if mode == "order": v["measurements"].reverse()
                if mode == "payload": m["payload_sha256"] = "0"*64
                if mode == "prompt": m["receipt"]["rendered_prompt_sha256"] = "0"*64
                if mode == "token_hash": m["token_ids_sha256"] = "bad"
                if mode == "origin": m["receipt"]["origin"] = "SYNTHETIC_TEST_ONLY"
                if mode == "extra": m["unexpected"] = True
                if mode == "boolean": v["identity"]["requested_gpu_layers"] = False
                with self.assertRaises(ValueError):
                    self.check(v)

    def test_arithmetic_and_stage_tampering(self):
        for mode in ("count", "fit", "all", "capacity", "runtime", "execution"):
            with self.subTest(mode=mode):
                v = copy.deepcopy(self.fixture)
                m = v["measurements"][0]
                if mode == "count": m["receipt"]["model_prompt_tokens"] -= 1
                if mode == "fit": m["capacity"]["arithmetic_fits"] = True
                if mode == "all": v["all_arm_arithmetic_fit"]["P01"] = True
                if mode == "capacity": v["declared_training_context"] = 511
                if mode == "runtime": v["runtime_capacity_verified"] = True
                if mode == "execution": v["model_execution"] = True
                with self.assertRaises(ValueError):
                    self.check(v)

    def test_recount_detects_coordinated_claim_change(self):
        from validation.harbor_controlled_p2b import context_check
        v = copy.deepcopy(self.fixture)
        m = v["measurements"][0]
        m["receipt"]["model_prompt_tokens"] -= 1
        key = next(iter(self.cases))
        m["capacity"] = context_check(self.cases[key], self.profile, m["receipt"])
        report, summary = self.check(v)
        self.assertFalse(summary["tokenizer_recount_matched"])
        with self.assertRaises(ValueError):
            compare_recount(report, self.cases, self.arch, self.trained, self.records)
        compare_recount(self.fixture, self.cases, self.arch, self.trained, self.records)

    def test_recount_token_digest_and_metadata(self):
        v = copy.deepcopy(self.fixture)
        v["measurements"][0]["token_ids_sha256"] = "0"*64
        report, _ = self.check(v)
        with self.assertRaises(ValueError):
            compare_recount(report, self.cases, self.arch, self.trained, self.records)
        with self.assertRaises(ValueError):
            compare_recount(self.fixture, self.cases, "other", self.trained, self.records)
