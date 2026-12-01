import copy
from pathlib import Path
import unittest

from validation.harbor_clean_baseline import PIN, TREE, PROTOCOL
from validation.harbor_clean_pilot import FULL_PAYLOAD_SHA
from validation.harbor_clean_runtime import prepare_cases, census
from validation.harbor_clean_pilot_integrity import review
from validation.harbor_controlled_p0 import sha
from validation.harbor_controlled_p1 import canonical
from validation.harbor_controlled_p2a import ARMS, RUBRIC
from validation.harbor_controlled_p2c import RENDERER
from validation.harbor_controlled_p2d import SETTINGS, split_review

ROOT = Path(__file__).resolve().parents[1]

class Fake:
    metadata = {"general.architecture": "fake", "fake.context_length": "512"}
    def __init__(self, count):
        self.count = count
    def tokenize(self, raw, *, add_bos, special):
        return [1] * self.count

class Witness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.tasks, cls.cases, cls.anchors = prepare_cases(ROOT)

    def fixture(self, fit):
        task = self.tasks[-1]
        tid = task["id"]
        profile = dict(model_digest="a"*64, tokenizer_digest="a"*64,
                       template_digest=sha(RENDERER), effective_context=512, output_reserve=100)
        arch, trained, ms = census(Fake(3 if fit else 500), self.cases, profile)
        identity = dict(source_commit=PIN, source_tree=TREE, full_payload_sha256=FULL_PAYLOAD_SHA,
                        protocol_sha256=sha(PROTOCOL.read_bytes()), historical_rubric_sha256=sha(RUBRIC.read_bytes()),
                        anchor_checks_sha256=sha(canonical(self.anchors)), llama_cpp_python_version="fixture",
                        platform="fixture", python="fixture", profile=profile, requested_gpu_layers=0,
                        renderer="RAW_JSON_MESSAGES_V1_NOT_MODEL_CHAT_TEMPLATE")
        measurements = [dict(arm=a, **ms[(t,a)]) for t,a in self.cases]
        fits = {t["id"]: fit for t in self.tasks}
        census_report = dict(identity=identity, architecture=arch, declared_training_context=trained,
            measurements=measurements, all_arm_arithmetic_fit=fits, actual_local_tokenizer_counted=True,
            runtime_capacity_verified=False, model_execution=False)
        order = list(reversed(ARMS))
        key = b"k"*32
        inputs = {a: self.cases[(tid,a)] for a in ARMS}
        selected = {a: ms[(tid,a)] for a in ARMS}
        if fit:
            answer = dict(schema="phi369.anc.harbor.pilot-response.v1", claims=[], uncertainty="fixture only")
            raw = canonical(answer)
            results = {a: dict(status="VALID_RESPONSE_PENDING_REVIEW", response=copy.deepcopy(answer),
                prompt_tokens=3, completion_tokens=10, elapsed_ns=1, finish_reason="stop",
                raw_sha256=sha(raw), raw_bytes=len(raw), prompt_prefix_observed=True,
                raw_text=raw.decode()) for a in ARMS}
            results[order[1]] = dict(status="RUNTIME_FAILURE", response=None, error_type="RuntimeError")
            for a in order[2:]:
                results[a] = dict(status="NOT_RUN_AFTER_RUNTIME_FAILURE", response=None)
        else:
            results = {a: dict(status="HELD_ALL_ARM_CAPACITY", response=None) for a in ARMS}
        packets, entries = split_review(task, inputs, selected, results, key)
        return dict(census=census_report, start=dict(identity=identity, task_id=tid,
                    generation_requested=True, settings=SETTINGS),
            pilot=dict(task_id=tid, order=list(order), private_run_key=key.hex()),
            mapping=dict(identity=identity, task_id=tid, order=list(order), entries=entries),
            packet=dict(schema="phi369.anc.harbor.clean-public-pilot-review.v1", source_commit=PIN,
                        source_tree=TREE, packets=packets, human_quality_measured=False),
            summary=dict(schema="phi369.anc.harbor.clean-runtime.v1", identity=identity,
                measured_inputs=24, arithmetic_fit_count=24 if fit else 0, all_arm_arithmetic_fit=fits,
                task_id=tid, model_execution_attempted=fit, local_syntax_not_musehub=True,
                human_quality_measured=False, confirmatory_results=False, joint_protocol_approved=False,
                publication_approved=False, statuses={a: results[a]["status"] for a in ARMS},
                valid_responses=1 if fit else 0))

    def check(self, v):
        return review(ROOT, {k: canonical(x)+b"\n" for k,x in v.items()})

    def test_complete_held_and_mixed_runs(self):
        for fit in (False, True):
            report = self.check(self.fixture(fit))
            self.assertEqual(report["valid_responses"], int(fit))
            self.assertTrue(report["packet_mapping_consistent"])
            self.assertFalse(report["native_execution_independently_verified"])
            self.assertFalse(report["human_quality_measured"])
            self.assertNotIn("private_run_key", canonical(report).decode())

    def test_packet_mapping_and_summary_tampering(self):
        original = self.fixture(False)
        for mode in ("packet", "key", "hash", "count", "order", "task", "settings", "hold"):
            with self.subTest(mode=mode):
                v = copy.deepcopy(original)
                if mode == "packet": v["packet"]["packets"][0]["status"] = "READY_FOR_REVIEW"
                if mode == "key": v["pilot"]["private_run_key"] = "0"*64
                if mode == "hash": v["mapping"]["entries"][0]["token_ids_sha256"] = "0"*64
                if mode == "count": v["summary"]["valid_responses"] = 1
                if mode == "order":
                    v["mapping"]["order"].reverse()
                    self.assertEqual(v["pilot"]["order"], original["pilot"]["order"])
                    self.assertNotEqual(v["mapping"]["order"], v["pilot"]["order"])
                if mode == "task": v["start"]["task_id"] = "P01"
                if mode == "settings": v["start"]["settings"]["temperature"] = 1
                if mode == "hold": v["mapping"]["entries"][0]["result"]["status"] = "NOT_RUN_AFTER_RUNTIME_FAILURE"
                with self.assertRaises(ValueError):
                    self.check(v)

    def test_raw_response_and_runtime_stop_tampering(self):
        original = self.fixture(True)
        for mode in ("raw", "count", "answer", "resume", "finish"):
            with self.subTest(mode=mode):
                v = copy.deepcopy(original)
                entries = v["mapping"]["entries"]
                valid = next(e for e in entries if e["result"]["response"] is not None)
                if mode == "raw": valid["result"]["raw_text"] += " "
                if mode == "count": valid["result"]["prompt_tokens"] += 1
                if mode == "answer": valid["result"]["response"]["uncertainty"] = "changed"
                if mode == "finish": valid["result"]["finish_reason"] = "length"
                if mode == "resume":
                    skipped = next(e for e in entries if e["result"]["status"] == "NOT_RUN_AFTER_RUNTIME_FAILURE")
                    skipped["result"] = copy.deepcopy(valid["result"])
                with self.assertRaises(ValueError):
                    self.check(v)

    def test_incomplete_run_rejected(self):
        v = self.fixture(False)
        del v["summary"]
        with self.assertRaises(KeyError):
            self.check(v)
