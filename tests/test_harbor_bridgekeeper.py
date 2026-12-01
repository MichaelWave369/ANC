import copy
from pathlib import Path
import tempfile
import unittest

from validation.harbor_bridgekeeper import SCHEMA, expected_mapping, inspect_claim, run
from validation.harbor_clean_baseline import PIN, TREE, inventory
from validation.harbor_clean_pilot import BATCH_SCHEMA, tasks_for
from validation.harbor_clean_snapshot import snapshot
from validation.harbor_controlled_p0 import sha
from validation.harbor_controlled_p1 import canonical, smoke, source_index

ROOT = Path(__file__).resolve().parents[1]

class Bridgekeeper(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, _, _ = inventory(ROOT)
        cls.archive, _ = snapshot(ROOT)
        cls.digest = sha(cls.archive)
        index, bodies = source_index(cls.rows)
        cls.graphs = []
        for task in tasks_for():
            graph = smoke(task, index, bodies, source_commit=PIN, source_tree=TREE)
            # Synthetic normalized envelope only; never represents a live scan.
            graph.update(origin="EXTERNAL_OPERATOR_SUPPLIED", scanner_version="fixture-v1")
            cls.graphs.append(graph)

    def setUp(self):
        self.batch = dict(schema=BATCH_SCHEMA, source_commit=PIN, source_tree=TREE,
                          receipts=copy.deepcopy(self.graphs))
        self.receipt = dict(schema=SCHEMA, source_commit=PIN, source_tree=TREE,
                            archive_sha256=self.digest, scanner_name="synthetic-fixture",
                            scanner_version="fixture-v1", scanner_root="source",
                            files=expected_mapping(self.rows), graph_batch_sha256="",
                            excluded_relationships=[])

    def check(self):
        raw = canonical(self.batch)
        self.receipt["graph_batch_sha256"] = sha(raw)
        return inspect_claim(self.rows, self.digest, canonical(self.receipt), raw)

    def test_claims_remain_held_even_if_complete(self):
        for graph in self.batch["receipts"]:
            graph["unresolved"] = []
            graph["truncated"] = False
        self.receipt["excluded_relationships"] = [
            dict(task_id="P01", relationship="fixture-edge", reason="outside scope")]
        report = self.check()
        self.assertEqual((report["source_files"], report["source_bytes"]), (113, 511322))
        self.assertEqual(len(report["task_summaries"]), 6)
        self.assertEqual(report["task_summaries"][0]["excluded_relationship_claims"], 1)
        self.assertEqual(report["disposition"], "HELD_INDEPENDENT_PROVENANCE_REVIEW")
        self.assertTrue(report["claimed_scope_matches_local_corpus"])
        for key in ("external_import_verified", "scanner_provenance_verified",
                    "edge_bindings_verified", "completeness_verified", "publication_approved",
                    "rights_review_complete", "quality_measured", "joint_protocol_approved"):
            self.assertFalse(report[key], key)

    def test_snapshot_and_batch_binding(self):
        for field, value in (("source_commit", "0"*40), ("source_tree", "0"*40),
                             ("archive_sha256", "0"*64), ("scanner_root", ".")):
            with self.subTest(field=field):
                original = self.receipt[field]
                self.receipt[field] = value
                with self.assertRaises(ValueError):
                    self.check()
                self.receipt[field] = original
        self.receipt["graph_batch_sha256"] = "0"*64
        with self.assertRaises(ValueError):
            inspect_claim(self.rows, self.digest, canonical(self.receipt), canonical(self.batch))

    def test_scope_changes_rejected(self):
        for mode in ("missing", "extra", "wrong_hash", "wrong_size", "wrong_path", "reorder"):
            with self.subTest(mode=mode):
                files = expected_mapping(self.rows)
                if mode == "missing": files.pop()
                if mode == "extra": files.append(dict(path=".git/config", bytes=1, sha256="0"*64))
                if mode == "wrong_hash": files[0]["sha256"] = "0"*64
                if mode == "wrong_size": files[0]["bytes"] += 1
                if mode == "wrong_path": files[0]["path"] = "review/LICENSE"
                if mode == "reorder": files.reverse()
                self.receipt["files"] = files
                with self.assertRaises(ValueError):
                    self.check()

    def test_graph_and_exclusion_rejections(self):
        for mode in ("scanner", "node", "edge", "task", "origin", "pin"):
            with self.subTest(mode=mode):
                self.batch["receipts"] = copy.deepcopy(self.graphs)
                g = self.batch["receipts"][0]
                if mode == "scanner": g["scanner_version"] = "other"
                if mode == "node": g["nodes"][0]["blob_sha256"] = "0"*64
                if mode == "edge": g["edges"].append(["missing", g["focus"]])
                if mode == "task": g["task_id"] = "P02"
                if mode == "origin": g["origin"] = "LOCAL_SYNTAX_SMOKE"
                if mode == "pin": g["source_commit"] = "0"*40
                with self.assertRaises(ValueError):
                    self.check()
        self.batch["receipts"] = copy.deepcopy(self.graphs)
        item = dict(task_id="P01", relationship="edge", reason="excluded")
        self.receipt["excluded_relationships"] = [item, item]
        with self.assertRaises(ValueError):
            self.check()

    def test_local_archive_and_raw_receipts(self):
        with tempfile.TemporaryDirectory() as d:
            archive, receipt, graph = (Path(d) / p for p in ("review.zip", "receipt.json", "graph.json"))
            archive.write_bytes(self.archive)
            raw = canonical(self.batch)
            self.receipt["graph_batch_sha256"] = sha(raw)
            receipt.write_bytes(canonical(self.receipt))
            graph.write_bytes(raw)
            self.assertTrue(run(ROOT, archive, receipt, graph)["local_archive_verified"])
            archive.write_bytes(self.archive + b"extra")
            with self.assertRaises(ValueError):
                run(ROOT, archive, receipt, graph)
