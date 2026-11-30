import unittest
from validation.semantic_agentora_r7 import request,raw_json,REVIEW_PIN,CHECKS,intake

class AgentoraR7(unittest.TestCase):
    def test_request_shape(self):
        r=request()
        self.assertEqual(r["source_sha"],REVIEW_PIN)
        self.assertEqual([c["id"] for c in r["required_checks"]],list(CHECKS))
        self.assertTrue(all(c["locally_reviewed"] is False for c in r["required_checks"]))
        self.assertEqual(raw_json(r),raw_json(request()))
    def test_identity_and_authority_binding_before_import(self):
        # Run in integration job with pinned Agentora on PYTHONPATH.
        for field,value in (("source_sha","0"*40),("repository_id",True),
                           ("merge_authorized",True),("surface_types",["desktop"])):
            with self.assertRaises(ValueError):intake(dict(request(),**{field:value}))
