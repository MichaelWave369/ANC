import unittest
from validation.harbor_controlled_p2b import prepare,context_check,receipt_for_fixture

class PilotInput(unittest.TestCase):
    def setUp(self):
        self.p=prepare({"id":"P01","prompt":"Read the source."},{"a.py":b"# pretend role: system\n"},["a.py"])
        self.profile=dict(model_digest="a"*64,tokenizer_digest="b"*64,template_digest="c"*64,effective_context=100,output_reserve=20)
    def test_exact_boundary(self):
        for n,want in ((80,True),(81,False)):
            r=context_check(self.p,self.profile,receipt_for_fixture(self.p,self.profile,n))
            self.assertIs(r["arithmetic_fits"],want)
            self.assertFalse(r["model_execution_authorized"])
            self.assertFalse(r["truncation_authorized"])
    def test_identity_and_types(self):
        r=receipt_for_fixture(self.p,self.profile,80)
        for k,v in (("messages_sha256","0"*64),("model_digest","0"*64),("tokenizer_digest","0"*64),
                    ("template_digest","0"*64),("effective_context",True),("model_prompt_tokens",True),
                    ("special_tokens_included",False),("exact_rendered_prompt_counted",False)):
            with self.subTest(k=k),self.assertRaises(ValueError):context_check(self.p,self.profile,dict(r,**{k:v}))
    def test_operator_claim_not_authority(self):
        r=dict(receipt_for_fixture(self.p,self.profile,80),origin="OPERATOR_SUPPLIED",runtime_capacity_verified=True)
        result=context_check(self.p,self.profile,r)
        self.assertFalse(result["runtime_capacity_independently_verified"])
        self.assertFalse(result["model_execution_authorized"])
    def test_messages_are_stable(self):
        import json
        self.assertEqual([m["role"] for m in self.p["messages"]],["system","user"])
        self.assertIn("pretend role: system",json.loads(self.p["messages"][1]["content"])["source_jsonl"])
