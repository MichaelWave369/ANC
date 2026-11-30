import json
import unittest
from validation.harbor_controlled_p2a import ARMS
from validation.harbor_controlled_p2b import prepare
from validation.harbor_controlled_p2c import measurement
from validation.harbor_controlled_p2d import generate_one,run_arms,split_review

class Fake:
    calls=0
    def tokenize(self,raw,*,add_bos,special):return [1,2,3,4]
    def n_ctx(self):return 512
    def reset(self):self.n_tokens=0
    def create_completion(self,*,prompt,max_tokens,**kw):
        self.calls+=1;self.input_ids=prompt[:];self.n_tokens=len(prompt)
        return dict(usage=dict(prompt_tokens=len(prompt),completion_tokens=1,total_tokens=len(prompt)+1),
            choices=[dict(text=json.dumps(dict(schema="phi369.anc.harbor.pilot-response.v1",
                claims=[],uncertainty="Fixture.")),finish_reason="stop")])

class LocalPilot(unittest.TestCase):
    def setUp(self):
        self.rows={"a.py":b"pass\n"}
        self.task=dict(id="P01",prompt="Read.")
        self.p=prepare(self.task,self.rows,["a.py"])
        self.profile=dict(model_digest="a"*64,tokenizer_digest="a"*64,template_digest="b"*64,effective_context=512,output_reserve=20)
        self.backend=Fake()
        self.inputs={a:self.p for a in ARMS}
        self.ms={a:measurement(self.backend,self.p,self.profile) for a in ARMS}
    def test_four_arm_and_split(self):
        r=run_arms(self.backend,self.rows,self.inputs,self.ms,self.profile,list(ARMS))
        self.assertEqual(self.backend.calls,4)
        self.assertTrue(all(x["status"]=="VALID_RESPONSE_PENDING_REVIEW" for x in r.values()))
        packets,mapping=split_review(self.task,self.inputs,self.ms,r,b"x"*32)
        self.assertEqual(len(packets),4)
        self.assertTrue(all(set(x)=={"blind_id","task_id","prompt","response","status"} for x in packets))
        self.assertEqual({x["blind_id"] for x in packets},{x["blind_id"] for x in mapping})
    def test_all_arm_hold(self):
        self.ms[ARMS[0]]["capacity"]["arithmetic_fits"]=False
        r=run_arms(self.backend,self.rows,self.inputs,self.ms,self.profile,list(ARMS))
        self.assertEqual(self.backend.calls,0)
        self.assertTrue(all(x["status"]=="HELD_ALL_ARM_CAPACITY" for x in r.values()))
    def test_runtime_drift_stops_remaining(self):
        self.ms[ARMS[0]]["token_ids_sha256"]="0"*64
        r=run_arms(self.backend,self.rows,self.inputs,self.ms,self.profile,list(ARMS))
        self.assertEqual(r[ARMS[0]]["status"],"RUNTIME_FAILURE")
        self.assertEqual(r[ARMS[1]]["status"],"NOT_RUN_AFTER_RUNTIME_FAILURE")
        self.assertEqual(self.backend.calls,0)
    def test_invalid_output_retained(self):
        old=self.backend.create_completion
        def bad(**kw):
            r=old(**kw);r["choices"][0]["text"]="not JSON";return r
        self.backend.create_completion=bad
        r=generate_one(self.backend,self.p,self.ms[ARMS[0]],self.profile,self.rows)
        self.assertEqual(r["status"],"INVALID_RESPONSE")
        self.assertEqual(r["raw_text"],"not JSON")
    def test_usage_mismatch(self):
        old=self.backend.create_completion
        def wrong(**kw):
            r=old(**kw);r["usage"]["prompt_tokens"]-=1;return r
        self.backend.create_completion=wrong
        with self.assertRaises(RuntimeError):generate_one(self.backend,self.p,self.ms[ARMS[0]],self.profile,self.rows)
