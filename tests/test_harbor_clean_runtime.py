import unittest
from pathlib import Path
from validation.harbor_clean_runtime import prepare_cases,census,selected_task
from validation.harbor_clean_baseline import PIN
from validation.harbor_controlled_p0 import PIN as HISTORICAL_PIN
from validation.harbor_controlled_p2a import ARMS
from validation.harbor_controlled_p2b import prepare
from validation.harbor_controlled_p2d import run_arms

class Fake:
    metadata={"general.architecture":"fake","fake.context_length":"512"}
    def tokenize(self,raw,*,add_bos,special):return [1]*min(len(raw),500)
    def create_completion(self,**kw):raise AssertionError("must not generate")

class CleanRuntime(unittest.TestCase):
    def test_actual_clean_preparation(self):
        rows,tasks,cases,anchors=prepare_cases(Path(__file__).resolve().parents[1])
        self.assertNotEqual(PIN,HISTORICAL_PIN)
        self.assertEqual((len(rows),len(tasks),len(cases),len(anchors)),(113,6,24,18))
        for t in tasks:
            self.assertEqual(cases[t["id"],"FULL_PYTHON"]["paths"],sorted(rows))
    def test_fake_census_and_all_arm_hold(self):
        task=dict(id="P01",prompt="Read.")
        rows={"a.py":b"x=1\n"}
        p=prepare(task,rows,["a.py"])
        cases={("P01",a):p for a in ARMS}
        profile=dict(model_digest="a"*64,tokenizer_digest="a"*64,template_digest="b"*64,
            effective_context=512,output_reserve=100)
        arch,trained,records=census(Fake(),cases,profile)
        self.assertEqual((arch,trained),("fake",512))
        inputs,ms,fit=selected_task(cases,records,"P01")
        self.assertFalse(fit)
        self.assertTrue(all(x["status"]=="HELD_ALL_ARM_CAPACITY" for x in run_arms(Fake(),rows,inputs,ms,profile,list(ARMS)).values()))
    def test_declared_capacity_mismatch(self):
        with self.assertRaises(ValueError):census(Fake(),{},dict(effective_context=513))
