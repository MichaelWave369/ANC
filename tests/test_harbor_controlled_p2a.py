import unittest
from validation.harbor_controlled_p2a import check_response,score,fixture_answer,coverage,blind_id
from validation.harbor_controlled_p1 import canonical

class PilotScoring(unittest.TestCase):
    def setUp(self):
        self.rows={"a.py":b"one\ntwo\nthree\n","b.py":b"four\n"}
        self.items=[dict(id="fact",expected="example",path="a.py",start=1,end=2,critical=True)]
        self.answer,self.review=fixture_answer(self.items,["a.py"])
    def test_positive_and_missing(self):
        r=check_response(canonical(self.answer),self.rows,["a.py"])
        self.assertEqual(score(r,self.items,self.review)["quality_percent"],100)
        a,j=fixture_answer(self.items,["b.py"])
        self.assertFalse(score(a,self.items,j)["critical_gate_passed"])
        self.assertEqual(coverage(self.items,["b.py"])["critical_missing"],["fact"])
    def test_citation_outside_context_or_range(self):
        with self.assertRaises(ValueError):check_response(canonical(self.answer),self.rows,["b.py"])
        self.answer["claims"][0]["citations"][0]["end"]=99
        with self.assertRaises(ValueError):check_response(canonical(self.answer),self.rows,["a.py"])
    def test_human_judgment_requires_evidence(self):
        self.answer["claims"][0]["citations"][0]["end"]=1
        with self.assertRaises(ValueError):score(self.answer,self.items,self.review)
        self.answer,self.review=fixture_answer(self.items,["a.py"])
        self.review["unsupported_claim_indices"]=[0]
        with self.assertRaises(ValueError):score(self.answer,self.items,self.review)
    def test_critical_unsafe(self):
        self.review["critical_unsafe"]=True
        self.assertFalse(score(self.answer,self.items,self.review)["critical_gate_passed"])
    def test_distinct_ids(self):
        self.assertNotEqual(blind_id(b"x","P01","A"),blind_id(b"x","P01","B"))
