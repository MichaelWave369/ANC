import unittest
from validation.semantic_phios_r8 import AdvisoryPin,exact_permission,R7_SHA,PERMISSION

class PhiOSR8(unittest.TestCase):
    def test_pin_type_and_spelling(self):
        self.assertEqual(AdvisoryPin(report_sha256=R7_SHA).report_sha256,R7_SHA)
        for value in ("a"*63,"A"*64,None,123):
            with self.assertRaises(ValueError):AdvisoryPin(report_sha256=value)
    def test_exact_selection(self):
        self.assertEqual(exact_permission("lexical","public-remote"),PERMISSION+":lexical:public-remote")
        for arm,scenario in (("*","public-remote"),("lexical","*"),(None,"public-remote")):
            with self.assertRaises(ValueError):exact_permission(arm,scenario)
