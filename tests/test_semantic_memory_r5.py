import unittest
from validation.semantic_memory_r5 import ARMS,binding,key,require_binding
class MemoryR5(unittest.TestCase):
    def test_bindings_distinct_and_deterministic(self):
        self.assertEqual(len({key(binding(a)) for a in ARMS}),len(ARMS))
        for arm in ARMS:
            self.assertEqual(key(binding(arm)),key(binding(arm)))
            require_binding(binding(arm),binding(arm))
    def test_binding_drift(self):
        v=binding("lexical")
        for field in v:
            altered=dict(v);altered[field]="changed"
            with self.assertRaises(PermissionError):require_binding(v,altered)
