import unittest
from validation.semantic_stream_r4 import pack,unpack

class StreamR4(unittest.TestCase):
    def test_reversible_deterministic_unicode_and_delimiters(self):
        rows={"z.py":'print("hello")\n# λ\n'.encode(),"a.py":b'line\r\n{"source":"x"}\n'}
        raw=pack(rows,["z.py","a.py"])
        self.assertEqual(raw,pack(rows,["a.py","z.py"]))
        self.assertEqual(unpack(raw),rows)
    def test_invalid_selection(self):
        rows={"a.py":b"x"}
        for paths in ([],["a.py","a.py"],["missing.py"]):
            with self.assertRaises(ValueError):pack(rows,paths)
    def test_pack_bound(self):
        with self.assertRaises(ValueError):pack({"a.py":b"x"*(4*1024*1024)},["a.py"])
