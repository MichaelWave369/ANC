import tempfile
import unittest
from pathlib import Path
from validation.harbor_controlled_p2b import prepare
from validation.harbor_controlled_p2c import render,measurement,runtime_probe,model_hash,train_context
from validation.harbor_controlled_p0 import sha

class Fake:
    metadata={"general.architecture":"fake","fake.context_length":"512"}
    def tokenize(self,raw,*,add_bos,special):
        assert add_bos is True and special is False
        return [1,2,3,4]
    def n_ctx(self):return 512
    def reset(self):self.n_tokens=0
    def eval(self,ids):self.input_ids=ids[:];self.n_tokens=len(ids)

class LocalQualification(unittest.TestCase):
    def setUp(self):
        self.p=prepare({"id":"P01","prompt":"Read."},{"a.py":b"pass\n"},["a.py"])
        self.profile=dict(model_digest="a"*64,tokenizer_digest="a"*64,template_digest="b"*64,
            effective_context=512,output_reserve=20)
        self.backend=Fake()
    def test_fake_measurement_and_probe(self):
        m=measurement(self.backend,self.p,self.profile)
        self.assertEqual(m["receipt"]["model_prompt_tokens"],4)
        self.assertFalse(m["capacity"]["model_execution_authorized"])
        result=runtime_probe(self.backend,self.p,m,self.profile)
        self.assertTrue(result["exact_prefill_observed"])
        self.assertFalse(result["reserved_output_generation_verified"])
    def test_overflow_and_token_drift(self):
        p=dict(self.profile,output_reserve=510)
        m=measurement(self.backend,self.p,p)
        with self.assertRaises(ValueError):runtime_probe(self.backend,self.p,m,p)
        m=measurement(self.backend,self.p,self.profile)
        m["token_ids_sha256"]="0"*64
        with self.assertRaises(ValueError):runtime_probe(self.backend,self.p,m,self.profile)
    def test_prefill_mismatch(self):
        m=measurement(self.backend,self.p,self.profile)
        self.backend.eval=lambda ids:None
        with self.assertRaises(RuntimeError):runtime_probe(self.backend,self.p,m,self.profile)
    def test_renderer_identity(self):
        with self.assertRaises(ValueError):render(dict(self.p,messages_sha256="0"*64))
    def test_model_file_digest_and_split(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"fake.gguf";p.write_bytes(b"GGUFfake")
            self.assertEqual(model_hash(p),sha(b"GGUFfake"))
            p.write_bytes(b"nope")
            with self.assertRaises(ValueError):model_hash(p)
            p=Path(d)/"fake-00001-of-00002.gguf";p.write_bytes(b"GGUFfake")
            with self.assertRaises(ValueError):model_hash(p)
    def test_training_context(self):
        self.assertEqual(train_context(self.backend),("fake",512))
        self.backend.metadata=dict(self.backend.metadata,**{"split.count":"2"})
        with self.assertRaises(ValueError):train_context(self.backend)
