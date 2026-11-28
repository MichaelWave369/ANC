import json
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from anc.integrations.signed_evidence import (
    ReplayStore, TrustedKey, sign_evidence, verify_evidence,
)
from tests.test_economic_contract import NOW, proposal, advisory

T = int(NOW.timestamp())


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")


class SignedEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.key = Ed25519PrivateKey.generate()
        self.other = Ed25519PrivateKey.generate()
        self.trust = {("anc", "k1"): TrustedKey(self.key.public_key(), T-60, T+60),
                      ("anc", "k2"): TrustedKey(self.other.public_key(), T-60, T+60)}
        self.p = proposal()
        self.a = advisory(self.p)
        self.store = ReplayStore(":memory:")
        self.addCleanup(self.store.close)

    def sign(self, p=None, a=None, **kwargs):
        params = dict(private_key=self.key, issuer="anc", key_id="k1",
                      audience="agentora", nonce="a"*32, issued_at=T,
                      expires_at=T+20, now=NOW)
        params.update(kwargs)
        return sign_evidence(self.a if a is None else a, self.p if p is None else p, **params)

    def verify(self, wire, p=None, **kwargs):
        params = dict(trust=self.trust, expected_issuer="anc",
                      expected_audience="agentora", replay=self.store, now=NOW)
        params.update(kwargs)
        return verify_evidence(wire, self.p if p is None else p, **params)

    def test_verified_not_authority(self):
        result = self.verify(self.sign())
        self.assertEqual(result.issuer, "anc")
        self.assertEqual(result.proposal_digest, self.a["proposal_digest"])
        self.assertFalse(result.authority_granted)

    def test_tampering_and_invalid_signature_do_not_consume(self):
        wire = self.sign()
        for field, val in (("audience", "other"), ("nonce", "b"*32),
                           ("expires_at", T+19)):
            env = json.loads(wire)
            env["body"][field] = val
            with self.assertRaises(ValueError):
                self.verify(canonical(env), expected_audience=val if field == "audience" else "agentora")
        env = json.loads(wire)
        env["signature"] = "0"*128
        with self.assertRaises(ValueError):
            self.verify(canonical(env))
        self.verify(wire)

    def test_wrong_key_and_issuer(self):
        for wire in (self.sign(private_key=self.other), self.sign(issuer="other"),
                     self.sign(key_id="missing")):
            with self.assertRaises(ValueError):
                self.verify(wire)
        self.verify(self.sign())

    def test_audience_binding(self):
        with self.assertRaises(ValueError):
            self.verify(self.sign(), expected_audience="other")

    def test_expiry_future_and_nested_limits(self):
        with self.assertRaises(ValueError):
            self.verify(self.sign(), now=NOW+timedelta(seconds=20))
        with self.assertRaises(ValueError):
            self.sign(issued_at=T+1)
        with self.assertRaises(ValueError):
            self.sign(expires_at=T+31)

    def test_key_validity_revocation_and_rotation(self):
        wire = self.sign()
        for key in (replace(self.trust[("anc","k1")], revoked=True),
                    replace(self.trust[("anc","k1")], not_before=T+1),
                    replace(self.trust[("anc","k1")], not_after=T+19)):
            with self.assertRaises(ValueError):
                self.verify(wire, trust={("anc","k1"):key})
        rotated = self.sign(private_key=self.other, key_id="k2")
        self.assertEqual(self.verify(rotated).key_id, "k2")

    def test_proposal_substitution(self):
        with self.assertRaises(ValueError):
            self.verify(self.sign(), p={**self.p, "amount_atomic":"1"})
        self.verify(self.sign())

    def test_nonce_and_proposal_replay_across_key_rotation(self):
        wire = self.sign()
        self.verify(wire)
        for other in (wire, self.sign(private_key=self.other, key_id="k2", nonce="b"*32)):
            with self.assertRaises(ValueError):
                self.verify(other)
        p = {**self.p, "request_id":"other"}
        a = advisory(p)
        with self.assertRaises(ValueError):
            self.verify(self.sign(p=p, a=a), p=p)

    def test_canonical_format_and_bounds(self):
        wire = self.sign()
        for bad in (b" " + wire, b"{}", b"x"*16385,
                    wire.replace(b'{"body":', b'{"signature":"x","body":', 1),
                    wire.decode("ascii")):
            with self.assertRaises(ValueError):
                self.verify(bad)
        self.verify(wire)

    def test_replay_persists_after_reopen(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "replay.db"
            store = ReplayStore(path)
            try:
                self.verify(self.sign(), replay=store)
            finally:
                store.close()
            store = ReplayStore(path)
            try:
                with self.assertRaises(ValueError):
                    self.verify(self.sign(), replay=store)
            finally:
                store.close()

    def test_concurrent_acceptance_once(self):
        wire = self.sign()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "replay.db"
            ReplayStore(path).close()
            def attempt(_):
                store = ReplayStore(path)
                try:
                    self.verify(wire, replay=store)
                    return "accepted"
                except ValueError:
                    return "rejected"
                finally:
                    store.close()
            with ThreadPoolExecutor(max_workers=2) as pool:
                self.assertCountEqual(pool.map(attempt, range(2)), ["accepted", "rejected"])

    def test_storage_failure_is_not_acceptance(self):
        store = ReplayStore(":memory:")
        store.close()
        with self.assertRaises(sqlite3.Error):
            self.verify(self.sign(), replay=store)


if __name__ == "__main__":
    unittest.main()
