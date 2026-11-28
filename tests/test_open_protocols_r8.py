import unittest
from dataclasses import replace
from datetime import datetime, timezone, timedelta

from anc.integrations.open_protocols_r8 import (
    ExactContext, normalize_exact_requirements, parse_agent_reference, private_evidence_index,
)
from anc.integrations.economic_contract import make_economic_advisory, reference_economic_screen
from anc.integrations.phikernel_soc_adapter import guard_input_text

NOW = datetime(2026, 11, 27, 19, tzinfo=timezone.utc)
T = int(NOW.timestamp())
TOKEN, PAYER, PAYEE, REGISTRY = ["0x"+c*40 for c in "1234"]
CTX = ExactContext("eip155:43113", TOKEN, PAYER, PAYEE, "Fixture Token", "2",
                   "a"*64, 1000, T, T+60)


def requirement():
    return dict(scheme="exact", network=CTX.network, asset=TOKEN, amount="369",
                payTo=PAYEE, maxTimeoutSeconds=30,
                extra={"name":"Fixture Token","version":"2","assetTransferMethod":"eip3009"})


class X402Tests(unittest.TestCase):
    def normalize(self, q=None, ctx=CTX, version=2, now=NOW):
        return normalize_exact_requirements(requirement() if q is None else q, ctx,
                                           x402_version=version, request_id="r8", now=now)

    def test_exact_normalization_and_non_authority(self):
        result = self.normalize()
        p = result.to_proposal()
        self.assertEqual((p["rail"],p["chain"],p["amount_atomic"],p["expires_at"]),
                         ("x402","eip155:43113","369",T+30))
        self.assertFalse(result.quote_verified)
        self.assertFalse(result.authority_granted)
        guard = guard_input_text("Summarize continuity metrics", source_ref="fixture", anchor_integrity=0.9)
        a = make_economic_advisory(p, guard, now=NOW)
        outcome = reference_economic_screen(a,p,now=NOW,authority_verified=True,
                    consent_verified=True,budget_reserved=True,fresh_request=True,
                    quote_verified=result.quote_verified)
        self.assertEqual(outcome.disposition,"deny")

    def test_version_scheme_and_network(self):
        for v in (1,True,"2",3):
            with self.assertRaises(ValueError):
                self.normalize(version=v)
        for changes in ({"scheme":"upto"},{"scheme":"batch-settlement"},
                        {"network":"eip155:43114"},{"network":"eip155:1"},
                        {"network":"eip155:84532"},{"network":[]}):
            with self.assertRaises(ValueError):
                self.normalize({**requirement(),**changes})

    def test_asset_recipient_and_domain_binding(self):
        for changes in ({"asset":REGISTRY},{"payTo":REGISTRY},
                        {"extra":{"name":"Other","version":"2"}},
                        {"extra":{"name":"Fixture Token","version":"3"}},
                        {"extra":{"name":"Fixture Token","version":"2","assetTransferMethod":"permit2"}},
                        {"extra":{"name":"Fixture Token","version":"2","paymentFlow":"deferred"}}):
            with self.assertRaises(ValueError):
                self.normalize({**requirement(),**changes})

    def test_default_method_and_unknown_fields(self):
        q = requirement()
        del q["extra"]["assetTransferMethod"]
        self.normalize(q)
        with self.assertRaises(ValueError):
            self.normalize({**q,"signature":"untrusted"})
        del q["extra"]
        with self.assertRaises(ValueError):
            self.normalize(q)

    def test_integer_amount_and_cap(self):
        for amount in ("0","01","1.0",369,True,"1001",str(2**256)):
            with self.assertRaises(ValueError):
                self.normalize({**requirement(),"amount":amount})

    def test_timeout_is_not_refreshed_on_retry(self):
        self.assertEqual(self.normalize(now=NOW+timedelta(seconds=10)).to_proposal()["expires_at"],T+30)
        self.assertEqual(self.normalize(ctx=replace(CTX,deadline=T+10)).to_proposal()["expires_at"],T+10)
        for timeout in (0,301,True,"30"):
            with self.assertRaises(ValueError):
                self.normalize({**requirement(),"maxTimeoutSeconds":timeout})
        with self.assertRaises(ValueError):
            self.normalize(now=NOW+timedelta(seconds=30))

    def test_deterministic_and_immutable_snapshot(self):
        q = requirement()
        original = self.normalize(q)
        self.assertEqual(original,self.normalize(dict(reversed(list(q.items())))))
        q["extra"]["name"] = "mutated"
        p = original.to_proposal()
        p["amount_atomic"] = "1"
        self.assertEqual(original.to_proposal()["amount_atomic"],"369")
        self.assertNotEqual(original.to_proposal()["quote_digest"],
                            self.normalize({**requirement(),"amount":"370"}).to_proposal()["quote_digest"])


class AgentReferenceTests(unittest.TestCase):
    def test_reference_is_not_identity(self):
        ref = parse_agent_reference("eip155:43113:"+REGISTRY,"0")
        self.assertEqual(ref.agent_id,"0")
        self.assertFalse(ref.identity_verified)
        ref = parse_agent_reference("eip155:1:"+REGISTRY,str(2**256-1))
        self.assertFalse(ref.identity_verified)

    def test_reject_malformed_references(self):
        for registry, agent in (("solana:1:"+REGISTRY,"1"),("eip155:01:"+REGISTRY,"1"),
                                ("eip155:1:0x"+"0"*40,"1"),("eip155:1:"+REGISTRY,"01"),
                                ("eip155:1:"+REGISTRY,1),("eip155:1:"+REGISTRY,str(2**256))):
            with self.assertRaises(ValueError):
                parse_agent_reference(registry,agent)

    def test_private_index_never_claims_verification_or_feedback(self):
        r = "eip155:43113:"+REGISTRY
        a = private_evidence_index(r,"9",b"opaque fixture",reference_salt=b"a"*32)
        b = private_evidence_index(r,"9",b"opaque fixture",reference_salt=b"b"*32)
        self.assertNotEqual(a["wire_commitment"],b["wire_commitment"])
        self.assertNotIn("opaque fixture",str(a))
        for field in ("identity_verified","evidence_verified","authority_granted","publishable"):
            self.assertIs(a[field],False)
        for field in ("value","valueDecimals","feedbackHash","feedbackURI"):
            self.assertNotIn(field,a)
        with self.assertRaises(ValueError):
            private_evidence_index(r,"9",b"opaque fixture",reference_salt=b"short")


if __name__ == "__main__":
    unittest.main()
