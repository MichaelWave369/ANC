import copy
import unittest
from dataclasses import replace
from datetime import datetime, timezone

from anc.integrations.economic_contract import (
    make_economic_advisory, reference_economic_screen,
)
from anc.integrations.mpay_quote_adapter import LocalQuoteContext, normalize_local_quote
from anc.integrations.phikernel_soc_adapter import guard_input_text

NOW = datetime(2026, 11, 27, 19, tzinfo=timezone.utc)
TOKEN, PAYER, PAYEE, CONTRACT = ["0x" + c*40 for c in "1234"]
CTX = LocalQuoteContext(PAYER, PAYEE, TOKEN, CONTRACT, "mist.read", "mist:fixture")


def fixture():
    # Synthetic, deliberately not a signed or EIP-712-valid quote.
    return dict(quoteId="0x"+"a"*64, operation="mist.read", resource="mist:fixture",
                commitId=None, signedOperation="mist.read:mist:fixture",
                chainId=43112, asset="eip155:43112/erc20:"+TOKEN,
                token=TOKEN, decimals=6, symbol="USDC", payee=PAYEE,
                amount="1000", expiresAt=int(NOW.timestamp())+60, salt="0x"+"b"*64,
                rails=["channel", "eip3009"], channelContract=CONTRACT,
                tokenDomain={"name":"Fixture Coin", "version":"2"})


class MPayQuoteAdapterTests(unittest.TestCase):
    def normalize(self, q=None, ctx=CTX):
        return normalize_local_quote(fixture() if q is None else q, ctx,
                                     request_id="fixture-369", now=NOW)

    def test_normalized_quote_is_unverified(self):
        result = self.normalize()
        p = result.to_proposal()
        self.assertEqual((p["rail"], p["chain"], p["amount_atomic"]),
                         ("mpay", "eip155:43112", "1000"))
        self.assertEqual(p["payer"], PAYER)
        self.assertFalse(result.quote_verified)
        self.assertFalse(result.authority_granted)

    def test_cannot_become_candidate_without_verified_quote(self):
        result = self.normalize()
        p = result.to_proposal()
        risk = guard_input_text("Summarize continuity metrics", source_ref="fixture",
                                anchor_integrity=0.9)
        a = make_economic_advisory(p, risk, now=NOW)
        out = reference_economic_screen(a, p, now=NOW, authority_verified=True,
                                        consent_verified=True, budget_reserved=True,
                                        fresh_request=True, quote_verified=result.quote_verified)
        self.assertEqual(out.disposition, "deny")
        self.assertFalse(out.authoritative)

    def test_chain_restriction(self):
        for v in (43114, 43113, "43112", True, 1):
            with self.subTest(chain=v), self.assertRaises(ValueError):
                self.normalize({**fixture(), "chainId": v})

    def test_pinned_context(self):
        for field in ("payee", "token", "channelContract"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.normalize({**fixture(), field: "0x"+"9"*40})

    def test_wrong_operation_or_resource(self):
        for changes in ({"operation":"repo.fetch"}, {"resource":"mist:other"},
                        {"signedOperation":"mist.read:mist:other"}, {"commitId":"other"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.normalize({**fixture(), **changes})

    def test_ci_operation_binding(self):
        q = {**fixture(), "operation":"ci.run", "resource":"repo:fixture",
             "commitId":"sha256:"+"c"*64,
             "signedOperation":"ci.run:repo:fixture@sha256:"+"c"*64}
        ctx = replace(CTX, operation="ci.run", resource="repo:fixture", commit_id=q["commitId"])
        self.assertEqual(self.normalize(q, ctx).to_proposal()["rail"], "mpay")
        with self.assertRaises(ValueError):
            self.normalize({**q, "commitId":"other"}, ctx)

    def test_asset_and_metadata_validation(self):
        for changes in ({"asset":"eip155:43114/erc20:"+TOKEN}, {"decimals":True},
                        {"decimals":256}, {"rails":[]}, {"rails":["channel","channel"]},
                        {"rails":["channel",[]]}, {"rails":["eip3009"]},
                        {"tokenDomain":{"name":"x"}}, {"symbol":"bad symbol"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.normalize({**fixture(), **changes})

    def test_amount_expiry_and_hashes(self):
        for changes in ({"amount":1000}, {"amount":"01"}, {"amount":"0"},
                        {"amount":str(2**256)}, {"expiresAt":int(NOW.timestamp())},
                        {"quoteId":"0x1"}, {"salt":None}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.normalize({**fixture(), **changes})

    def test_unknown_and_missing_fields(self):
        q = fixture()
        del q["salt"]
        for data in (q, {**fixture(), "quote_verified":True}):
            with self.assertRaises(ValueError):
                self.normalize(data)

    def test_digest_binds_full_quote_and_snapshot_isolated(self):
        q = fixture()
        result = self.normalize(q)
        p = result.to_proposal()
        for field, value in (("quoteId","0x"+"c"*64), ("amount","1001"),
                             ("symbol","OTHER"), ("salt","0x"+"d"*64)):
            self.assertNotEqual(p["quote_digest"],
                                self.normalize({**q, field:value}).to_proposal()["quote_digest"])
        q["tokenDomain"]["name"] = "changed"
        p["amount_atomic"] = "1"
        self.assertEqual(result.to_proposal()["amount_atomic"], "1000")

    def test_canonical_key_order(self):
        q = fixture()
        self.assertEqual(self.normalize(q), self.normalize(dict(reversed(list(q.items())))))

    def test_payer_is_independent_context(self):
        self.assertNotEqual(self.normalize().to_proposal()["payer"],
                            self.normalize(ctx=replace(CTX, payer="0x"+"8"*40)).to_proposal()["payer"])
        with self.assertRaises(ValueError):
            self.normalize(ctx=replace(CTX, payer="0x"+"0"*40))


if __name__ == "__main__":
    unittest.main()
