import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from eth_tester import EthereumTester, PyEVMBackend
from web3 import Web3, EthereumTesterProvider

from anc.integrations.local_token_r7 import LocalTokenVerifier, TokenIntent, SettlementJournal


class TokenTests(unittest.TestCase):
    def setUp(self):
        self.tester = EthereumTester(backend=PyEVMBackend())
        self.w3 = Web3(EthereumTesterProvider(self.tester))
        self.verifier = LocalTokenVerifier(self.tester)
        self.payer, self.payee, self.other = self.w3.eth.accounts[:3]
        self.token = self.deploy("AnchorToken")
        self.intent = self.intent_for(self.token)
        self.journal = SettlementJournal(":memory:")
        self.addCleanup(self.journal.close)

    def deploy(self, name):
        folder = Path(os.environ.get("ANCHOR_R7_FIXTURES", "build/anchor-r7"))
        binary, = folder.glob("*_"+name+".bin")
        abi, = folder.glob("*_"+name+".abi")
        import json
        factory = self.w3.eth.contract(abi=json.loads(abi.read_text()),
                                       bytecode="0x"+binary.read_text().strip())
        h = factory.constructor().transact({"from":self.payer})
        address = self.w3.eth.get_transaction_receipt(h)["contractAddress"]
        return self.w3.eth.contract(address=address, abi=factory.abi)

    def intent_for(self, token):
        chain, genesis = self.verifier.chain_identity()
        pin = Web3.to_hex(Web3.keccak(self.w3.eth.get_code(token.address)))
        return TokenIntent(chain, genesis, token.address, pin, self.payer, self.payee, 123, 10**16)

    def send(self, token=None, payee=None, units=123, confirm=True):
        token = self.token if token is None else token
        h = token.functions.transfer(payee or self.payee, units).transact(
            {"from":self.payer, "gas":100000})
        if confirm:
            self.tester.mine_blocks(1)
        return Web3.to_hex(h)

    def observe(self, obligation, h, journal=None):
        return (journal or self.journal).observe(obligation, self.intent, h, verifier=self.verifier)

    def test_real_local_token_state_transition(self):
        h = self.send()
        e = self.verifier.verify_token(h, self.intent)
        self.assertEqual(self.token.functions.balanceOf(self.payee).call(), 123)
        self.assertEqual(e.amount_atomic, 123)
        self.assertEqual(e.confirmations, 2)
        self.assertFalse(e.authority_granted)
        self.assertFalse(e.real_funds)

    def test_event_only_is_not_delivery_even_with_code_pin(self):
        fake = self.deploy("EventOnlyToken")
        h = self.send(fake)
        self.assertEqual(self.w3.eth.get_transaction_receipt(h)["status"], 1)
        with self.assertRaisesRegex(ValueError, "balance deltas"):
            self.verifier.verify_token(h, self.intent_for(fake))

    def test_substitution_and_bounds(self):
        h = self.send()
        for changes in ({"chain_id":43113}, {"chain_id":43114},
                        {"genesis_hash":"0x"+"0"*64}, {"token":self.other},
                        {"runtime_hash":"0x"+"0"*64}, {"payee":self.other},
                        {"payer":self.other}, {"amount_atomic":124},
                        {"amount_atomic":True}, {"max_fee_wei":0},
                        {"min_confirmations":3}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.verifier.verify_token(h, replace(self.intent, **changes))

    def test_confirmation_and_reverted_transfer(self):
        h = self.send(confirm=False)
        with self.assertRaises(ValueError):
            self.verifier.verify_token(h, self.intent)
        self.tester.mine_blocks(1)
        self.verifier.verify_token(h, self.intent)
        bad = self.send(units=2_000_000)
        self.assertEqual(self.w3.eth.get_transaction_receipt(bad)["status"], 0)
        with self.assertRaises(ValueError):
            self.verifier.verify_token(bad, replace(self.intent, amount_atomic=2_000_000))

    def test_one_receipt_one_obligation(self):
        h = self.send()
        self.assertEqual(self.observe("a"*64, h), "observed")
        self.assertEqual(self.observe("a"*64, h), "observed")
        with self.assertRaises(ValueError):
            self.observe("b"*64, h)
        other = self.send()
        with self.assertRaises(ValueError):
            self.observe("a"*64, other)

    def test_reorg_review_sticky(self):
        snap = self.tester.take_snapshot()
        h = self.send()
        self.observe("a"*64, h)
        self.tester.revert_to_snapshot(snap)
        self.assertEqual(self.journal.recheck("a"*64, self.intent, verifier=self.verifier),
                         "needs_review")
        self.assertEqual(self.journal.recheck("a"*64, self.intent, verifier=self.verifier),
                         "needs_review")
        self.assertEqual(self.journal.status("a"*64), "needs_review")

    def test_restart_preserves_assignment(self):
        h = self.send()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"observations.db"
            j = SettlementJournal(path)
            try:
                self.observe("a"*64, h, j)
            finally:
                j.close()
            j = SettlementJournal(path)
            try:
                self.assertEqual(j.recheck("a"*64, self.intent, verifier=self.verifier), "observed")
                with self.assertRaises(ValueError):
                    self.observe("b"*64, h, j)
            finally:
                j.close()

    def test_changed_obligation_intent_rejected(self):
        h = self.send()
        self.observe("a"*64, h)
        with self.assertRaises(ValueError):
            self.journal.recheck("a"*64, replace(self.intent, amount_atomic=124),
                                 verifier=self.verifier)
        self.assertEqual(self.journal.status("a"*64), "observed")


if __name__ == "__main__":
    unittest.main()
