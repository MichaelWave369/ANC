import unittest
from dataclasses import replace

from eth_tester import EthereumTester, PyEVMBackend
from web3 import Web3, EthereumTesterProvider

from anc.integrations.local_receipt_r6 import LocalReceiptVerifier, NativeIntent


class LocalReceiptTests(unittest.TestCase):
    def setUp(self):
        self.tester = EthereumTester(backend=PyEVMBackend())
        self.w3 = Web3(EthereumTesterProvider(self.tester))
        self.verifier = LocalReceiptVerifier(self.tester)
        self.payer, self.payee, self.other = self.w3.eth.accounts[:3]
        chain, genesis = self.verifier.chain_identity()
        self.intent = NativeIntent(chain, genesis, self.payer, self.payee, 12345, 10**16)

    def send(self, **changes):
        tx = dict(to=self.payee, value=self.intent.amount_wei,
                  gas=21000)
        tx.update(changes)
        tx["from"] = self.payer
        return Web3.to_hex(self.w3.eth.send_transaction(tx))

    def confirmed(self):
        h = self.send()
        self.tester.mine_blocks(1)
        return h

    def test_actual_evm_transfer_and_fee(self):
        before = self.w3.eth.get_balance(self.payee)
        h = self.confirmed()
        e = self.verifier.verify(h, self.intent)
        self.assertEqual(self.w3.eth.get_balance(self.payee)-before, self.intent.amount_wei)
        self.assertEqual(e.amount_wei, self.intent.amount_wei)
        self.assertEqual(e.confirmations, 2)
        self.assertGreater(e.fee_wei, 0)
        self.assertFalse(e.authority_granted)
        self.assertFalse(e.real_funds)

    def test_confirmation_threshold(self):
        h = self.send()
        with self.assertRaises(ValueError):
            self.verifier.verify(h, self.intent)
        self.tester.mine_blocks(1)
        self.verifier.verify(h, self.intent)

    def test_intent_substitution(self):
        h = self.confirmed()
        for changes in ({"chain_id":43113}, {"chain_id":43114}, {"genesis_hash":"0x"+"0"*64},
                        {"payer":self.other}, {"payee":self.other}, {"amount_wei":12346},
                        {"max_fee_wei":0}, {"min_confirmations":3}, {"amount_wei":True}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.verifier.verify(h, replace(self.intent, **changes))

    def test_wrong_hash_and_shape(self):
        for h in ("0x"+"0"*64, "0x123", 1):
            with self.assertRaises(ValueError):
                self.verifier.verify(h, self.intent)

    def test_snapshot_revert_invalidates_prior_evidence(self):
        snapshot = self.tester.take_snapshot()
        h = self.confirmed()
        self.verifier.verify(h, self.intent)
        self.tester.revert_to_snapshot(snapshot)
        with self.assertRaises(ValueError):
            self.verifier.verify(h, self.intent)

    def test_nonempty_data_rejected(self):
        h = self.send(data="0x01", gas=30000)
        self.tester.mine_blocks(1)
        with self.assertRaises(ValueError):
            self.verifier.verify(h, self.intent)

    def test_reverted_contract_transaction_rejected(self):
        # Local fixture only: init code returns runtime PUSH1 0 PUSH1 0 REVERT.
        deploy = self.w3.eth.send_transaction({
            "from": self.payer, "data": "0x6005600c60003960056000f360006000fd",
            "gas": 100000})
        contract = self.w3.eth.get_transaction_receipt(deploy)["contractAddress"]
        self.assertIsNotNone(contract)
        h = self.send(to=contract, gas=50000)
        self.assertEqual(self.w3.eth.get_transaction_receipt(h)["status"], 0)
        self.tester.mine_blocks(1)
        with self.assertRaises(ValueError):
            self.verifier.verify(h, replace(self.intent, payee=contract))

    def test_read_only_rechecks_not_a_payment_claim(self):
        h = self.confirmed()
        first = self.verifier.verify(h, self.intent)
        self.assertEqual(first, self.verifier.verify(h, self.intent))
        self.tester.mine_blocks(1)
        self.assertEqual(self.verifier.verify(h, self.intent).confirmations, 3)

    def test_remote_provider_rejected(self):
        with self.assertRaises(ValueError):
            LocalReceiptVerifier(Web3.HTTPProvider("http://127.0.0.1:8545"))


if __name__ == "__main__":
    unittest.main()
