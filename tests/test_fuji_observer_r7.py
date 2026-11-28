import json
import unittest
from unittest.mock import patch, MagicMock

from anc.integrations.fuji_observer_r7 import (
    FujiObserver, ObservationError, _post, HOST, PATH, MAX_RESPONSE,
)

GENESIS = "0x" + "1"*64
TX = "0x" + "2"*64
BLOCK = "0x" + "3"*64
OTHER = "0x" + "4"*64
MODULE = "anc.integrations.fuji_observer_r7"


class FakeRPC:
    def __init__(self):
        self.chain = "0xa869"
        self.genesis = GENESIS
        self.tip = "0x65"
        self.receipt = dict(transactionHash=TX, blockHash=BLOCK,
                            blockNumber="0x64", status="0x1")
        self.block = dict(number="0x64", hash=BLOCK, transactions=[TX])
        self.calls = []
        self.change_block = False
        self.block_reads = 0

    def __call__(self, method, params):
        self.calls.append((method, params))
        if method == "eth_chainId":
            return self.chain
        if method == "eth_blockNumber":
            return self.tip
        if method == "eth_getTransactionReceipt":
            return self.receipt
        if method == "eth_getBlockByNumber":
            if params == ["0x0", False]:
                return dict(number="0x0", hash=self.genesis)
            self.block_reads += 1
            if self.change_block and self.block_reads > 1:
                return {**self.block, "hash": OTHER}
            return self.block
        raise AssertionError("unexpected RPC method")


class FujiObserverTests(unittest.TestCase):
    def setUp(self):
        self.rpc = FakeRPC()
        p = patch(MODULE+"._post", side_effect=self.rpc)
        p.start()
        self.addCleanup(p.stop)
        self.observer = FujiObserver(expected_genesis=GENESIS, enabled=True)

    def test_explicit_opt_in_and_pin(self):
        for args in (dict(expected_genesis=GENESIS),
                     dict(expected_genesis=GENESIS, enabled=1),
                     dict(expected_genesis="0x"+"0"*64, enabled=True)):
            with self.assertRaises(ObservationError):
                FujiObserver(**args)
        self.assertEqual(self.rpc.calls, [])

    def test_observation_is_not_settlement(self):
        e = self.observer.observe(TX)
        self.assertEqual((e.chain_id, e.genesis_hash, e.confirmations), (43113, GENESIS, 2))
        self.assertFalse(e.authority_granted)
        self.assertFalse(e.settlement_verified)
        self.assertFalse(e.real_funds)
        self.assertEqual(sum(m == "eth_chainId" for m, _ in self.rpc.calls), 2)

    def test_mainnet_and_wrong_genesis_rejected(self):
        self.rpc.chain = "0xa86a"
        with self.assertRaises(ObservationError):
            self.observer.observe(TX)
        self.rpc.chain = "0xa869"
        self.rpc.genesis = OTHER
        with self.assertRaises(ObservationError):
            self.observer.observe(TX)
        self.assertNotIn("eth_getTransactionReceipt", [m for m,_ in self.rpc.calls])

    def test_missing_failed_or_mismatched_receipt(self):
        valid = self.rpc.receipt
        for receipt in (None, {**valid,"status":"0x0"},
                        {**valid,"transactionHash":OTHER},
                        {**valid,"blockNumber":"0x064"}, {**valid,"status":True}):
            self.rpc.receipt = receipt
            with self.subTest(receipt=receipt), self.assertRaises(ObservationError):
                self.observer.observe(TX)

    def test_membership_and_block_consistency(self):
        valid = self.rpc.block
        for changes in ({"hash":OTHER}, {"transactions":[]}, {"transactions":[TX,TX]},
                        {"transactions":[{"hash":TX}]}, {"number":"0x65"}):
            self.rpc.block = {**valid, **changes}
            with self.assertRaises(ObservationError):
                self.observer.observe(TX)

    def test_insufficient_depth_and_changed_block(self):
        with self.assertRaises(ObservationError):
            self.observer.observe(TX, min_confirmations=3)
        self.rpc.block_reads = 0
        self.rpc.change_block = True
        with self.assertRaises(ObservationError):
            self.observer.observe(TX)

    def test_bad_hash_or_depth_no_requests(self):
        for tx, depth in (("bad",2),(TX,True),(TX,0),(TX,101)):
            with self.assertRaises(ObservationError):
                self.observer.observe(tx, min_confirmations=depth)
        self.assertEqual(self.rpc.calls, [])


class TransportTests(unittest.TestCase):
    def setUp(self):
        p = patch(MODULE+".http.client.HTTPSConnection")
        self.factory = p.start()
        self.addCleanup(p.stop)
        self.conn = self.factory.return_value
        self.response = MagicMock()
        self.conn.getresponse.return_value = self.response
        self.response.status = 200
        self.response.getheader.return_value = "identity"
        self.response.read.return_value = b'{"jsonrpc":"2.0","id":1,"result":"0xa869"}'

    def test_fixed_tls_endpoint_and_method(self):
        self.assertEqual(_post("eth_chainId", []), "0xa869")
        self.assertEqual(self.factory.call_args.args, (HOST,443))
        self.assertEqual(self.conn.request.call_args.args, ("POST",PATH))
        self.assertEqual(json.loads(self.conn.request.call_args.kwargs["body"])["method"], "eth_chainId")
        self.conn.close.assert_called_once()

    def test_write_methods_rejected_before_network(self):
        for method in ("eth_sendRawTransaction","eth_sendTransaction","personal_sign","eth_call"):
            with self.assertRaises(ObservationError):
                _post(method, [])
        self.factory.assert_not_called()

    def test_redirect_or_compression_rejected(self):
        self.response.status = 302
        with self.assertRaises(ObservationError):
            _post("eth_chainId", [])
        self.response.status = 200
        self.response.getheader.return_value = "gzip"
        with self.assertRaises(ObservationError):
            _post("eth_chainId", [])
        self.response.read.assert_not_called()

    def test_invalid_response_shapes(self):
        for raw in (b'{"jsonrpc":"2.0","id":1,"result":1,"result":2}',
                    b'{"jsonrpc":"2.0","id":true,"result":1}',
                    b'{"jsonrpc":"2.0","id":1,"error":{}}',
                    b'{"jsonrpc":"2.0","id":1,"result":NaN}', b'bad',
                    b'x'*(MAX_RESPONSE+1)):
            self.response.read.return_value = raw
            with self.assertRaises(ObservationError):
                _post("eth_chainId", [])

    def test_timeout_fails_closed(self):
        self.conn.request.side_effect = TimeoutError("fixture timeout")
        with self.assertRaises(ObservationError):
            _post("eth_chainId", [])
        self.conn.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
