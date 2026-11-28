"""ANCHOR R6: read-only native-value receipt checks on an in-process EVM.

No RPC endpoints, wallets, signing, broadcasting, or live-chain support.
The provider is an experimental local PyEVM test backend, not Avalanche.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from eth_tester import EthereumTester, PyEVMBackend
from web3 import Web3, EthereumTesterProvider
from web3.exceptions import TransactionNotFound, BlockNotFound

ADDRESS = re.compile(r"0x[0-9a-fA-F]{40}", re.ASCII)
TX_HASH = re.compile(r"0x[0-9a-fA-F]{64}", re.ASCII)
MAX_UINT = 2**256 - 1
TESTER_CHAIN = 131277322940537


def _address(value):
    if type(value) is not str or not ADDRESS.fullmatch(value) or int(value, 16) == 0:
        raise ValueError("invalid nonzero address")
    return Web3.to_checksum_address(value)


@dataclass(frozen=True, slots=True)
class NativeIntent:
    """Independent test fixture, not an approval or signed payment mandate."""
    chain_id: int
    genesis_hash: str
    payer: str
    payee: str
    amount_wei: int
    max_fee_wei: int
    min_confirmations: int = 2


@dataclass(frozen=True, slots=True)
class LocalReceiptEvidence:
    chain_id: int
    genesis_hash: str
    tx_hash: str
    block_hash: str
    block_number: int
    confirmations: int
    payer: str
    payee: str
    amount_wei: int
    fee_wei: int

    @property
    def authority_granted(self):
        return False

    @property
    def real_funds(self):
        return False


class LocalReceiptVerifier:
    """Check a transaction against independently supplied expected fields.

    Accepts only the actual in-process provider backed by PyEVM, not arbitrary
    URL/RPC transports. Its local chain is trusted for this experiment.
    Read-only: repeat calls recheck current canonical inclusion. This is not
    payment replay prevention or proof of public-chain finality.
    """
    def __init__(self, tester: EthereumTester):
        if type(tester) is not EthereumTester or type(tester.backend) is not PyEVMBackend:
            raise ValueError("only the local PyEVM tester is supported")
        self._w3 = Web3(EthereumTesterProvider(tester))

    def chain_identity(self):
        return self._w3.eth.chain_id, Web3.to_hex(self._w3.eth.get_block(0)["hash"])

    def verify(self, tx_hash: str, intent: NativeIntent) -> LocalReceiptEvidence:
        if type(tx_hash) is not str or not TX_HASH.fullmatch(tx_hash):
            raise ValueError("invalid transaction hash")
        if type(intent) is not NativeIntent:
            raise ValueError("independent native intent required")
        chain_id, genesis = self.chain_identity()
        if (type(intent.chain_id) is not int or intent.chain_id != TESTER_CHAIN
                or chain_id != intent.chain_id or intent.genesis_hash != genesis):
            raise ValueError("unexpected local chain identity")
        payer, payee = _address(intent.payer), _address(intent.payee)
        if payer == payee:
            raise ValueError("self transfer unsupported")
        if (type(intent.amount_wei) is not int or not 0 < intent.amount_wei <= MAX_UINT
                or type(intent.max_fee_wei) is not int or not 0 <= intent.max_fee_wei <= MAX_UINT
                or type(intent.min_confirmations) is not int or not 1 <= intent.min_confirmations <= 100):
            raise ValueError("invalid amount, fee cap or confirmation target")
        eth = self._w3.eth
        try:
            tx = eth.get_transaction(tx_hash)
            receipt = eth.get_transaction_receipt(tx_hash)
            n = receipt["blockNumber"]
            if type(n) is not int or n < 1 or receipt["status"] != 1:
                raise ValueError("unsuccessful or unmined transaction")
            block = eth.get_block(n)
            if (Web3.to_hex(tx["hash"]).lower() != tx_hash.lower()
                    or Web3.to_hex(receipt["transactionHash"]).lower() != tx_hash.lower()
                    or tx["blockNumber"] != n or tx["blockHash"] != block["hash"]
                    or receipt["blockHash"] != block["hash"]
                    or tx["hash"] not in block["transactions"]):
                raise ValueError("noncanonical or inconsistent inclusion")
            if (tx["from"] != payer or receipt["from"] != payer
                    or tx["to"] != payee or receipt["to"] != payee
                    or tx["value"] != intent.amount_wei or bytes(tx["input"]) != b""
                    or receipt["contractAddress"] is not None or len(receipt["logs"]) != 0
                    or receipt["gasUsed"] != 21000):
                raise ValueError("transaction differs from simple native transfer")
            # Restrict to ordinary no-code addresses; exclude contract calls.
            if any(eth.get_code(a, block_identifier=h)
                   for a in (payer, payee) for h in (n-1, n)):
                raise ValueError("contract or delegated-code account unsupported")
            fee = receipt["gasUsed"] * receipt["effectiveGasPrice"]
            if fee > intent.max_fee_wei:
                raise ValueError("fee cap exceeded")
            confirmations = eth.block_number - n + 1
            if confirmations < intent.min_confirmations:
                raise ValueError("insufficient confirmations")
            # Re-read canonical block after other queries. No atomic snapshot
            # or finality guarantee; caller must reverify before relying on it.
            if eth.get_block(n)["hash"] != block["hash"]:
                raise ValueError("canonical block changed")
        except (TransactionNotFound, BlockNotFound) as exc:
            raise ValueError("transaction or canonical block unavailable") from exc
        return LocalReceiptEvidence(chain_id, genesis, tx_hash.lower(),
                                    Web3.to_hex(block["hash"]), n, confirmations,
                                    payer, payee, intent.amount_wei, fee)
