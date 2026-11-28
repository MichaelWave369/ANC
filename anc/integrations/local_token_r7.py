"""ANCHOR R7a: local ERC-20 evidence and non-authorizing reconciliation."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import asdict, dataclass

from web3 import Web3
from web3.exceptions import TransactionNotFound, BlockNotFound

from anc.integrations.local_receipt_r6 import (
    LocalReceiptVerifier, TESTER_CHAIN, MAX_UINT, TX_HASH, _address,
)

TRANSFER = bytes(Web3.keccak(text="Transfer(address,address,uint256)"))
SELECTOR = bytes(Web3.keccak(text="transfer(address,uint256)")[:4])
DIGEST = re.compile(r"[0-9a-f]{64}", re.ASCII)
BALANCE_ABI = [{"type": "function", "name": "balanceOf", "stateMutability": "view",
                "inputs": [{"name": "account", "type": "address"}],
                "outputs": [{"name": "", "type": "uint256"}]}]


@dataclass(frozen=True, slots=True)
class TokenIntent:
    """Independently configured local fixture, not a payment mandate."""
    chain_id: int
    genesis_hash: str
    token: str
    runtime_hash: str
    payer: str
    payee: str
    amount_atomic: int
    max_fee_wei: int
    min_confirmations: int = 2


@dataclass(frozen=True, slots=True)
class TokenEvidence:
    chain_id: int
    genesis_hash: str
    tx_hash: str
    block_hash: str
    block_number: int
    log_index: int
    token: str
    payer: str
    payee: str
    amount_atomic: int
    fee_wei: int
    confirmations: int

    @property
    def authority_granted(self):
        return False

    @property
    def real_funds(self):
        return False


def _word(address):
    return bytes(12) + bytes.fromhex(address[2:])


class LocalTokenVerifier(LocalReceiptVerifier):
    """Read-only strict subset: one direct transfer, one tx/block, one log.

    Trusts the in-process PyEVM backend and independently pinned fixture
    bytecode. Historical balanceOf results are meaningful only for reviewed
    token behavior. No general ERC-20, proxy, fee-token or MPay support.
    """
    def verify_token(self, tx_hash, intent):
        if type(intent) is not TokenIntent or type(tx_hash) is not str or not TX_HASH.fullmatch(tx_hash):
            raise ValueError("invalid token intent or transaction hash")
        chain, genesis = self.chain_identity()
        if (type(intent.chain_id) is not int or chain != TESTER_CHAIN
                or intent.chain_id != chain or intent.genesis_hash != genesis):
            raise ValueError("wrong local chain")
        token, payer, payee = map(_address, (intent.token, intent.payer, intent.payee))
        if len({token, payer, payee}) != 3:
            raise ValueError("distinct token and parties required")
        if (type(intent.runtime_hash) is not str or not TX_HASH.fullmatch(intent.runtime_hash)
                or type(intent.amount_atomic) is not int or not 0 < intent.amount_atomic <= MAX_UINT
                or type(intent.max_fee_wei) is not int or not 0 <= intent.max_fee_wei <= MAX_UINT
                or type(intent.min_confirmations) is not int or not 1 <= intent.min_confirmations <= 100):
            raise ValueError("invalid token amount, code pin, fee or depth")
        eth = self._w3.eth
        try:
            tx, receipt = eth.get_transaction(tx_hash), eth.get_transaction_receipt(tx_hash)
            n = receipt["blockNumber"]
            if type(n) is not int or n < 1 or receipt["status"] != 1:
                raise ValueError("unsuccessful transfer")
            block = eth.get_block(n)
            if (Web3.to_hex(tx["hash"]).lower() != tx_hash.lower()
                    or Web3.to_hex(receipt["transactionHash"]).lower() != tx_hash.lower()
                    or tx["blockNumber"] != n or tx["blockHash"] != block["hash"]
                    or receipt["blockHash"] != block["hash"]
                    or list(block["transactions"]) != [tx["hash"]]):
                raise ValueError("noncanonical or non-isolated transaction")
            amount_word = intent.amount_atomic.to_bytes(32, "big")
            if (tx["from"] != payer or receipt["from"] != payer
                    or tx["to"] != token or receipt["to"] != token or tx["value"] != 0
                    or bytes(tx["input"]) != SELECTOR + _word(payee) + amount_word
                    or receipt["contractAddress"] is not None or len(receipt["logs"]) != 1):
                raise ValueError("unexpected transfer call or receipt")
            log = receipt["logs"][0]
            if (log["address"] != token or log["transactionHash"] != tx["hash"]
                    or log["blockHash"] != block["hash"] or log["blockNumber"] != n
                    or log["logIndex"] != 0 or log.get("removed", False)
                    or [bytes(t) for t in log["topics"]] != [TRANSFER, _word(payer), _word(payee)]
                    or bytes(log["data"]) != amount_word):
                raise ValueError("unexpected Transfer event")
            for height in (n-1, n):
                runtime = eth.get_code(token, block_identifier=height)
                if not runtime or Web3.to_hex(Web3.keccak(runtime)).lower() != intent.runtime_hash.lower():
                    raise ValueError("token runtime pin mismatch")
                if any(eth.get_code(a, block_identifier=height) for a in (payer, payee)):
                    raise ValueError("only no-code parties supported")
            contract = eth.contract(address=token, abi=BALANCE_ABI)
            def balance(a, h):
                return contract.functions.balanceOf(a).call(block_identifier=h)
            if (balance(payer, n-1) - balance(payer, n) != intent.amount_atomic
                    or balance(payee, n) - balance(payee, n-1) != intent.amount_atomic):
                raise ValueError("exact token balance deltas not observed")
            fee = receipt["gasUsed"] * receipt["effectiveGasPrice"]
            confirmations = eth.block_number - n + 1
            if fee > intent.max_fee_wei or confirmations < intent.min_confirmations:
                raise ValueError("fee or confirmation requirement not met")
            if eth.get_block(n)["hash"] != block["hash"]:
                raise ValueError("canonical block changed")
        except (TransactionNotFound, BlockNotFound) as exc:
            raise ValueError("transaction or block unavailable") from exc
        return TokenEvidence(chain, genesis, tx_hash.lower(), Web3.to_hex(block["hash"]),
                             n, 0, token, payer, payee, intent.amount_atomic, fee, confirmations)


class SettlementJournal:
    """Local observation journal; no authorization or transfer.

    Trusted operators supply unique obligation digests and pinned intents.
    One transaction may be bound to only one obligation per chain identity.
    Uncertainty is sticky review; no automatic replacement or credit.
    """
    def __init__(self, path):
        self.db = sqlite3.connect(path, timeout=5, isolation_level=None)
        try:
            self.db.execute("""CREATE TABLE IF NOT EXISTS token_observations (
                obligation TEXT PRIMARY KEY, intent_digest TEXT NOT NULL,
                chain_id TEXT NOT NULL, genesis_hash TEXT NOT NULL,
                tx_hash TEXT NOT NULL, block_hash TEXT NOT NULL,
                state TEXT NOT NULL CHECK(state IN ('observed','needs_review')),
                UNIQUE(chain_id, genesis_hash, tx_hash)
            )""")
        except BaseException:
            self.db.close()
            raise

    def close(self):
        self.db.close()

    def status(self, obligation):
        row = self.db.execute("SELECT state FROM token_observations WHERE obligation=?",
                              (obligation,)).fetchone()
        return row[0] if row else None

    @staticmethod
    def _binding(obligation, intent):
        if type(obligation) is not str or not DIGEST.fullmatch(obligation) or type(intent) is not TokenIntent:
            raise ValueError("invalid obligation or intent")
        return hashlib.sha256(json.dumps(asdict(intent), sort_keys=True, separators=(",", ":"),
                                         allow_nan=False).encode("ascii")).hexdigest()

    def observe(self, obligation, intent, tx_hash, *, verifier):
        if type(verifier) is not LocalTokenVerifier:
            raise ValueError("local token verifier required")
        binding = self._binding(obligation, intent)
        # Validate actual chain evidence, never accept a caller-built receipt.
        evidence = verifier.verify_token(tx_hash, intent)
        self.db.execute("BEGIN IMMEDIATE")
        try:
            row = self.db.execute(
                "SELECT intent_digest,chain_id,genesis_hash,tx_hash,block_hash,state "
                "FROM token_observations WHERE obligation=?", (obligation,)).fetchone()
            values = (binding, str(evidence.chain_id), evidence.genesis_hash,
                      evidence.tx_hash, evidence.block_hash)
            if row is not None:
                if tuple(row[:4]) != values[:4]:
                    raise ValueError("obligation substitution")
                if row[4] != values[4]:
                    self.db.execute("UPDATE token_observations SET state='needs_review' WHERE obligation=?",
                                    (obligation,))
                state = self.status(obligation)
            else:
                try:
                    self.db.execute("INSERT INTO token_observations VALUES (?,?,?,?,?,?,'observed')",
                                    (obligation, *values))
                except sqlite3.IntegrityError as exc:
                    raise ValueError("transaction already assigned") from exc
                state = "observed"
            self.db.commit()
            return state
        finally:
            if self.db.in_transaction:
                self.db.rollback()

    def recheck(self, obligation, intent, *, verifier):
        if type(verifier) is not LocalTokenVerifier:
            raise ValueError("local token verifier required")
        binding = self._binding(obligation, intent)
        row = self.db.execute(
            "SELECT intent_digest,tx_hash,state FROM token_observations WHERE obligation=?",
            (obligation,)).fetchone()
        if row is None or row[0] != binding:
            raise ValueError("unknown or changed obligation")
        if row[2] == "needs_review":
            return "needs_review"
        try:
            return self.observe(obligation, intent, row[1], verifier=verifier)
        except ValueError:
            # A missing receipt or failed re-verification is uncertainty,
            # not proof of fraud or authorization for a replacement payment.
            self.db.execute("UPDATE token_observations SET state='needs_review' WHERE obligation=?",
                            (obligation,))
            return "needs_review"
