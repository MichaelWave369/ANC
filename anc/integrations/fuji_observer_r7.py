"""ANCHOR R7b: opt-in, read-only Fuji RPC observation boundary.

No signer, wallet, payment execution, MPay validation or settlement authority.
The public RPC is a data source, not a cryptographic consensus proof.
"""
from __future__ import annotations

import http.client
import json
import re
import ssl
from dataclasses import dataclass

HOST = "api.avax-test.network"
PATH = "/ext/bc/C/rpc"
CHAIN_ID = 43113
MAX_RESPONSE = 2 * 1024 * 1024
HASH = re.compile(r"0x[0-9a-fA-F]{64}", re.ASCII)
QUANTITY = re.compile(r"0x(?:0|[1-9a-fA-F][0-9a-fA-F]{0,63})", re.ASCII)
METHODS = frozenset({"eth_chainId", "eth_getBlockByNumber",
                     "eth_getTransactionReceipt", "eth_blockNumber"})


class ObservationError(ValueError):
    """Unavailable or inconsistent evidence; never an authorization."""


def _hash(value):
    if type(value) is not str or not HASH.fullmatch(value):
        raise ObservationError("invalid hash")
    return value.lower()


def _quantity(value):
    if type(value) is not str or not QUANTITY.fullmatch(value):
        raise ObservationError("invalid RPC quantity")
    return int(value, 16)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ObservationError("duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ObservationError("nonfinite JSON constant")


def _post(method, params):
    """Fixed TLS destination, no proxy, redirect, custom URL or retries."""
    if method not in METHODS:
        raise ObservationError("RPC method not permitted")
    body = json.dumps(dict(jsonrpc="2.0", id=1, method=method, params=params),
                      separators=(",", ":"), allow_nan=False).encode("ascii")
    if len(body) > 2048:
        raise ObservationError("RPC request too large")
    conn = http.client.HTTPSConnection(HOST, 443, timeout=8,
                                       context=ssl.create_default_context())
    try:
        conn.request("POST", PATH, body=body, headers={
            "Content-Type": "application/json", "Accept": "application/json",
            "Accept-Encoding": "identity", "Connection": "close"})
        response = conn.getresponse()
        if response.status != 200 or response.getheader("Content-Encoding", "identity") != "identity":
            raise ObservationError("unexpected HTTP response")
        raw = response.read(MAX_RESPONSE + 1)
        if len(raw) > MAX_RESPONSE:
            raise ObservationError("RPC response too large")
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                          parse_constant=_reject_constant)
        if (type(data) is not dict or set(data) != {"jsonrpc", "id", "result"}
                or data["jsonrpc"] != "2.0" or type(data["id"]) is not int
                or data["id"] != 1):
            raise ObservationError("RPC error or malformed response")
        return data["result"]
    except (OSError, http.client.HTTPException, UnicodeError, ValueError, RecursionError) as exc:
        raise ObservationError("Fuji RPC unavailable or malformed") from exc
    finally:
        conn.close()


@dataclass(frozen=True, slots=True)
class FujiReceiptObservation:
    chain_id: int
    genesis_hash: str
    tx_hash: str
    block_hash: str
    block_number: int
    confirmations: int

    @property
    def authority_granted(self):
        return False

    @property
    def settlement_verified(self):
        return False

    @property
    def real_funds(self):
        return False


class FujiObserver:
    """Explicit opt-in and independently provisioned genesis pin required.

    Reads only the fixed public Fuji endpoint. No request is issued at
    construction. A successful observation means the provider reported
    canonical inclusion and success, not token delivery or finality.
    """
    def __init__(self, *, expected_genesis, enabled=False):
        if enabled is not True:
            raise ObservationError("explicit Fuji observation opt-in required")
        self._genesis = _hash(expected_genesis)
        if self._genesis == "0x" + "0"*64:
            raise ObservationError("nonzero independently obtained genesis pin required")

    def _block(self, height):
        block = _post("eth_getBlockByNumber", [hex(height), False])
        if type(block) is not dict or _quantity(block.get("number")) != height:
            raise ObservationError("canonical block unavailable")
        return block

    def check_identity(self):
        if _quantity(_post("eth_chainId", [])) != CHAIN_ID:
            raise ObservationError("wrong chain")
        if _hash(self._block(0).get("hash")) != self._genesis:
            raise ObservationError("genesis pin mismatch")
        return CHAIN_ID, self._genesis

    def observe(self, tx_hash, *, min_confirmations=2):
        tx_hash = _hash(tx_hash)
        if type(min_confirmations) is not int or not 1 <= min_confirmations <= 100:
            raise ObservationError("invalid confirmation requirement")
        self.check_identity()
        receipt = _post("eth_getTransactionReceipt", [tx_hash])
        if type(receipt) is not dict or _hash(receipt.get("transactionHash")) != tx_hash:
            raise ObservationError("receipt missing or mismatched")
        if _quantity(receipt.get("status")) != 1:
            raise ObservationError("unsuccessful transaction")
        height = _quantity(receipt.get("blockNumber"))
        if height < 1:
            raise ObservationError("invalid receipt height")
        block_hash = _hash(receipt.get("blockHash"))
        block = self._block(height)
        txs = block.get("transactions")
        if (type(txs) is not list or len(txs) > 20000
                or [_hash(h) for h in txs].count(tx_hash) != 1
                or _hash(block.get("hash")) != block_hash):
            raise ObservationError("inconsistent block membership")
        confirmations = _quantity(_post("eth_blockNumber", [])) - height + 1
        if confirmations < min_confirmations:
            raise ObservationError("insufficient observed depth")
        if _hash(self._block(height).get("hash")) != block_hash:
            raise ObservationError("block changed during observation")
        self.check_identity()
        return FujiReceiptObservation(CHAIN_ID, self._genesis, tx_hash,
                                      block_hash, height, confirmations)
