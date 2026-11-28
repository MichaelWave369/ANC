"""ANCHOR R8: offline x402 requirements and ERC-8004 reference profile.

No HTTP requests, wallet, signature construction, settlement or registry writes.
Strict supported subsets, not full protocol implementations.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone

from anc.integrations.economic_contract import PROPOSAL_SCHEMA, proposal_digest

ADDRESS = re.compile(r"0x[0-9a-fA-F]{40}", re.ASCII)
NETWORK = re.compile(r"eip155:([1-9][0-9]{0,14})", re.ASCII)
ATOMIC = re.compile(r"[1-9][0-9]{0,77}", re.ASCII)
UINT = re.compile(r"(?:0|[1-9][0-9]{0,77})", re.ASCII)
HASH = re.compile(r"[0-9a-f]{64}", re.ASCII)
# Offline examples only, not a declaration of supported facilitators.
TEST_NETWORKS = frozenset({"eip155:43113", "eip155:84532", "eip155:11155111"})
REQUIRED = frozenset({"scheme", "network", "asset", "amount", "payTo",
                      "maxTimeoutSeconds", "extra"})


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")


def _digest(obj):
    return hashlib.sha256(_canonical(obj)).hexdigest()


def _address(value):
    if type(value) is not str or not ADDRESS.fullmatch(value) or int(value, 16) == 0:
        raise ValueError("invalid nonzero address")
    return value.lower()


def _text(value, limit=128):
    if (type(value) is not str or not 1 <= len(value) <= limit
            or not value.isascii() or not value.isprintable()):
        raise ValueError("invalid bounded text")
    return value


def _timestamp(now):
    if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("timezone-aware clock required")
    return now.astimezone(timezone.utc).timestamp()


@dataclass(frozen=True, slots=True)
class ExactContext:
    """Trusted local fixture configuration; never read from seller response."""
    network: str
    asset: str
    payer: str
    payee: str
    domain_name: str
    domain_version: str
    operation_digest: str
    max_amount_atomic: int
    received_at: int
    deadline: int


@dataclass(frozen=True, slots=True)
class UnverifiedRequirements:
    proposal_json: str

    @property
    def quote_verified(self):
        return False

    @property
    def authority_granted(self):
        return False

    def to_proposal(self):
        return json.loads(self.proposal_json)


def normalize_exact_requirements(requirements, context, *, x402_version, request_id, now):
    """Translate ONE already selected v2 requirements object to ANC R1.

    No full PaymentRequired envelope, extensions, payment payload or signature.
    Caller independently selects the option, binds exact resource and operation
    to operation_digest, and records receipt time/deadline. Timeout is a local
    observation window, not a protocol authorization expiry.
    """
    instant = _timestamp(now)
    if type(context) is not ExactContext or type(x402_version) is not int or x402_version != 2:
        raise ValueError("v2 exact context required")
    if type(requirements) is not dict or set(requirements) != REQUIRED:
        raise ValueError("unsupported requirement shape")
    q = dict(requirements)
    if type(q["scheme"]) is not str or q["scheme"] != "exact":
        raise ValueError("unsupported scheme")
    network = q["network"]
    if (type(network) is not str or network not in TEST_NETWORKS
            or network != context.network):
        raise ValueError("wrong or unsupported test network")
    token, payer, payee = map(_address, (q["asset"], context.payer, q["payTo"]))
    if token != _address(context.asset) or payee != _address(context.payee) or payer == payee:
        raise ValueError("wrong asset or recipient")
    extra = q["extra"]
    if type(extra) is not dict or set(extra) not in (
            {"name", "version"}, {"name", "version", "assetTransferMethod"}):
        raise ValueError("unsupported extra fields")
    if extra.get("assetTransferMethod", "eip3009") != "eip3009":
        raise ValueError("only eip3009 requirements supported")
    if (_text(extra["name"]) != _text(context.domain_name)
            or _text(extra["version"]) != _text(context.domain_version)):
        raise ValueError("wrong token domain")
    amount = q["amount"]
    if (type(amount) is not str or not ATOMIC.fullmatch(amount) or int(amount) >= 2**256
            or type(context.max_amount_atomic) is not int
            or not 0 < context.max_amount_atomic < 2**256
            or int(amount) > context.max_amount_atomic):
        raise ValueError("invalid amount or exceeds local cap")
    timeout = q["maxTimeoutSeconds"]
    if (type(timeout) is not int or not 1 <= timeout <= 300
            or type(context.received_at) is not int or type(context.deadline) is not int
            or not 0 <= context.received_at <= instant < context.deadline <= 253402300799):
        raise ValueError("invalid local time window")
    if type(context.operation_digest) is not str or not HASH.fullmatch(context.operation_digest):
        raise ValueError("independent operation binding required")
    p = dict(schema=PROPOSAL_SCHEMA, request_id=request_id, rail="x402", chain=network,
             asset=network+"/erc20:"+token, payer=payer, payee=payee,
             amount_atomic=amount, quote_digest=_digest({"x402Version":2,"requirements":q}),
             operation_digest=context.operation_digest,
             expires_at=min(context.received_at+timeout, context.deadline))
    proposal_digest(p, now=now)
    return UnverifiedRequirements(_canonical(p).decode("ascii"))


@dataclass(frozen=True, slots=True)
class AgentReference:
    """ERC-8004-shaped identifier, NOT proof of registration or ownership."""
    agent_registry: str
    agent_id: str

    @property
    def identity_verified(self):
        return False


def parse_agent_reference(registry, agent_id):
    if type(registry) is not str or len(registry) > 80:
        raise ValueError("invalid registry")
    parts = registry.rsplit(":", 1)
    if len(parts) != 2 or not NETWORK.fullmatch(parts[0]):
        raise ValueError("invalid EVM registry namespace")
    if type(agent_id) is not str or not UINT.fullmatch(agent_id) or int(agent_id) >= 2**256:
        raise ValueError("invalid agent id")
    return AgentReference(parts[0]+":"+_address(parts[1]), agent_id)


def private_evidence_index(registry, agent_id, signed_wire, *, reference_salt):
    """Local opaque index for separately retained R4 wire; not feedback.

    Does not verify signature or bind an agent identity to the evidence.
    A fresh caller-generated secret random 32-byte salt limits guessing
    of the wire digest; never publish the index or salt automatically.
    """
    ref = parse_agent_reference(registry, agent_id)
    if type(signed_wire) is not bytes or not 1 <= len(signed_wire) <= 16384:
        raise ValueError("invalid evidence bytes")
    if type(reference_salt) is not bytes or len(reference_salt) != 32:
        raise ValueError("32-byte private salt required")
    return {
        "schema": "phi369.anc.private.evidence-index.v1",
        "agentRegistry": ref.agent_registry, "agentId": ref.agent_id,
        "wire_commitment": hashlib.sha256(
            b"phi369.anc.private.evidence-index.v1\x00"+reference_salt+signed_wire
        ).hexdigest(),
        "identity_verified": False, "evidence_verified": False,
        "authority_granted": False, "publishable": False,
    }
