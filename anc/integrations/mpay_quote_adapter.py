"""ANCHOR R2: offline structural adapter for documented MPay 402 quotes.

Unverified quote evidence only. No network, signing, signature verification,
payment construction, authorization, or settlement.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
from collections.abc import Mapping

from anc.integrations.economic_contract import PROPOSAL_SCHEMA, proposal_digest

LOCAL_CHAIN = 43112
FIELDS = frozenset({
    "quoteId", "operation", "resource", "commitId", "signedOperation",
    "chainId", "asset", "token", "decimals", "symbol", "payee", "amount",
    "expiresAt", "salt", "rails", "channelContract", "tokenDomain",
})
ADDRESS = re.compile(r"0x[0-9a-fA-F]{40}", re.ASCII)
HASH = re.compile(r"0x[0-9a-fA-F]{64}", re.ASCII)
AMOUNT = re.compile(r"[1-9][0-9]{0,77}", re.ASCII)
OPERATIONS = frozenset({"mist.read", "repo.fetch", "ci.run"})


def _address(value):
    if type(value) is not str or not ADDRESS.fullmatch(value) or int(value, 16) == 0:
        raise ValueError("invalid address")
    return value.lower()


def _bounded(value, limit=512):
    if (type(value) is not str or not 1 <= len(value) <= limit
            or any(not 33 <= ord(c) <= 126 for c in value)):
        raise ValueError("invalid text identifier")
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("ascii")).hexdigest()


@dataclass(frozen=True, slots=True)
class LocalQuoteContext:
    """Independent local fixture inputs, not data supplied by a quote sender."""
    payer: str
    payee: str
    token: str
    channel_contract: str
    operation: str
    resource: str
    commit_id: str | None = None


@dataclass(frozen=True, slots=True)
class UnverifiedMPayQuote:
    """Immutable normalized evidence. Never pass as a verified quote."""
    proposal_json: str
    quote_id: str

    @property
    def quote_verified(self):
        return False

    @property
    def authority_granted(self):
        return False

    def to_proposal(self):
        return json.loads(self.proposal_json)


def normalize_local_quote(quote: Mapping, context: LocalQuoteContext, *,
                          request_id: str, now: datetime) -> UnverifiedMPayQuote:
    """Check documented local quote structure and expected request/deployment.

    Only the full documented quote shape is accepted. No EIP-712 hash
    recomputation or verification of ownership, delegation, signatures, token
    metadata or chain state. Context must come from independent local config.
    """
    if not isinstance(quote, Mapping) or set(quote) != FIELDS:
        raise ValueError("unsupported quote shape")
    q = dict(quote)
    if type(q["chainId"]) is not int or q["chainId"] != LOCAL_CHAIN:
        raise ValueError("only local chain 43112 supported")
    for field in ("quoteId", "salt"):
        if type(q[field]) is not str or not HASH.fullmatch(q[field]):
            raise ValueError("invalid hex digest")
    if type(q["operation"]) is not str or q["operation"] not in OPERATIONS:
        raise ValueError("unsupported operation")
    resource = _bounded(q["resource"])
    commit = q["commitId"]
    if q["operation"] == "ci.run":
        _bounded(commit)
        if not resource.startswith("repo:"):
            raise ValueError("CI resource must be a repository")
        signed = q["operation"] + ":" + resource + "@" + commit
    else:
        if commit is not None:
            raise ValueError("unexpected commit")
        signed = q["operation"] + ":" + resource
    if (q["operation"], resource, commit) != (
            context.operation, context.resource, context.commit_id):
        raise ValueError("quote differs from expected request")
    if q["signedOperation"] != signed or type(q["signedOperation"]) is not str:
        raise ValueError("signed operation mismatch")
    token, payee, contract = (_address(q[k]) for k in ("token", "payee", "channelContract"))
    if (token, payee, contract) != (
            _address(context.token), _address(context.payee), _address(context.channel_contract)):
        raise ValueError("unexpected deployment or recipient")
    expected_asset = f"eip155:{LOCAL_CHAIN}/erc20:{token}"
    if type(q["asset"]) is not str or q["asset"].lower() != expected_asset:
        raise ValueError("asset mismatch")
    if type(q["decimals"]) is not int or not 0 <= q["decimals"] <= 255:
        raise ValueError("invalid decimals")
    _bounded(q["symbol"], 32)
    rails = q["rails"]
    if (type(rails) is not list or not 1 <= len(rails) <= 2
            or any(type(r) is not str or r not in ("channel", "eip3009") for r in rails)
            or len(set(rails)) != len(rails) or "channel" not in rails):
        raise ValueError("invalid rails")
    domain = q["tokenDomain"]
    if type(domain) is not dict or set(domain) != {"name", "version"}:
        raise ValueError("unsupported token domain")
    for value in domain.values():
        if type(value) is not str or not 1 <= len(value) <= 128 or not value.isascii() or not value.isprintable():
            raise ValueError("invalid domain metadata")
    amount = q["amount"]
    if type(amount) is not str or not AMOUNT.fullmatch(amount) or int(amount) >= 2**256:
        raise ValueError("invalid atomic amount")
    p = dict(schema=PROPOSAL_SCHEMA, request_id=request_id, rail="mpay",
             chain=f"eip155:{LOCAL_CHAIN}", asset=expected_asset,
             payer=_address(context.payer), payee=payee, amount_atomic=amount,
             quote_digest=_digest(q),
             operation_digest=_digest([q["operation"], resource, commit]),
             expires_at=q["expiresAt"])
    proposal_digest(p, now=now)
    return UnverifiedMPayQuote(
        json.dumps(p, sort_keys=True, separators=(",", ":")), q["quoteId"].lower())
