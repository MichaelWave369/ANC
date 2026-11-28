"""Operation ANCHOR R1: local, unsigned, non-authorizing payment evidence."""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from datetime import datetime, timezone

from anc.integrations.phishield_contract import (
    make_anc_advisory, parse_anc_advisory, reference_phishield_gate,
    ReferencePolicyResult,
)

SCHEMA = "phi369.anc.economic.advisory.v1"
PROPOSAL_SCHEMA = "phi369.anc.economic.proposal.v1"
FIELDS = frozenset({
    "schema", "request_id", "rail", "chain", "asset", "payer", "payee",
    "amount_atomic", "quote_digest", "operation_digest", "expires_at",
})
TOKEN = re.compile(r"[A-Za-z0-9._:/-]{1,160}", re.ASCII)
DIGEST = re.compile(r"[0-9a-f]{64}", re.ASCII)
AMOUNT = re.compile(r"[1-9][0-9]{0,77}", re.ASCII)
RAILS = frozenset({"simulation", "mpay", "x402"})


def _instant(now):
    if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("timezone-aware clock required")
    return now.astimezone(timezone.utc)


def proposal_digest(proposal, *, now):
    """Validate a normalized proposal and hash canonical ASCII JSON.

    This is an ANC-local format, not an MPay/x402 signature format.
    Identifiers are opaque, case-sensitive; adapters must verify and normalize
    real protocol evidence independently. A digest is not authentication.
    """
    instant = _instant(now)
    if not isinstance(proposal, Mapping) or set(proposal) != FIELDS:
        raise ValueError("invalid proposal fields")
    p = dict(proposal)
    if p["schema"] != PROPOSAL_SCHEMA:
        raise ValueError("invalid proposal schema")
    for field in ("request_id", "rail", "chain", "asset", "payer", "payee"):
        if type(p[field]) is not str or not TOKEN.fullmatch(p[field]):
            raise ValueError("invalid identifier: " + field)
    if p["rail"] not in RAILS:
        raise ValueError("unsupported rail")
    for field in ("quote_digest", "operation_digest"):
        if type(p[field]) is not str or not DIGEST.fullmatch(p[field]):
            raise ValueError("invalid digest: " + field)
    amount = p["amount_atomic"]
    if type(amount) is not str or not AMOUNT.fullmatch(amount) or int(amount) >= 2**256:
        raise ValueError("invalid atomic amount")
    expiry = p["expires_at"]
    if type(expiry) is not int or not instant.timestamp() < expiry <= 253402300799:
        raise ValueError("invalid or expired proposal")
    canonical = json.dumps(p, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def make_economic_advisory(proposal, guard_result, *, now, ttl_seconds=30):
    """Trusted in-process caller associates a detector result with this proposal.

    No signing, credentials, network access, wallet or settlement is performed.
    """
    digest = proposal_digest(proposal, now=now)
    risk = make_anc_advisory(
        guard_result, request_id=digest, scope="pre_service",
        now=now, ttl_seconds=ttl_seconds,
    )
    return {
        "schema": SCHEMA, "proposal_digest": digest,
        "risk": risk.to_payload(), "authority_granted": False,
    }


def parse_economic_advisory(payload, proposal, *, now):
    """Strict structural and request binding checks; NOT producer authentication."""
    digest = proposal_digest(proposal, now=now)
    if not isinstance(payload, Mapping) or set(payload) != {
        "schema", "proposal_digest", "risk", "authority_granted"
    }:
        raise ValueError("invalid economic advisory fields")
    if (payload["schema"] != SCHEMA or payload["proposal_digest"] != digest
            or payload["authority_granted"] is not False):
        raise ValueError("invalid economic advisory binding or authority")
    return parse_anc_advisory(
        payload["risk"], request_id=digest, scope="pre_service", now=now,
    )


def reference_economic_screen(payload, proposal, *, now,
                              authority_verified=False, consent_verified=False,
                              budget_reserved=False, fresh_request=False,
                              quote_verified=False):
    """Inert simulation screen. All flags are independent trusted test fixtures.

    No replay store, budget reservation, or verification is implemented here.
    Never accept these flags from an agent, remote payload, or ANC score.
    """
    try:
        risk = parse_economic_advisory(payload, proposal, now=now)
    except (ValueError, TypeError, KeyError, OverflowError):
        return ReferencePolicyResult("deny", "invalid, expired, or unbound evidence")
    if any(flag is not True for flag in (
        authority_verified, consent_verified, budget_reserved,
        fresh_request, quote_verified,
    )):
        return ReferencePolicyResult("deny", "independent prerequisites absent")
    return reference_phishield_gate(
        risk.to_payload(), request_id=risk.request_id, scope="pre_service",
        authority_verified=authority_verified, consent_verified=consent_verified,
        now=now,
    )
