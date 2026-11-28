"""ANCHOR R4: authenticated, non-authorizing local economic evidence."""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey, Ed25519PublicKey,
)

from anc.integrations.economic_contract import parse_economic_advisory

SCHEMA = "phi369.anc.economic.signed.v1"
DOMAIN = b"phi369.anc.economic.signed.v1\x00"
MAX_WIRE = 16384
MAX_TTL = 120
IDENT = re.compile(r"[A-Za-z0-9._:-]{1,128}", re.ASCII)
NONCE = re.compile(r"[0-9a-f]{32}", re.ASCII)
SIGNATURE = re.compile(r"[0-9a-f]{128}", re.ASCII)
BODY = frozenset({"schema", "issuer", "key_id", "audience", "nonce",
                  "issued_at", "expires_at", "advisory"})


def _canonical(value):
    # Python reference encoding only, not RFC 8785 or EIP-712.
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")


def _clock(now):
    if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("timezone-aware clock required")
    return now.astimezone(timezone.utc).timestamp()


def _check_body(body, now):
    instant = _clock(now)
    if type(body) is not dict or set(body) != BODY or body["schema"] != SCHEMA:
        raise ValueError("unsupported signed body")
    for field in ("issuer", "key_id", "audience"):
        if type(body[field]) is not str or not IDENT.fullmatch(body[field]):
            raise ValueError("invalid identity")
    if type(body["nonce"]) is not str or not NONCE.fullmatch(body["nonce"]):
        raise ValueError("invalid nonce")
    start, end = body["issued_at"], body["expires_at"]
    if (type(start) is not int or type(end) is not int
            or not 0 <= start < end <= 253402300799
            or end - start > MAX_TTL or not start <= instant < end):
        raise ValueError("invalid signed validity window")


@dataclass(frozen=True, slots=True)
class TrustedKey:
    """Verifier-owned configuration; never constructed from a wire message."""
    public_key: Ed25519PublicKey
    not_before: int
    not_after: int
    revoked: bool = False


@dataclass(frozen=True, slots=True)
class VerifiedEvidence:
    issuer: str
    key_id: str
    audience: str
    proposal_digest: str
    nonce: str
    posture: str
    recommended_action: str
    signal_count: int

    @property
    def authority_granted(self):
        return False


class ReplayStore:
    """Persistent single-domain acceptance journal, not payment idempotency.

    Share one trusted local file across verifier processes. No automatic
    pruning, migration, replication or rollback protection in this prototype.
    """
    def __init__(self, path: str | Path):
        self.db = sqlite3.connect(path, timeout=5, isolation_level=None)
        try:
            self.db.execute("""CREATE TABLE IF NOT EXISTS anc_evidence_seen (
                issuer TEXT NOT NULL, nonce TEXT NOT NULL,
                audience TEXT NOT NULL, proposal_digest TEXT NOT NULL,
                PRIMARY KEY (issuer, nonce),
                UNIQUE (issuer, audience, proposal_digest)
            )""")
        except BaseException:
            self.db.close()
            raise

    def close(self):
        self.db.close()

    def claim(self, issuer, nonce, audience, digest):
        # A single atomic insert; uniqueness applies across rotations.
        try:
            self.db.execute("INSERT INTO anc_evidence_seen VALUES (?, ?, ?, ?)",
                            (issuer, nonce, audience, digest))
        except sqlite3.IntegrityError as exc:
            raise ValueError("replayed nonce or already accepted proposal") from exc


def sign_evidence(advisory, proposal, *, private_key: Ed25519PrivateKey,
                  issuer, key_id, audience, nonce, issued_at, expires_at, now):
    """Trusted local issuer only. Does not create, access or persist keys."""
    if not isinstance(private_key, Ed25519PrivateKey):
        raise ValueError("Ed25519 private key required")
    body = dict(schema=SCHEMA, issuer=issuer, key_id=key_id, audience=audience,
                nonce=nonce, issued_at=issued_at, expires_at=expires_at,
                advisory=advisory)
    _check_body(body, now)
    risk = parse_economic_advisory(advisory, proposal, now=now)
    _check_expiry(body, risk, proposal)
    # Snapshot through canonical serialization before signing.
    body_bytes = _canonical(body)
    if len(body_bytes) > MAX_WIRE:
        raise ValueError("oversized body")
    snapshot = json.loads(body_bytes)
    sig = private_key.sign(DOMAIN + body_bytes).hex()
    wire = _canonical({"body": snapshot, "signature": sig})
    if len(wire) > MAX_WIRE:
        raise ValueError("oversized envelope")
    return wire


def _check_expiry(body, risk, proposal):
    observed = datetime.fromisoformat(risk.observed_at.replace("Z", "+00:00")).timestamp()
    expiry = datetime.fromisoformat(risk.not_after.replace("Z", "+00:00")).timestamp()
    if (observed > body["issued_at"] + 1
            or body["expires_at"] > min(expiry, proposal["expires_at"])):
        raise ValueError("signed lifetime exceeds advisory or proposal window")


def verify_evidence(wire, proposal, *, trust, expected_issuer,
                    expected_audience, replay: ReplayStore, now):
    """Authenticate evidence and consume it once. No policy or payment grant.

    Trust is a verifier-owned mapping (issuer, key_id) -> TrustedKey.
    Any failure raises; consumers must fail closed, including storage errors.
    """
    if type(wire) is not bytes or not 1 <= len(wire) <= MAX_WIRE:
        raise ValueError("invalid wire length")
    try:
        envelope = json.loads(wire.decode("ascii"))
        # Exact canonical bytes also reject duplicate keys, whitespace and
        # alternate escape/number spellings; no custom signature algorithm.
        if _canonical(envelope) != wire:
            raise ValueError("noncanonical wire")
        if type(envelope) is not dict or set(envelope) != {"body", "signature"}:
            raise ValueError("invalid envelope")
        body, sig = envelope["body"], envelope["signature"]
        _check_body(body, now)
        if type(sig) is not str or not SIGNATURE.fullmatch(sig):
            raise ValueError("invalid signature encoding")
        if body["issuer"] != expected_issuer or body["audience"] != expected_audience:
            raise ValueError("issuer or audience mismatch")
        key = trust.get((body["issuer"], body["key_id"]))
        instant = _clock(now)
        if (not isinstance(key, TrustedKey)
                or not isinstance(key.public_key, Ed25519PublicKey)
                or key.revoked is not False
                or type(key.not_before) is not int or type(key.not_after) is not int
                or not key.not_before <= body["issued_at"] <= instant
                < body["expires_at"] <= key.not_after):
            raise ValueError("untrusted, revoked or out-of-window key")
        key.public_key.verify(bytes.fromhex(sig), DOMAIN + _canonical(body))
        risk = parse_economic_advisory(body["advisory"], proposal, now=now)
        _check_expiry(body, risk, proposal)
        digest = body["advisory"]["proposal_digest"]
        result = VerifiedEvidence(body["issuer"], body["key_id"], body["audience"],
                                  digest, body["nonce"], risk.posture,
                                  risk.recommended_action, risk.signal_count)
    except (InvalidSignature, UnicodeError, TypeError, KeyError, OverflowError,
            RecursionError) as exc:
        raise ValueError("invalid signed evidence") from exc
    # Consume only after all validation. Store errors propagate; no fallback.
    replay.claim(result.issuer, result.nonce, result.audience, result.proposal_digest)
    return result
