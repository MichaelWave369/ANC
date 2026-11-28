"""Phi Economic Mesh P2: bounded offline economic observation contract.

No network, ledger mutation, identity verification, or authority. The records
are synthetic reports, not verified payments. Sparse three-level 3x3 paths
are logical locations, not geometry or a claim of infinite allocation.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

SCHEMA = "phi369.anc.economic-pocket.snapshot.v1"
MAX_WIRE = 2 * 1024 * 1024
MAX_EVENTS = 4096
MAX_LEAVES = 729
MAX_WINDOW = 7 * 86400
MAX_TIME = 253402300799
MAX_AMOUNT = 2**256 - 1
PATH = re.compile(r"root/[1-9]/[1-9]/[1-9]", re.ASCII)
IDENT = re.compile(r"[A-Za-z0-9._:-]{1,128}", re.ASCII)
DIGEST = re.compile(r"[0-9a-f]{64}", re.ASCII)
AMOUNT = re.compile(r"[1-9][0-9]{0,77}", re.ASCII)
FIELDS = {"schema", "window_start", "window_end", "as_of", "coverage", "events"}
EVENT_FIELDS = {"event_id", "payer", "payee", "occurred_at", "observed_at",
                "amount_atomic", "delivery", "source_ref", "source_digest"}
COVERAGE_FIELDS = {"pocket", "state"}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")


def _match(value, pattern, name):
    if type(value) is not str or not pattern.fullmatch(value):
        raise ValueError("invalid " + name)
    return value


def _time(value):
    if type(value) is not int or not 0 <= value <= MAX_TIME:
        raise ValueError("invalid UTC epoch second")
    return value


def _object(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("duplicate JSON key")
        result[k] = v
    return result


def _nonfinite(_):
    raise ValueError("nonfinite JSON constant")


@dataclass(frozen=True, slots=True)
class SnapshotContext:
    """Caller-owned observation scope, not a trust or permission grant."""
    window_start: int
    window_end: int
    as_of: int
    pockets: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PocketSnapshot:
    canonical_json: bytes
    snapshot_digest: str

    def to_payload(self):
        return json.loads(self.canonical_json)

    @property
    def authority_granted(self):
        return False

    @property
    def evidence_verified(self):
        return False

    @property
    def real_funds(self):
        return False


def leaf_path(*digits):
    """Three levels of nine children each; 1–9 only."""
    if len(digits) != 3 or any(type(x) is not int or not 1 <= x <= 9 for x in digits):
        raise ValueError("three integer pocket indices 1–9 required")
    return "root/" + "/".join(map(str, digits))


def ancestors(pocket):
    _match(pocket, PATH, "leaf pocket")
    parts = pocket.split("/")
    return tuple("/".join(parts[:i]) for i in range(1, 5))


def _context(context):
    if type(context) is not SnapshotContext:
        raise ValueError("independent snapshot context required")
    start, end, cutoff = map(_time, (context.window_start, context.window_end, context.as_of))
    if not start < end <= cutoff or end-start > MAX_WINDOW:
        raise ValueError("invalid observation window")
    if type(context.pockets) is not tuple or not 1 <= len(context.pockets) <= MAX_LEAVES:
        raise ValueError("invalid pocket scope")
    paths = {_match(p, PATH, "scope pocket") for p in context.pockets}
    if len(paths) != len(context.pockets):
        raise ValueError("duplicate scope pocket")
    return start, end, cutoff, paths


def parse_snapshot(wire, *, context):
    """Validate bounded ASCII/UTF-8 JSON bytes against independent scope.

    The normalized digest is order-insensitive for the two record collections.
    It binds reported data, not truth, completeness, identity or signatures.
    No input authority fields, unknown extensions or real asset fields allowed.
    """
    start, end, cutoff, paths = _context(context)
    if type(wire) is not bytes or not 1 <= len(wire) <= MAX_WIRE:
        raise ValueError("invalid wire size")
    try:
        payload = json.loads(wire.decode("utf-8"), object_pairs_hook=_object,
                             parse_constant=_nonfinite)
    except (UnicodeError, RecursionError, ValueError) as exc:
        raise ValueError("invalid snapshot JSON") from exc
    if type(payload) is not dict or set(payload) != FIELDS or payload["schema"] != SCHEMA:
        raise ValueError("unsupported snapshot schema")
    if tuple(map(_time, (payload["window_start"], payload["window_end"], payload["as_of"]))) != (start,end,cutoff):
        raise ValueError("window differs from independent scope")
    coverage, events = payload["coverage"], payload["events"]
    if type(coverage) is not list or len(coverage) != len(paths):
        raise ValueError("explicit coverage required for every scoped leaf")
    if type(events) is not list or len(events) > MAX_EVENTS:
        raise ValueError("invalid event collection")
    seen = {}
    for c in coverage:
        if type(c) is not dict or set(c) != COVERAGE_FIELDS:
            raise ValueError("invalid coverage record")
        p = _match(c["pocket"], PATH, "coverage pocket")
        state = c["state"]
        if p not in paths or p in seen or type(state) is not str or state not in ("unknown", "reported_partial"):
            raise ValueError("invalid or duplicate coverage")
        seen[p] = state
    if set(seen) != paths:
        raise ValueError("scope coverage mismatch")

    ids = set()
    for e in events:
        if type(e) is not dict or set(e) != EVENT_FIELDS:
            raise ValueError("unsupported event fields")
        event_id = _match(e["event_id"], IDENT, "event identifier")
        if event_id in ids:
            raise ValueError("duplicate event identifier")
        ids.add(event_id)
        payer, payee = (_match(e[k], PATH, k) for k in ("payer","payee"))
        if payer == payee or any(seen.get(p) != "reported_partial" for p in (payer,payee)):
            raise ValueError("distinct reported endpoints within scope required")
        occurred, observed = map(_time, (e["occurred_at"],e["observed_at"]))
        if not start <= occurred < end or not occurred <= observed <= cutoff:
            raise ValueError("event outside causal observation window")
        amount = e["amount_atomic"]
        if amount is not None:
            _match(amount, AMOUNT, "synthetic atomic amount")
            if int(amount) > MAX_AMOUNT:
                raise ValueError("amount exceeds uint256")
        delivery = e["delivery"]
        if type(delivery) is not str or delivery not in ("reported_delivered","reported_not_delivered","unknown"):
            raise ValueError("invalid reported delivery status")
        _match(e["source_ref"], IDENT, "opaque source reference")
        _match(e["source_digest"], DIGEST, "source digest")
    payload["coverage"] = sorted(coverage,key=lambda c:c["pocket"])
    payload["events"] = sorted(events,key=lambda e:e["event_id"])
    canonical = _canonical(payload)
    if len(canonical) > MAX_WIRE:
        raise ValueError("canonical snapshot too large")
    digest = hashlib.sha256(b"phi369.anc.economic-pocket.snapshot.v1\x00"+canonical).hexdigest()
    return PocketSnapshot(canonical,digest)
