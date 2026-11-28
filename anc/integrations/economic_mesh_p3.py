"""Phi Economic Mesh P3: sparse prefix aggregation of unverified reports.

All counts and sums describe only the input snapshot. They are not balances,
settlement, actual economic volume or authorization.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from types import MappingProxyType

from anc.integrations.economic_pocket_p2 import ancestors, parse_snapshot

PREFIX = re.compile(r"root(?:/[1-9]){0,3}", re.ASCII)
DIRECTIONS = ("internal", "incoming", "outgoing")


def capacity(path):
    if type(path) is not str or not PREFIX.fullmatch(path):
        raise ValueError("invalid pocket prefix")
    return 9 ** (3-path.count("/"))


@dataclass(frozen=True, slots=True)
class Flow:
    events: int = 0
    known_amount_events: int = 0
    unknown_amount_events: int = 0
    known_amount_sum: int = 0
    reported_delivered: int = 0
    reported_not_delivered: int = 0
    unknown_delivery: int = 0


@dataclass(frozen=True, slots=True)
class PocketAggregate:
    capacity: int
    reported_partial_leaves: int
    unknown_leaves: int
    unscoped_leaves: int
    internal: Flow
    incoming: Flow
    outgoing: Flow

    @property
    def known_reported_net(self):
        return self.incoming.known_amount_sum - self.outgoing.known_amount_sum

    @property
    def complete(self):
        return False


@dataclass(frozen=True, slots=True)
class Mesh:
    snapshot_digest: str
    nodes: MappingProxyType
    coverage_visits: int
    event_visits: int

    @property
    def authority_granted(self):
        return False

    @property
    def real_funds(self):
        return False

    def query(self, prefix):
        cap = capacity(prefix)
        return self.nodes.get(prefix, PocketAggregate(cap,0,0,cap,Flow(),Flow(),Flow()))


class _Node:
    def __init__(self):
        self.partial = self.unknown = 0
        self.flows = {d:[0]*7 for d in DIRECTIONS}

    def add(self, direction, event):
        f = self.flows[direction]
        f[0] += 1
        amount = event["amount_atomic"]
        if amount is None:
            f[2] += 1
        else:
            f[1] += 1
            f[3] += int(amount)
        f[{"reported_delivered":4,"reported_not_delivered":5,"unknown":6}[event["delivery"]]] += 1

    def freeze(self, path):
        cap = capacity(path)
        return PocketAggregate(cap,self.partial,self.unknown,cap-self.partial-self.unknown,
                               *(Flow(*self.flows[d]) for d in DIRECTIONS))


def build_mesh(wire, *, context):
    """Validate at entry; visit only ancestors of scoped leaves and endpoints.

    For a given prefix an event is counted once, either internal, incoming
    or outgoing. A report may appear at several levels; do not sum levels.
    """
    snapshot = parse_snapshot(wire,context=context)
    data = snapshot.to_payload()
    nodes = {}
    coverage_visits = event_visits = 0
    for c in data["coverage"]:
        for path in ancestors(c["pocket"]):
            if path not in nodes:
                nodes[path] = _Node()
            node = nodes[path]
            if c["state"] == "unknown":
                node.unknown += 1
            else:
                node.partial += 1
            coverage_visits += 1
    for e in data["events"]:
        p,q = set(ancestors(e["payer"])),set(ancestors(e["payee"]))
        for path in p|q:
            direction = "internal" if path in p and path in q else ("outgoing" if path in p else "incoming")
            nodes[path].add(direction,e)
            event_visits += 1
    frozen = MappingProxyType({p:nodes[p].freeze(p) for p in sorted(nodes)})
    return Mesh(snapshot.snapshot_digest,frozen,coverage_visits,event_visits)
