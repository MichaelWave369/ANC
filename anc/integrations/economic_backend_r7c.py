"""Explicit, read-only ANC computational backend interface.

No implicit backend selection, authorization, replay consumption or execution.
The native extension is optional for Python callers and required for Rust callers.
"""
from __future__ import annotations

import importlib
import itertools
import json
from bisect import bisect_right
from dataclasses import asdict
from inspect import isbuiltin

from anc.integrations.economic_pocket_p2 import (
    SnapshotContext, MAX_WIRE, PATH, _context, parse_snapshot,
)
from anc.integrations.economic_mesh_p3 import build_mesh

MESH_API = "phi369.anc.python.r7a.v1"
RELATIONAL_API = "phi369.anc.python.r7b.v1"
MAX_TRIPLES = 27
PREFIXES = ("root",) + tuple(
    "root/" + "/".join(map(str, digits))
    for depth in range(1, 4)
    for digits in itertools.product(range(1, 10), repeat=depth)
)


class NativeUnavailable(RuntimeError):
    """The requested native extension is absent or incompatible."""


def _inputs(wire, context, backend):
    if type(backend) is not str or backend not in ("python", "rust"):
        raise ValueError("explicit backend must be python or rust")
    _context(context)
    if type(wire) is not bytes or not 1 <= len(wire) <= MAX_WIRE:
        raise ValueError("invalid wire size")


def _native(operation, version_field, version):
    try:
        module = importlib.import_module("_anc_native")
    except ImportError as exc:
        raise NativeUnavailable("requested native extension unavailable") from exc
    function = getattr(module, operation, None)
    if getattr(module, version_field, None) != version or not isbuiltin(function):
        raise NativeUnavailable("incompatible native extension")
    return function


def _native_result(raw):
    result = json.loads(raw)
    if type(result) is not dict or any(
        result.get(k) is not False
        for k in ("authority_granted", "evidence_verified", "real_funds")
    ):
        raise RuntimeError("invalid native report flags")
    return result


def _context_bytes(context):
    return json.dumps(asdict(context), separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _prefix_row(aggregate):
    row = asdict(aggregate)
    for direction in ("internal", "incoming", "outgoing"):
        row[direction]["known_amount_sum"] = str(row[direction]["known_amount_sum"])
    row.update(known_reported_net=str(aggregate.known_reported_net), complete=False)
    return row


def _python_mesh(wire, context):
    snap = parse_snapshot(wire, context=context)
    mesh = build_mesh(wire, context=context)
    rows = {}
    for prefix in PREFIXES:
        rows[prefix] = _prefix_row(mesh.query(prefix))
    return dict(canonical=snap.canonical_json.decode("ascii"), digest=snap.snapshot_digest,
                prefixes=rows, allocated_nodes=len(mesh.nodes),
                coverage_visits=mesh.coverage_visits, event_visits=mesh.event_visits,
                authority_granted=False, evidence_verified=False, real_funds=False)


def analyze_snapshot(wire: bytes, *, context: SnapshotContext, backend: str) -> dict:
    """Return the same report shape from an explicitly selected implementation.

    Native errors are propagated. Python does not import the extension.
    """
    _inputs(wire, context, backend)
    if backend == "python":
        return _python_mesh(wire, context)
    call = _native("analyze_snapshot", "API_VERSION", MESH_API)
    return _native_result(call(wire, _context_bytes(context)))


def _triples(triples, context):
    if type(triples) is not tuple or len(triples) > MAX_TRIPLES:
        raise ValueError("at most 27 triples in a tuple required")
    scope = set(context.pockets)
    for triple in triples:
        if type(triple) is not tuple or len(triple) != 3 or any(
            type(p) is not str or not PATH.fullmatch(p) or p not in scope
            for p in triple
        ) or len(set(triple)) != 3:
            raise ValueError("three distinct scoped leaf paths required")
    return triples


def _reachable(start, adjacency):
    seen, todo = set(), [start]
    while todo:
        node = todo.pop()
        if node not in seen:
            seen.add(node)
            todo.extend(adjacency[node] - seen)
    return seen


def _components(nodes, forward, reverse=None):
    left, sizes = set(nodes), []
    while left:
        node = min(left)
        group = _reachable(node, forward)
        if reverse is not None:
            group &= _reachable(node, reverse)
        sizes.append(len(group))
        left -= group
    return sorted(sizes)


def _python_relations(wire, context, triples):
    snap = parse_snapshot(wire, context=context)
    data = snap.to_payload()
    nodes = context.pockets
    forward = {p: set() for p in nodes}
    reverse = {p: set() for p in nodes}
    weak = {p: set() for p in nodes}
    junctions = {}
    for event in data["events"]:
        a, b = event["payer"], event["payee"]
        forward[a].add(b)
        reverse[b].add(a)
        weak[a].add(b)
        weak[b].add(a)
        row = junctions.setdefault((a,b), dict(
            payer=a, payee=b, reports=0, unknown_amounts=0, known_sum=0, times=[]))
        row["reports"] += 1
        row["times"].append(event["occurred_at"])
        if event["amount_atomic"] is None:
            row["unknown_amounts"] += 1
        else:
            row["known_sum"] += int(event["amount_atomic"])
    for row in junctions.values():
        row["times"].sort()
        row["known_sum"] = str(row["known_sum"])
    strong = _components(nodes, forward, reverse)
    structure = dict(scoped_vertices=len(nodes),
        unknown_vertices=sum(x["state"] == "unknown" for x in data["coverage"]),
        directed_edges=len(junctions), reports=len(data["events"]),
        reciprocal_pairs=sum(a < b and (b,a) in junctions for a,b in junctions),
        weak_component_sizes=_components(nodes, weak), strong_component_sizes=strong,
        vertices_in_directed_cycles=sum(n for n in strong if n > 1))
    witnesses = []
    for a,b,c in triples:
        times = []
        for edge in ((a,b),(b,c),(c,a)):
            candidates = junctions.get(edge, {}).get("times", [])
            i = bisect_right(candidates, times[-1]) if times else 0
            if i == len(candidates):
                break
            times.append(candidates[i])
        witnesses.append(dict(triple=[a,b,c], times=times if len(times)==3 else None))
    return dict(schema="phi369.anc.relational.r4b.v1", snapshot_digest=snap.snapshot_digest,
        structure=structure, junctions=[junctions[k] for k in sorted(junctions)],
        witnesses=witnesses, authority_granted=False, evidence_verified=False, real_funds=False)


def analyze_relations(wire: bytes, *, context: SnapshotContext, triples: tuple = (),
                      backend: str) -> dict:
    """Bounded relational report; no inference of fraud, identity or settlement."""
    _inputs(wire, context, backend)
    triples = _triples(triples, context)
    if backend == "python":
        return _python_relations(wire, context, triples)
    call = _native("analyze_relations", "RELATIONAL_API_VERSION", RELATIONAL_API)
    queries = "\n".join(",".join(t) for t in triples).encode("ascii")
    return _native_result(call(wire, _context_bytes(context), queries))
