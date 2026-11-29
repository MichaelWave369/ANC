"""S1: bounded output projection, not a privacy or authorization policy."""
from __future__ import annotations

from anc.integrations import economic_backend_r7c as api
from anc.integrations.economic_mesh_p3 import PREFIX, build_mesh
from anc.integrations.economic_pocket_p2 import SnapshotContext

SCHEMA = "phi369.anc.snapshot.projection.s1.v1"
API_VERSION = "phi369.anc.python.s1.v1"
MAX_PREFIXES = 27


def _selection(prefixes):
    if type(prefixes) is not tuple or not 1 <= len(prefixes) <= MAX_PREFIXES:
        raise ValueError("one to 27 prefixes in a tuple required")
    if any(type(p) is not str or not PREFIX.fullmatch(p) for p in prefixes):
        raise ValueError("invalid projection prefix")
    if len(set(prefixes)) != len(prefixes):
        raise ValueError("duplicate projection prefix")
    return tuple(sorted(prefixes))


def analyze_projection(wire: bytes, *, context: SnapshotContext, prefixes: tuple,
                       backend: str) -> dict:
    """Exact selected aggregates from the entire validated snapshot.

    No implicit ancestors, descendants, raw events, or global work counters.
    Unscoped queries retain explicit unknown/unscoped coverage semantics.
    A caller must separately authorize the selected scope and disclosures.
    """
    api._inputs(wire, context, backend)
    selected = _selection(prefixes)
    if backend == "python":
        mesh = build_mesh(wire, context=context)
        return dict(schema=SCHEMA, snapshot_digest=mesh.snapshot_digest,
                    requested_prefixes=list(selected),
                    prefixes={p:api._prefix_row(mesh.query(p)) for p in selected},
                    projection_complete=False, authority_granted=False,
                    evidence_verified=False, real_funds=False)
    call = api._native("analyze_projection", "PROJECTION_API_VERSION", API_VERSION)
    raw = call(wire, api._context_bytes(context), "\n".join(selected).encode("ascii"))
    result = api._native_result(raw)
    if (set(result) != {"schema","snapshot_digest","requested_prefixes","prefixes",
                        "projection_complete","authority_granted","evidence_verified","real_funds"}
            or result["schema"] != SCHEMA or result["projection_complete"] is not False
            or result["requested_prefixes"] != list(selected)
            or type(result["prefixes"]) is not dict or set(result["prefixes"]) != set(selected)):
        raise RuntimeError("incompatible projection report")
    return result
