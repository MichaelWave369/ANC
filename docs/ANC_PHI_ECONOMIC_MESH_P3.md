# Phi Economic Mesh P3 — sparse recursive economic laboratory

Synthetic report aggregation only. No payments, settlement, balances, identity,
infinite storage, graph inference, or authority. P2 validates the input bytes
and independent scope at entry. No modifications to other repositories.

## Accounting model

The finite 3x3 hierarchy has 729 leaves and 820 possible prefixes including
root. Allocate only ancestors of scoped leaves. Each prefix tracks partial,
explicitly unknown, and unscoped leaves separately. No prefix is complete:
even a fully scoped address space has only partial reports.

For a prefix, a transfer report is internal if both endpoints are inside,
incoming if only the payee is inside, and outgoing if only the payer is
inside. Each report contributes exactly once per relevant prefix. Count
known and unknown amounts separately; sum known integer amounts exactly
using Python integers (aggregate sums may exceed uint256). Count delivery
reports in three separate categories. Never treat reported delivery as
verified, or missing amounts as zero. Known reported net is incoming known
sum minus outgoing known sum, not a balance or total net economic flow.
Counts/sums include all delivery categories and cannot establish settlement.

At each depth, incoming and outgoing counts match; known reported net
sums to zero; internal plus outgoing equals the root report count and
known amount sum, with analogous unknown amount count. Do not sum across
depths: the same event is intentionally represented at multiple levels.
These are accounting identities for the supplied reports, not monetary
conservation of real balances.

## Reproduce

    python -m unittest -v tests.test_economic_mesh_p3 tests.test_economic_pocket_p2
    python -m validation.economic_mesh_p3

The independent flat oracle scans records using prefix membership, with
no mesh ancestor/classification calls. Three fixed seeds (369, 693, 936)
each use 81 scoped leaves and 369 reports. Compare all 820 prefix queries
including unallocated ones. Additional tests use all 729 leaves, exact
large integer totals, unknowns, cross-boundary paths and invariants.

The report records allocated node count and deterministic work counts:
coverage ancestor visits (4 per scoped leaf); event prefix visits (at most
7 per report); flat oracle coverage row checks and three event scans per
query. Counts describe these implementations, not a fair runtime benchmark:
exclude parse/validation, allocations, sorting, membership checks, oracle
capacity enumeration and serialization. Flat scans could be indexed or
aggregated differently. No latency, memory or performance superiority claim.
CI uploads the report; test results must be confirmed at the exact commit.

Next P4: directed temporal graph and AlterMath junction controls; compare
against ordinary graph metrics and preserve causal cutoffs and missing data.
No runtime connection to PocketMesh/AlterMath yet. Phase I payment and
external security gates remain unchanged.
