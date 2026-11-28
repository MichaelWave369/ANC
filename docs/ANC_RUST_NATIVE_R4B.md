# ANCHOR Rust Native R4b / Phi Economic Mesh P4b

Experimental offline relational conformance. No runtime integration with
AlterMath, identity, payment authority, or inference of intent. The existing
R3b wire CLI output is unchanged. A validated Observation retains private
typed context/coverage/events, and an explicit relational() call rebuilds
the graph via R4a validation. This adds memory and repeated validation
cost; no efficiency claim. The digest remains that of the input snapshot,
not a signed statement about the graph. No external dependencies added;
the isolated wire lock gains only the local anc-relational package.

The fixture CLI reads raw P2 bytes and independent context, computes
canonical digest, graph structure, sorted directed junctions with exact
known sums and unknown counts, times and at most 27 explicitly requested
oriented temporal witnesses. This is local synthetic data: never expose
raw relationship records by default in a service or publish them.
Missing edges/witnesses do not prove absence in an incomplete economy.

Python oracle uses disjoint-set union for weak components, bitset
Warshall transitive closure for SCCs, and exhaustive triple products for
bounded temporal queries, not native greedy search or reachability
algorithm. Compare complete output including digest, metadata and flags.
Seven graph families, three fixed relabelings per family, two time-order
controls, three sparse P3 seeds and full 729-leaf/4096-event max-uint256
fixture: 34 accepted comparisons per platform, plus two rejections.
Relabeling invariance applies to graph metrics and mapped witness times,
not raw digest or hierarchical grouping. These are constructed controls,
not held-out economic fraud evidence, runtime or memory benchmarks.

Run:

    cargo +1.85.0 fetch --locked --manifest-path crates/anc-evidence-wire/Cargo.toml
    cargo +1.85.0 build --locked --offline --manifest-path crates/anc-evidence-wire/Cargo.toml --example relational_conformance
    python -m validation.rust_relational_r4b --binary crates/anc-evidence-wire/target/debug/examples/relational_conformance

Append .exe on Windows. CI uploads report and commit. Existing R3a/R3b
and root native tests remain independent. External protocol validation,
dependency audit and independent review still required. Next: R5/P5
selective Keyhole observation at matched budgets, with conventional graph
baselines and explicit abstention, missingness and held-out tests.
