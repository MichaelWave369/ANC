# ANCHOR Rust Native R4a / Economic Mesh P4a: observed junctions

Additive, dependency-free graph kernel; not an integration of the AlterMath
runtime, a validated fraud model or an authorization system. R3b lock
pinning is included in this change as a separate prerequisite.

Revalidates typed P2 reports using Mesh::build; all scoped leaves become
vertices (including unknown coverage). Observed payer->payee pairs become
directed junctions with multiplicity, exact known amount sums, unknown
amount counts and sorted occurrence times. Delivery status does not
establish actual transfer; all reports included. No inferred missing edge
or complete economic graph. No storage or network access.

Structure reports weak/strong component sizes, reciprocal dyads and count
of vertices belonging to directed cycles (SCC size >1; self loops forbidden
by P2). SCC computation uses forward/backward reachability per unassigned
component, worst-case O(V*(V+E)) graph traversals plus ordered-container
cost; bounded by P2 scope, not a performance claim. Relabeling preserves
these scalar descriptors. Equal counts and degrees do not imply identical
structures. A six-vertex directed ring and two directed triangles both have
six edges and equal fixture value but different component sizes. Neither
structure alone proves intent.

For an explicitly supplied oriented triple, find earliest ab time then
earliest bc strictly after ab then earliest ca strictly after bc using
sorted event times. This greedy existence test is valid for the specified
order because earlier choices cannot eliminate a later witness. Equal
timestamps do not prove order. Not exhaustive triangle enumeration,
cross-window continuity, payment trace or proof of causality. Unknown
coverage/partial data mean absence of an observed witness is not evidence
of absence in the economy.

Run cargo +1.85.0 test --workspace --locked --offline. Existing native
foundation CI tests all workspace members on Windows/Linux. Tests include
degree/count matched graphs, relabeling, reverse temporal order, same-time
negative control, unknown reports and reciprocal dyads. Next R4b/P4b:
independent Python graph oracle, broader held-out graph families, actual
P2 wire-to-graph adapter and explicit comparison to conventional graph
analysis. No claims of AlterMath superiority or external interoperability.
