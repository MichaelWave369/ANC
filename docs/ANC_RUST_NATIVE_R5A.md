# ANCHOR Rust Native R5a / Economic Mesh P5a — selective observation

Experimental, dependency-free native selector over existing bounded Leaf
addresses. Not a wire service, production sensor, fraud model or permission
system. No changes to ANC scoring, payment policy or adjacent repositories.

## Frozen experiment

18 scoped pockets, 36 distinct directed prior edges and 36 hidden target
edges, three unavailable pockets. Three graph regimes: persistent (27
prior edges retained, 9 replaced), independently sampled rewired, and
six-position shifted prior. Three seeds 369/693/936, budgets 3/6/9, four
strategies: fixed address order, seeded random permutation, static
observed degree, adaptive Keyhole. 108 runs per platform. No training or
threshold fitting. These are fixed synthetic evaluation fixtures, not
independent empirical holdouts. The Keyhole heuristic counts unresolved
prior incident edges plus recovered target incident edges as a frontier
cue. It may be worse than simpler baselines, especially under drift.
Ties use smallest address; not invariant to arbitrary relabeling.
The experiment does not equate graph structure with malicious intent.

Selector receives only prior graph, scope, budget, strategy and supplied
random permutation. The trusted local harness alone has target graph and
unavailable mask. It returns all target incident edges for available
requests, or unavailable. The selector cannot access the target directly.
One outstanding request; budget charged on issue, unavailable counts,
no duplicate requests. Reject out-of-scope/nonincident/duplicate response
edges atomically; rejected response leaves request outstanding and charged.
Deduplicate edges disclosed by both endpoints. An available fixture
response is incident-complete in this simulation only; the real P2 model
does not claim completeness. No inference from missing reports about
actual economic activity. No real source, payment or identity.

Equal cost means equal attempted pockets, not equal bytes, latency,
privacy exposure or compute; high degree responses reveal more data.
All methods receive the same prior and availability fixture. Report
per-run picks, recovery counts, available attempts and repeated disclosure,
plus family/budget/strategy sums. All results including losses retained.
Edge recovery is retrospective synthetic coverage, not calibrated risk,
predictive accuracy or an economic advantage. No claims of generalization.

The independent Python reference replays every decision with set-based
scores and checks all 108 native traces, not just totals. Six native tests
cover budget, pending state, malformed response, duplicates, adaptivity,
unavailable behavior and invalid scope. CI Windows/Linux, Rust 1.85.0,
no new external dependencies. Existing root tests remain offline.

    cargo +1.85.0 test --locked --offline -p anc-keyhole
    cargo +1.85.0 build --locked --offline -p anc-keyhole --example keyhole_lab
    python -m validation.rust_keyhole_r5a --binary target/debug/examples/keyhole_lab

Next R5b/P5b: independently predeclared graph families, relabeling and
missingness perturbations, explicit response-size/privacy budgets and
partial incident evidence; compare against conventional adaptive maximum
coverage, not merely static degree. Introduce validated P2 wire-to-Keyhole
adapter only with independent scope and permission boundaries. AlterMath
and NBGPocketMesh runtime integration remains outstanding.
