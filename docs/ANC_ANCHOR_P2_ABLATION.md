# ANCHOR Phase II P1 — coherence scoring ablation

Phase I established experimental plumbing, not a production payment service.
R9 passed maintainer-side checks; external MPay vectors, live Fuji validation
and independent security review are still unresolved. P1 does not change any
payment, detector, policy or scoring implementation.

## Question and design

Does the current ANC security scoring add useful discrimination beyond
simpler summaries of the same observations? The present implementation uses
12 named faces (including placeholder faces 09–12), arranged in a ring for
edge flow. It is not a verified geometric dodecahedron or a validated
economic trust model. We do not invent mappings from economic traits to
faces and call them empirical measurements.

Three fixed seeds (369, 693, 936), nine groups each, seven observations
per group: 189 total rows. Synthetic face inputs and anchor values are
constructed; no actual agent telemetry or personal data. Actual
guard_input_text calls the repository detector and compute_security_state.
Scenario truth is never passed to the assessor. Each group deliberately
contains opposite-label pairs with identical input: legitimate disruption
and harmful disruption, malicious injection and benign quoted injection,
ordinary exchange and hidden collusion. The same injection string models
the case of a quotation without externally available context; the detector
cannot see the distinction. The labels describe hypothetical intent and
are not facts inferred from the input.

Four scalar rankers (higher = higher review priority):
- any actual detector signal (binary)
- 1 minus minimum post-signal face score
- 1 minus mean post-signal face score
- 1 minus actual ANC recovery vertex score

Also report unchanged ANC posture/action review and signal-review counts
by scenario. Pairwise rank AUC is calculated per seed with half credit for
ties; no fitting or threshold optimization. The rows are correlated,
deliberately matched and constructed, so AUC is descriptive only, not
generalization, predictive performance or a claim of fraud detection.
The recovery score includes anchor, contamination and edge flow; comparison
is not a pure topology-only ablation. Separate ring-permutation control
holds the same face multiset and anchor fixed, changes only adjacency,
and demonstrates that edge flow/recovery are sensitive to face ordering.
This does not establish that the ordering is economically meaningful.

Strict finite [0,1] validation at the experiment boundary prevents malformed
feature values from contaminating the comparison; existing core unchanged.
No risk score authorizes spending, determines reputation, or publishes data.

## Reproduce

    python -m unittest -v validation.test_anchor_coherence_p2
    python -m validation.anchor_coherence_p2

CI uses Python 3.11–3.13 and uploads the deterministic JSON report. No
optional dependencies needed. Compare exact report bytes across versions
with allowance for platform floating-point rounding. Tests assert matched
pairs remain indistinguishable, signal detection, expected topology
sensitivity, invalid-input rejection and AUC tie behavior. No assertion
requires ANC to outperform simpler methods.

## Next research gates

1. Define observable economic evidence and independent labels, including
   explicit missing/unknown observations and temporal provenance.
2. Build a preregistered held-out synthetic transaction graph generator;
   compare graph-aware baselines, feature ablations and calibrated review
   costs. Keep identical inputs and matched false-positive budgets.
3. Only after independent data and methodology review, evaluate a proposed
   economic 12-face mapping. Report failure cases, uncertainty and baseline
   comparisons; do not treat a risk score as identity or settlement proof.

This is a controlled negative/positive experiment, not a deployment gate
closure or a claim of independent security validation.
