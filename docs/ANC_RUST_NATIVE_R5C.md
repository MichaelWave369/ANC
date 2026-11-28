# ANCHOR Rust Native R5c — continuity-aware selection

R5a and R5b did not establish superiority of the original frontier
heuristic. R5b reported 67/129/173 fixed, 64/127/191 coverage and
59/124/178 frontier recovered relationships across budgets 3/6/9.
Preserve their experiments unchanged.

## Hypothesis and fixed protocol

Prior agreement among *distinct returned directed edges* may provide a
useful cue for switching between exploration and prior coverage. This
is not an estimate of true graph persistence: selection and disclosure
are biased, missing edges are unknown, and reports are unverified.
Fewer than three distinct edges => insufficient; otherwise at least
half matching prior => high agreement, else low. Empty/unavailable
replies and repeated disclosures do not create negative evidence or
increase distinct sample size.

Add two strategies using existing partial-selector state and budgets:
alternating (explore on even attempt index, otherwise coverage), and
continuity (explore every third attempt starting at zero, or whenever
agreement is insufficient/low; otherwise uncovered-prior coverage).
Exploration selects the first unattempted pocket in the supplied
random permutation, not a target-aware choice. Fixed/Random/Degree/
Coverage/Frontier behavior is unchanged. Tie ordering mapped in
relabeling controls. Thresholds deliberately simple, fixed before
running this new suite; no tuning or guarantee of superiority.

Nine new fixed seeds, four graph regimes (persistent 75% retained,
mixed 50%, independent drift, community), two missingness conditions,
three budgets and seven strategies. 1512 primary runs and 1512 paired
relabel controls = 3024 comparisons per platform. Paired controls
are not independent replicates. Same R5b query/record limits and
partial response model. Hidden target only in trusted local harness.
Compare exact native decisions, agreement states, exploration modes,
disclosure counts and outcomes to Python. Summaries retain all losses
and primary results; evaluate per-regime recovery and actual costs.
No empirical holdout, calibration, real payments, authority, network
access, or external runtime integration.

## Run

    cargo +1.85.0 test --locked --offline -p anc-keyhole
    cargo +1.85.0 build --locked --offline -p anc-keyhole --example continuity_lab
    python -m validation.rust_keyhole_r5c --binary target/debug/examples/continuity_lab

Two additional native tests exercise evidence scarcity, repeated
reports, threshold boundary, forced exploration, high-to-low switching
and unavailable observations. Windows/Linux CI uploads report and
commit. No dependency changes. The original R5a/R5b experiment files
remain unchanged; the shared selector gains additive enum variants.
No claim of operational privacy or efficiency. Next: evaluate these
results before pursuing a real observation adapter. Native signed
evidence verification remains a separate milestone.
