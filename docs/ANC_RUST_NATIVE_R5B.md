# ANCHOR Rust Native R5b / Mesh P5b — partial disclosure

## R5a measured baseline

CI run 46163993693 artifacts 15270742256 (Ubuntu) and 15270673265
(Windows) both report 108 traces. Tested merge-preview commit
0cb3f9eec7460c4721872b3fb4cbc1d99ab71421 has tree
e24a358a9a7092f780e1576d231e816cdc00d80b matching PR #36 head.
Across nine synthetic scenarios per budget, degree vs Keyhole recovered
112 vs 97, 187 vs 184, and 241 vs 235 edges (324 targets each).
Keyhole did not beat static degree at any aggregate budget. Preserve
R5a unchanged. R5b is a follow-up synthetic experiment, not a retest
of the exact same policy or proof of economic fraud detection.

## Frozen protocol

18 pockets, 36 distinct directed target and prior edges, three new
fixed seeds (147,258,3690), persistent/drift/community families, partial
and severe missingness (3 or 6 unavailable pockets, plus precomputed
endpoint-specific partial reply lists). Each attempt is charged;
per reply cap 3 records, overall cap 2*query budget, query budgets
3/6/9. Duplicates across replies consume disclosure budget too.
Empty or unavailable responses do not prove absence; no retries,
one pending request, invalid responses leave it outstanding. The
response count cap is not byte, latency, or a formal privacy guarantee.
Stop at either cap. Equal maximum budgets, not necessarily identical
realized attempts or record counts; report both.

Five strategies: fixed address, random order, static prior degree,
adaptive uncovered-prior edge count (conventional greedy coverage),
and frontier heuristic (uncovered plus already observed incident edges).
The latter is a hypothesis, not a proven improvement; no tuning to these
fixtures. The selector sees only prior and revealed evidence. The local
harness alone retains target, unavailable mask and endpoint-specific
ordered potential disclosures. All methods share these fixtures.
No training; the new fixed seeds are synthetic evaluation cases, not
independent empirical holdouts.

Original and paired relabeling: 3*3*2*3*5*2 = 540 comparisons per
platform, including 270 primary runs. Map the prior, target, masks,
disclosure order and tie-order permutation together. Random/degree/
coverage/frontier must preserve mapped trace and outcome; fixed address
may change. Relabeling is a control, not independent replication.
Report all rows and primary summaries; no assertion of superior recovery.

Four native tests cover hard record caps, duplicate cost, unavailable
responses, malformed replies, pending binding, and zero budget.
Independent Python set-based oracle checks each trace. No new
dependencies, no changes to R5a, live integration or authority.
Run:
    cargo +1.85.0 test --locked --offline -p anc-keyhole
    cargo +1.85.0 build --locked --offline -p anc-keyhole --example partial_lab
    python -m validation.rust_keyhole_r5b --binary target/debug/examples/partial_lab

CI Windows/Linux uploads report and commit. Next: inspect negative
results, compare recovery per actual disclosure, then design a P2
observation adapter with independent grants, causal windows and
non-completeness semantics. R6 signed evidence verification remains
separate. No actual payment, identity or external integration.
