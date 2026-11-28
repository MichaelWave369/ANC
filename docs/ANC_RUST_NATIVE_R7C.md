# ANCHOR Rust Native R7c — explicit application backend

R7b merged at 901a4b4fac133dc7d37f3ca553baa30b9480a5bc; 27 CI
workflows successful. Add a read-only application interface without
changing existing ANC integrations or the pinned native wheel.

    from anc.integrations.economic_backend_r7c import analyze_snapshot, analyze_relations
    mesh = analyze_snapshot(wire, context=context, backend="rust")
    graph = analyze_relations(wire, context=context, triples=(), backend="python")

Select python or rust explicitly. No default/auto mode, no silent fallback.
Python never imports the optional extension. Rust requires an installed
compatible native built-in function and API version; missing/incompatible
extension raises NativeUnavailable; validation and execution errors
propagate. Native extension installation and provenance are trusted local
environment responsibilities, not attested by this API. Exact bytes,
independent typed SnapshotContext and bounded distinct scoped triple
tuples are checked before backend dispatch. Returns existing mesh/R4b
report dictionaries, including exact decimal strings and false authority,
evidence_verified and real_funds flags. Caller retains selected backend
metadata. Python graph uses reachability and bisect-based temporal
witnesses; tests compare to existing independent union-find/closure/
exhaustive oracle. Same supported report semantics, not full lexical
acceptance equivalence: existing native stricter negative-zero and
bounded parser profiles remain documented; no normalize-and-retry.

Seven application unit tests run before installing extension and again
after installation, nine paired snapshot+graph fixtures (three seeds
and three scales), three extra relational families and twelve malformed
snapshot checks. Six Windows/Linux CPython 3.11–3.13 wheel jobs.
No new dependencies. Reference-only invocation:
    python -m validation.rust_backend_r7c --reference-only
With installed R7b wheel:
    python -m validation.rust_backend_r7c

Non-gating end-to-end snapshot timing: three scales, six samples per
backend after one warmup, alternating order. Full application report
including JSON decoding where applicable. Not a memory benchmark,
statistical performance guarantee or equivalent machine comparison.
Timing varies across machines; do not expect identical timing artifacts.
No production speedup claim. No change to existing callers, default
behavior, payment policy, evidence acceptance or replay. Independent
security review and representative application benchmarks outstanding.
R8: bounded read-only WebAssembly binding using existing report engine.
