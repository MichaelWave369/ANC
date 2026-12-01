# ANC — Current research architecture

This document describes present code boundaries. It replaces the
earlier architecture proposal, preserved at the historical Git snapshot
linked in [project history](PROJECT_HISTORY.md).

## Risk advisory

- [Core models](../anc/core/models.py) define signals, twelve named
  score channels (including four placeholder names), posture and actions.
- [Scoring](../anc/core/scoring.py) uses bounded deterministic weights,
  mean, variance and ring adjacency. These are research heuristics,
  not a validated geometric model or measured security guarantee.
- [Detectors](../anc/detectors) match selected patterns in input,
  runtime, memory and output observations. They do not infer intent.
- [PhiShield R1](ANC_PHISHIELD_R1_CONTRACT.md) specifies a bounded,
  request-bound advisory. Independent host policy determines authority.
  In-process guard interpretations are not native OS enforcement.

## Computational and economic evidence

[Integration adapters](../anc/integrations) contain bounded synthetic
economic observation contracts, explicit unknown coverage, projection,
signed evidence and local receipt/protocol experiments. The
[native convergence report](ANC_RUST_NATIVE_R9D.md) describes pinned
Python, Rust and WebAssembly research. No real-funds authority or
production settlement integration follows from these reports.

## Context-selection research

[HARBOR](ANC_HARBOR_SEMANTIC_R9.md) documents historical experiments.
[Controlled convergence](ANC_HARBOR_CONTROLLED_CONVERGENCE.md) is a
proposed protocol, not a completed study. The local pilot runner
is opt-in and fake-backend CI does not prove real model execution.
External graph provenance, same-revision comparison, actual context
capacity, quality scoring and joint publication require verification.

## Invariants

- Source revision and evidence identities are explicit.
- No silent backend or context fallback.
- Missing evidence is not evidence of absence.
- An advisory never grants execution, payment or merge authority.
- Historical artifacts and benchmark source pins are preserved;
  comparisons on a new tree require a new baseline.
