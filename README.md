# ANC | Anchor

**Local-first risk evidence, governed computational interfaces and reproducible context research.**

A PHI369 Labs research and integration project.

ANC detects selected risk patterns, produces bounded advisory evidence and
provides experimental interfaces for independently authorized computation.
Its economic research concerns inspectable observations, reconciliation and
protocol conformance, not a native currency or a speculative investment.
Its semantic research concerns measurable context selection and engineering
answer quality, not a claim that smaller inputs are necessarily sufficient.

> **Status:** Research software. Not an audited security product, a deployed
> cryptocurrency, a settlement service, a wallet, an identity provider or an
> authority-granting runtime.

## Implemented research surfaces

| Surface | Implementation | Boundary |
| --- | --- | --- |
| Risk signals | Deterministic detectors for selected input, runtime, memory and output patterns | A pattern match is evidence for review, not proof of malicious intent |
| Advisory state | Named risk channels, bounded scores, posture and action recommendations | Heuristic scores are not identity, permissions or empirical security assurance |
| PhiShield / PhiKernel adapters | Request-bound advisory contracts and in-process guard interpretations | No sandbox launch, kernel enforcement or implicit capability grants |
| Economic observations | Bounded pocket observations, explicit unknown coverage, signed evidence and replay research | Synthetic/local research; no custody, funds or payment authority |
| Native computation | Rust, Python reference/native paths and WebAssembly workers | Explicit backend selection; report parity is not security certification |
| Keyhole / HARBOR | Bounded context selection, reference tokenization, source-bound graph adapters and pilot infrastructure | Historical graph provenance, model quality and live interoperability remain separate verification gates |

Source entry points: [core](anc/core) · [detectors](anc/detectors) ·
[integrations](anc/integrations) · [Rust crates](crates) ·
[validation](validation).

## Current research

### ANCHOR — governed economic evidence

[Validation and release gates](docs/ANC_ANCHOR_R9_VALIDATION.md) ·
[Native convergence](docs/ANC_RUST_NATIVE_R9D.md) ·
[Protocol collaboration notes](docs/ANCHOR_COLLABORATION.md)

Research covers economic proposal binding, signed advisories, synthetic
ledgers, restricted receipt observation, offline protocol adapters and
explicit authorization boundaries. No native ANC currency, real-funds
settlement or custody. External protocol conformance and independent
review remain outstanding.

### HARBOR — controlled semantic convergence

[Historical evidence and handoff](docs/ANC_HARBOR_SEMANTIC_R9.md) ·
[Proposed controlled comparison](docs/ANC_HARBOR_CONTROLLED_CONVERGENCE.md) ·
[Local pilot runner](docs/ANC_HARBOR_CONTROLLED_P2D.md)

The research compares lexical and graph-guided selection with bounded
context retrieval. Historical results are pinned to their original
source revisions; they are not measurements of the current tree.
The proposed joint study with MuseHub is not jointly frozen.
Local syntax fixtures are not MuseHub scanner results; fake-backend
tests are not real inference or human quality evaluation. A new,
reviewed source baseline is required before any study intended to
represent the cleaned current tree.

## Authority boundaries

    request + independently supplied identity, authority and consent
                         |
                   ANC risk evidence
                         |
                 policy / operator review
                         |
           independently authorized host action

ANC never grants authority. A digest is not identity or truth. A
recommendation is not permission. Unknown or unavailable evidence
must remain explicit. Offline operation requires no token or cloud
account.

## Try the code

Python 3.11+ from a repository checkout:

```bash
python -m unittest -v tests.test_phishield_contract
python -m unittest -v tests.test_economic_contract
python -m unittest -v validation.test_anchor_coherence_p2
```

Other tests use pytest or optional native/cryptographic dependencies;
see the corresponding [CI workflows](.github/workflows). Local model
experiments require separate operator opt-in and actual runtime
qualification. No model is downloaded or invoked by the normal
advisory example.

```python
from anc.integrations.phikernel_soc_adapter import guard_input_text
from anc.integrations.phishield_contract import make_anc_advisory

assessment = guard_input_text(
    "Summarize the current service state",
    source_ref="local-example",
)
advisory = make_anc_advisory(
    assessment, request_id="example-369", scope="pre_service",
)
print(advisory.to_payload())
```

## Evidence policy

- Report exact source pins, configuration, tests, raw evidence commitments
  and limitations.
- Distinguish local tests, simulations, proposed interfaces, independently
  verified results and actual deployment.
- Do not infer fraud detection efficacy, authenticated identity, native
  security enforcement, quality equivalence or production readiness from
  a passing research fixture.
- Keep full regression requirements. No automatic merge, authorization,
  deployment or publication based on an advisory.

See [current architecture](docs/anc_v1_architecture.md),
[project history](docs/PROJECT_HISTORY.md) and
[license history and rights review](LICENSE_HISTORY.md).

## License

Original software is offered under the [MIT License](LICENSE) to the
extent the rights holders can grant those permissions. Prior releases
retain their historical grants. Historical attribution and unresolved
rights questions are recorded separately in [LICENSE_HISTORY.md].
The active-tree cleanup is not a retroactive change to prior releases
or a declaration that all historical rights are cleared.

**PHI369 Labs · People Above Profit · Ledger Above Ego**
