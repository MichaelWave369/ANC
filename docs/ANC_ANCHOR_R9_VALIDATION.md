# ANCHOR R9 — reproducible validation and release gates

Status: maintainer-side automated validation of experimental components,
**not an independent security audit or production approval**. The original
nine implementation milestones do not establish live interoperability.
No real funds, keys for real accounts, registry writes, or network queries
are needed for the test suite.

## Reproduce

Use Python 3.12/3.13 and a sibling Agentora checkout pinned to
13b6ad71e57771ae38c6cf8d519ce55a43d51440 (R5 merge).
From ANC root:

    python -m pip install -r requirements-r4.txt
    PYTHONPATH=.:../Agentora/server python -P -m unittest discover -s validation -p test_anchor_r9.py -v
    PYTHONPATH=.:../Agentora/server python -P -m unittest discover -s ../Agentora/tests -p test_anchor_operator_r5.py -v
    python -m validation.anchor_trace_r9

On Windows PowerShell set $env:PYTHONPATH to '.;../Agentora/server'
and run each python command separately. -P avoids root module shadowing.
The workflow checks import origins and produces commit IDs, a trace JSON
report, and a dependency inventory for each Python version. The inventory
is not a vulnerability scan or a locked dependency graph. Separate existing
workflows cover R1–R8, including local Solidity fixtures and PyEVM.
The R9 workflow does not replace them.

## Evidence scope

| Component | Supported experimental evidence | Boundary |
| --- | --- | --- |
| R1/R4 | Exact proposal binding, Ed25519, local replay journal | No identity truth, operator consent or signing permission |
| R2/R8 | Strict selected MPay/x402 shape and ERC-8004 references | No external signature/identity or protocol conformance proof |
| R3/R9 | Synthetic balance conservation and heuristic trade-offs | No real-world fraud detection accuracy |
| R5 | Local trusted operator decisions and atomic reservations | No authenticated operator interface or actual transfers |
| R6/R7a | In-process EVM and narrow token delivery observations | No generic token, proxy or public-chain proof |
| R7b | Mocked Fuji read-only transport and receipt observations | No live smoke test, token settlement or finality proof |

Cross-repository tests consume actual R1/R4 code and pinned Agentora R5
code, not a recreated mock operator. They exercise clean approval, reopen,
duplicate completion, forged or substituted evidence, risk flags, expiry,
nonce reuse across obligations, cancellation, external requirements rejection
and private evidence boundaries. Fuji responses remain mocked.

## Constructed stress traces

Three fixed seeds (369, 693, 936), nine isolated cohorts each, 25 requests
per cohort. 675 requests per experimental arm, 1350 total across both
arms. Each cohort contains direct and reciprocal honest exchanges, equal,
variable and circular collusion patterns, hard-control violations and an
identical replay. Labels are annotations, not screen inputs. R3's unchanged
heuristic flags the third and fourth equal reciprocal transfers in both
honest and collusive cases; variable/circular patterns evade it. Expected
per seed: baseline 108 collusive settled; heuristic 90 collusive settled,
18 collusive reviewed and 18 honest reviewed. These are constructed
outcomes, not empirical performance estimates, no learned model or held-out
real dataset. The 12-face coherence model is not evaluated by this heuristic.
Tests require conservation and no mutation for rejected/reviewed requests,
including replay. JSON contains actual execution counts only when run.

## Independent review checklist (unresolved)

- R1/R4: review canonicalization across languages, trusted clock, issuer
  provisioning, revocation freshness, bounded replay retention, durable
  reconciliation, crash/rollback and distributed trust. R4 signatures
  do not establish that the evaluated text accurately describes the action.
- R5: authenticated operator identity, consent binding and independent
  signer policy before exposure to any runtime or API. Expired reservations
  require manual cancellation in the prototype.
- R6/R7: trusted token semantics, independent provider trust, canonicality
  and finality rules, multi-transaction blocks, reconciliation across
  processes and chain reorgs. A local journal is not payment idempotency
  for a remote signer. Fuji observer accepts only reported inclusion.
- R2/R8: obtain pinned upstream specifications and positive/negative
  protocol vectors; do not mistake canonical ANC digests for EIP-712 or
  ERC-8004 feedback hashes. Review sensitive data and correlation leakage.
- Dependency review: optional cryptography/Web3/PyEVM/compiler dependencies,
  transitive pins and hashes, licensing, supply-chain vulnerability review,
  reproducible compiler build. Current version ranges are not a lockfile.
- Perform review by someone independent of implementation, record findings
  and exact commits, fix high-risk findings and rerun checks. No audit
  has been commissioned or completed by this milestone.

## Collaboration handoff

See [MPay collaboration notes](ANCHOR_COLLABORATION.md). No deployment or
permission to spend is implied. Keep live network access opt-in, keep
real funds out of experiments, and never claim interoperability before
maintainer-confirmed evidence and appropriate review.
