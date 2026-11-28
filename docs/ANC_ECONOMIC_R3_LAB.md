# Operation ANCHOR R3 — synthetic economic lab

An offline, deterministic comparison between conventional hard transaction
controls and the same controls plus a simple reciprocal-payment heuristic.
This is a research harness, not a production ledger, real currency, or a
demonstration that ANC's coherence model detects fraud.

Run:

    python -m anc.integrations.economic_lab
    python -m unittest -v tests.test_economic_lab

## Design

Each arm receives the same 14 labeled intents and starts with five agents
holding 100 synthetic integer units each. Scenario labels are not provided to
the screen. Both arms enforce positive exact integer amounts, known parties,
fixture authorization and delivery, available balance and unique settled
intent IDs. SQLite BEGIN IMMEDIATE serializes concurrent writers; debit,
credit and receipt are one transaction. Identical settled intent replays
return duplicate, changed payload with same ID is denied. Unsettled and
reviewed IDs are not consumed. Balances are conserved. An injected exception
before credit exercises rollback; reopening the database exercises persistence.
No actual signature, identity, delivery, budget mandate, or external payment
verification is implemented. This is not a crash/power-loss durability claim.

The experimental arm additionally reviews exact-value reciprocal payments
when a reverse receipt exists and at least two matching receipts exist
across both directions. Reviewed intents do not change balances or receipts.
The heuristic is **not** the ANC 12-face model and does not establish guilt.
No label, scoring threshold tuning or trained model is used. No real funds.

## Expected fixed-trace outcomes (asserted in tests)

| Outcome | Baseline | Heuristic |
| --- | ---: | ---: |
| Honest settled | 4 | 3 |
| Honest reviewed | 0 | 1 |
| Labeled collusive settled | 5 | 3 |
| Labeled collusive reviewed | 0 | 2 |
| Unauthorized/undelivered/overspend/substitution denied | 4 | 4 |
| Duplicate replay | 1 | 1 |
| Total settled receipts | 9 | 6 |

The deliberate honest reciprocal case demonstrates a false positive; a
different-value collusion case demonstrates evasion. Neither arm proves
delivery beyond fixture flags. This tiny constructed trace is not a
representative benchmark; review is not detection accuracy or avoided loss.
These are expected fixture results, not measured real-world performance.

## Next experimental steps

Add seeded traces with held-out scenarios, variable-value/circular collusion,
honest recurring exchanges, and compare precision, recall, review workload,
throughput, and conservation. Integrate R1 detector evidence as a separate
experimental arm rather than naming the toy heuristic an ANC score. R4 must
independently address authenticated evidence, replay binding and key lifecycle.
MPay compatibility still requires maintainer-provided versioned test vectors.
