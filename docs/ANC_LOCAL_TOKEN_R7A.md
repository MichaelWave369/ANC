# ANCHOR R7a — local token evidence and reconciliation

Offline precursor to Fuji integration. Uses the existing in-process
PyEVM test chain only. No public RPC, funds, wallet, authorization, live
MPay, Avalanche compatibility or production token. The minimal Solidity
fixtures are not intended for deployment outside tests.

## Build and reproduce

Install Python requirements-r6.txt. With Node/npm, install a pinned local
compiler (e.g. npm install --prefix build/anchor-compiler --no-save
--ignore-scripts solc@0.8.30). Compile fixtures:

    build/anchor-compiler/node_modules/.bin/solcjs --bin --abi tests/fixtures/anchor_r7_token.sol -o build/anchor-r7
    python -m unittest -v tests.test_local_token_r7

On Windows invoke solcjs.cmd. ANCHOR_R7_FIXTURES optionally points to the
compiler output. CI builds the same source using solc 0.8.30. No downloaded
bytecode or remote contracts.

## Strict supported subset

A trusted local caller independently pins chain ID, genesis hash, token
address and runtime hash, payer, payee, exact positive atomic amount, fee
and confirmation constraints. Only successful direct transfer(address,uint256)
with zero native value, exact calldata, one canonical transaction in the
block, exactly one matching Transfer log and exact historical payer/payee
balanceOf deltas is accepted. Runtime code hash is checked at both adjacent
heights, and both parties must be no-code accounts. Rechecks canonical block.
The fake event-only fixture is explicitly rejected even with correct code pin.
These checks trust the local backend and independently reviewed token
behavior; a malicious contract can lie about balances. Runtime pin alone
does not establish semantics, especially with proxies or mutable storage.
No transferFrom, batched, delegated, proxy, fee-on-transfer or rebasing
tokens; no general ERC-20 compatibility claim.

SettlementJournal independently invokes the local verifier (no fabricated
receipt object accepted). It binds a caller-provided obligation digest to
the exact serialized intent and reserves one transaction per chain/genesis
identity across obligations using SQLite uniqueness. Same binding is
idempotent; different transaction or intent is rejected. A changed canonical
block or failed re-verification on recheck moves the observation to sticky
needs_review. No release, automated replacement, payment or balance credit.
Storage/backend exceptions propagate; callers must treat failures as
unavailable evidence. A review status is not evidence of fraud. Observations
can become stale after any read; no atomic chain/database snapshot or finality.
No distributed reconciliation, database tamper defense, or production
payment replay protection. Obligation digests are fixture identifiers,
not independently verified R1 proposals or MPay quotes.

## Gate before R7b

Confirm MPay protocol version and obtain redacted signed quote/settlement
vectors from Gabriel. Design an independently approved Fuji-only provider,
allowlisted deployment and token semantics, chain-specific finality and
reconciliation, and operator authorization. Do not reuse local fixture keys
or transfer real assets. R7a does not contact Fuji and is tested separately
from R5. Existing ANC and Agentora components unchanged.
