# ANCHOR R7b — Fuji read-only observation readiness

Experimental network boundary. No wallet, signer, transaction construction,
broadcast, token verification, MPay interoperability or payment authority.
This milestone implements a client; CI uses synthetic RPC responses and
mocked transport. A live Fuji connection has not been verified by CI.

Official network reference:
https://build.avax.network/docs/primary-network
Fuji C-Chain ID 43113, HTTPS endpoint
https://api.avax-test.network/ext/bc/C/rpc. Mainnet is not supported.

## Usage

No dependencies beyond Python standard library. Explicitly opt in and
independently provision a known Fuji genesis block hash obtained from
trusted chain configuration or independently validated sources; do NOT
learn the pin from the same untrusted RPC response. No pin is bundled or
invented.

    from anc.integrations.fuji_observer_r7 import FujiObserver
    observer = FujiObserver(expected_genesis=trusted_genesis, enabled=True)
    observer.check_identity()  # sends read-only RPC
    observation = observer.observe(public_test_tx_hash)

The public RPC operator can see queries, including transaction hashes.
Do not pass private proposal metadata, addresses, credentials, or sensitive
transaction references. The code uses a fixed TLS host and path with
certificate validation, no redirects, proxies or user-supplied endpoint;
eight-second socket timeout (not a total wall-clock deadline), bounded
request and response sizes, strict JSON-RPC response parsing and a read
method allowlist. It does not implement independent network consensus
verification, endpoint quorum, certificate pinning or DNS trust validation.

The observer checks chain ID and genesis before and after reading the
receipt, success status, exact transaction hash, block number/hash and
transaction membership, and observed confirmation depth. It rereads the
block hash. Provider reports may be stale or false; matching chain ID and
genesis do not authenticate state. Depth is not a finality proof. An
observation is not payment delivery evidence, cannot authorize anything,
and must not be used to credit balances or mark a payment settled.

## Tests

    python -m unittest -v tests.test_fuji_observer_r7

Tests mock all requests, exercise explicit opt-in, mainnet/genesis mismatch,
missing or malformed receipts, duplicate membership, inconsistent blocks,
depth/reorg, fixed TLS destination, rejected write methods, redirects,
compression, malformed/oversized JSON, and socket failures. No public
network requests in this test suite.

## Remaining R7 gates

Independently verify the genesis pin and perform a documented read-only
live smoke test using a public test transaction. Obtain Gabriel's
maintainer-confirmed MPay protocol version, deployment information and
redacted signed quote and receipt vectors. Review exact token/channel
semantics, trust roots, provider/finality policy, and replay-safe
reconciliation before any supported settlement claim. R7a's one-tx/block
local test subset cannot be reused as a general Fuji token verifier.
Do not promote readiness to live payment integration or transfer funds.
