# Operation ANCHOR R6 — isolated local EVM receipt evidence

This milestone executes real EVM state transitions on an in-process PyEVM
test backend with valueless prefunded accounts. It is **not Avalanche**,
MPay, a live payment integration, a wallet or a new token. No RPC URLs,
network connections or real funds. The test suite itself sends fixture
transactions; the production-shaped verifier only reads state.

Dependency: [Web3.py EthereumTesterProvider](https://web3py.readthedocs.io/en/v7.15.0/providers.html)
with tester extras. Run from ANC root:

    python -m pip install -r requirements-r6.txt
    python -m unittest -v tests.test_local_receipt_r6

The verifier accepts only EthereumTester with PyEVMBackend and checks the
tester chain ID 131277322940537 and independently supplied genesis hash.
Both are local fixture identifiers, not proof of globally unique chain
identity. NativeIntent pins payer, payee, positive integer wei amount,
maximum gas fee and minimum confirmations. Only successful ordinary
native-value transfers with no calldata, logs, deployed contract or code
at sender/recipient before and after the transaction and exactly 21000 gas
are supported. It verifies tx and receipt hashes, canonical block
membership, exact parties and amount, fee and confirmation depth, then
rechecks the block hash. Missing/reverted transactions are rejected.
No token contract field is applicable: ERC-20 is deliberately out of scope.
The verifier trusts the local backend, not independent consensus proofs.

The nine tests exercise actual balance change, fee and depth, substituted
intents, missing hashes, snapshot rollback, calldata, reverting contracts,
read-only rechecks and remote-provider rejection. All output is explicitly
non-authoritative and valueless. The local chain may be reverted; observed
confirmations are not finality. Re-reading a receipt is allowed and is not
payment idempotency. No persistent reconciliation, signer, approval,
cross-chain trust, key custody, remote RPC or public testnet usage. R5
synthetic operator integration remains unchanged.

Before R7, obtain versioned MPay quote/signature vectors from its maintainer
and independently design ERC-20 verification (allowlisted contract,
canonical Transfer log, sender/recipient/amount, exact event indexing,
contract behavior and replay-safe settlement reconciliation), separate
authorization, and testnet-only endpoint/chain restrictions. Do not infer
Avalanche settlement compatibility from local PyEVM tests.
