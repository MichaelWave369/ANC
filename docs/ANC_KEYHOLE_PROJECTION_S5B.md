# S5b — admitted duplicate-work avoidance (isolated research)

S4 PhiOS PR #459 merged b85e3db7a2be3da10d9935f09cba98d557f13562, 3/3 PR workflows passed.
Run 46302837397 artifact 15327060324: nine exact report pairs,
27 denials, ANC pin b4af69ddd7dcf9af6818522a097c984ce2d2e2ff.
Report SHA-256 a1d6fbc0b0e1402a4dfdeac4339aabf1768771818240ce3f040082179cbb5173.
Tested commit c8478b0c973e20252458de5fdb2338b06636e293 tree
50b7ea21379f7e6bccca02bd9832cadda4e3a12c differs from merged tree
066949bc4cde1ed43059fb8bacc869cbbea1029c. Returned contents of projection
and observation services, Mandala contract, acceptance script, workflow
and unit tests match between tested and merged commits. No full-tree
equivalence assertion.

S5a ANC PR #57 merged 965e2c2681348de49c16fdd7ea6728449277da31, 38/38 workflows passed.
Run 46305517904 artifact 15327856770, tested commit
0144756cd97f826832828ab435be936726a7599d matches merged tree
d83ab5adcdc98ef4ce9062f9a209adf8c005ec4a. Report SHA-256
404fbf925cae17ee06a3d3f961723db01c0f30c86a68d027beac23fcc5b82109.
216 CPU staging trials, 216 simulated plans. At 4096 events with root
selection, full/projection 1773165/940 bytes; fresh CPU staging median
0.9632915/0.004984 ms. Reused buffer full/projected 1.0892415/0.0050045 ms.
Reuse did not consistently improve staging; OS cache uncontrolled.
Simulated remote consumer payload 2 vs 1 rounded MiB; smaller scales
both 1 MiB. All private scenarios local or HOLD with offline origin.
No real network, token or GPU performance conclusion.

## S5b design

Study-only sequential, host-owned cache for one principal/session.
Every access rechecks general permission, each exact prefix permission
in ceiling AND grant, and trusted independently admitted exact input
bytes. This replicates the S4 admission seam; production refactor must
share it rather than rely on duplicated checks. Uses actual S4 service
on miss; hit returns only a previously validated immutable receipt
after hash, selection, binding and nested report checks. No caller
mutation aliases. Exact byte hashes, sorted selection, entire authority
tuples, backend and source labels bind the key. Source labels not
runtime attestation. No shared/global storage, persistence, network,
concurrency, request coalescing or inference. Clear on session or
authority lifecycle change; new instance required on dependency
replacement. No TTL/freshness, mid-call revocation, confidentiality,
secure erasure or protection against malicious in-process code.
Cache corruption check is not authentication. Serialized-value byte
budget excludes keys, Python object overhead and returned copies.

Bounded LRU 9 entries, 256 KiB stored serialized receipts by default,
oversize not cached. Fresh admission even on hit; failed computations
not cached. 14 explicit controls including changed grants, scope,
dataset, byte pin, backend, eviction, clear, caller mutation, corruption.
Three scales, two backends, three nine-request traces (repeat/mixed/
unique), four balanced paired repetitions = 144 traces, 1296 requests,
including zero-hit negative control. Report exact output digests
across arms, invocation counts, hits, raw wall time, serialized bytes
retained. Timings include admission, validation on miss, lookup and
receipt checks on hit, cache insertion and returned objects; external
trace hash/equality checks outside timing. No neural inference savings
or universal latency claims. CI pending. No runtime code changes in
ANC, PhiOS, PhiStream or PhiCloud; no external publication. MuseHub
HARBOR review remains a separate milestone.
