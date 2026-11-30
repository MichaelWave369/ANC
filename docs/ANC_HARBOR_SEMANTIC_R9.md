# HARBOR Semantic R9 — convergence evidence and joint handoff

R8 #67 merged 1a14dc0287bb99711f571aa623a898548ed050f4; 48/48 workflows passed. Original artifact
15367883772, tested 9c98ded9484707700487006f2ab39347cbe8956c tree df5e29b96153b3ebf28fec48053ad4ec569f7cd4 matches merge.
12 permitted metadata reads, 180 denied controls; no execution authority.

## Results and evidence

R1–R8 historical archive IDs, tested and merged commits, tree identities,
report and downloaded ZIP SHA-256 values are in
[the manifest](evidence/harbor-semantic-r9.json).
All eight report and archive digests calculated from downloaded bytes.
The manifest is a recorded integrity anchor, not a signed GitHub attestation.
The R9 CI reproduces the exact R8 deterministic report using pinned
Agentora, PhiCloud and PhiOS, verifies historical merged trees, and
checks historical tested trees only if their objects remain locally available.
R8 in turn reproduces R7 and R6; R1–R3 pinned source is used by those labs.
R4 timing cannot be byte-for-byte replayed; R5 is not rerun by R9.
The offline archive verifier separately checks eight original ZIPs,
report identities and cross-stage digest links. Run from ANC checkout:

    python -m validation.semantic_harbor_r9 --archives /path/to/downloaded/zips --repo .

Archive filenames: github-actions-artifact-<artifact_id>.zip.
No archive extraction or network needed; Git tree checks optional.
CI replay does not itself download or verify the eight original ZIPs.

| Context | Source bytes | Packed bytes | cl100k_base tokens |
|---|---:|---:|---:|
| Python lexical | 195441 | 206260 | 53243 |
| Complete observed graph | 94919 | 100152 | 26430 |
| Nine-node test Keyhole | 14742 | 15543 | 4056 |

Full observed graph: 50.4% fewer tokens; all four reviewed anchor files
retained. Nine-node test Keyhole: 92.4% fewer tokens but three anchors
omitted. Neither establishes equivalent task correctness. Exact scanner
head unknown; graph observations are not authenticated exports.
132 CPU staging trials and 66 tokenizer trials; no model inference/GPU.
54 governed metadata receipt checks; no source/token payload cache.
288 simulated placement plans and four dependency holds; no real transfer.
12 Agentora held advisories and 12 negative controls; full regression
required. 12 admitted PhiOS metadata reads and 180 denials in trusted
host fixtures; not native kernel enforcement.

## Joint live qualification (not yet performed)

1. Confirm the exact MuseHub scanned commit/tree and scanner version.
2. Agree a bounded structured graph export with symbol identities, edges,
   unresolved references, truncation, language and test classification.
3. Independently compare the same source revision and lexical search scope.
4. Measure task correctness with full-context controls and held-out tasks;
   only then investigate tokenization, inference, GPU and wall-clock gains.
5. Establish separate consent, permission and dispatch boundaries before
   any live integration. Keep full regression; no automated merge.
6. Agree public evidence and attribution with Gabriel before publication.

R9 is an offline historical interoperability demonstration, not a live
joint test, authenticated source export, commercial payment system,
security audit or product release. CI pending. No external message sent.
