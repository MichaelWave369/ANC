# HARBOR Semantic R8 — independently governed advisory read

R7 #66 merged 5abb6fc10bcb7483a0a53c579adc2cf3da462836; 47/47 workflows passed.
Run 46396721697, artifact 15366901713, tested
8e085b12e6beeeef570d2e9210a5dda39cfe5cb8 tree a62524818a5fa42f622a1d16fb23929e6d75fbca
matches merge. Original report SHA-256 9a04352658cc731c25115775ed06ea33e7c46ba26e24488d8bfc7fc66edd75ff.
12 advisory cases: six held for operator review, six held for
placement and operator review. All 12 negative controls passed.
No independent QA, worker dispatch or merge approval.

R8 reproduces the exact R7 historical report on pinned dependencies
and refuses any mismatch. Uses actual PhiOS Mandala AuthorityContext
at 60c7fa5917ba42db7eabcb49849d81843885a583, specifically allows(permission) requiring membership in
both ceiling and explicit grants. Adapter remains in ANC; no PhiOS
runtime service registration or changes to other repositories.
New lab-only permission namespace anc.semantic.advisory.read plus
exact arm/scenario permission; not an existing production permission.
Separate trusted-host fixture constructs authority and immutable input
pin. Only one independently recorded historical report is accepted.
A digest is an integrity commitment, not source authentication.
No privilege is inferred from placement or evidence. Input limit 256 KiB,
digest checked before parsing. Return only selected metadata counts,
disposition and limitations, not upstream paths or source content.

Twelve admitted read-only metadata cases and 180 denial controls
(15 per case): no authority, ceiling/grants alone, base/scope alone,
missing exact ceiling/grant, wildcard, wrong scenario, forged authority,
forged/stale pin, tampered or oversized bytes, wrong arm.
No execution, dispatch, code write, test omission, merge, deployment,
live policy authentication, native kernel enforcement or sandbox claim.
All cases retain full regression requirement and held disposition.
No live source-head or complete scanner recall claim. CI pending.
R9 should consolidate reproducible evidence across R1-R8 and clearly
separate outstanding joint live verification with MuseHub.
