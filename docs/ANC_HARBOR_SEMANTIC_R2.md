# HARBOR Semantic R2 — observed MuseHub fixture graph

R1 #60 merged 8c607881df8cfaf225122e4af4c0becc05a90b4d; 41/41 workflows passed.
Run 46329602371 artifact 15337047282, tested commit
e1e6b8f3b1519ff58882624d5b0ff0e3c6018069 tree f6e4c35580ff01c6239c8421023c11bf6fc5ef0a
matches merge. Report SHA-256 7560769cb995c875f30df65040d4054f27d9766ec5b0ae3ca5ceb360683f1e5f.
Pinned Python census: 105 files, 536718 bytes. Lexical hits fixture
32 files/195441 bytes, analyze_snapshot 10/57668, ThreatSignal
13/37369; no missing reviewed anchor files. Not the same scope
as MuseHub's git grep search across languages and documentation.

Retrieved public report https://musehub.ai/s/RxC3zmpg2rOzhkfV on 2026-11-29.
The page exposes a structured fixture trace; normalized graph facts
are recorded in validation/fixtures/muse_fixture_graph_r2.json.
Removed risk/changes metadata (not needed for traversal), normalized
markdown-escaped underscores to literal source paths. Kept reported
counts, directed edges caller->callee, qualified symbol IDs, distances
and test flags. The page reports 143 analyzed commits but exposes no
full source head SHA in the retrieved content. source_commit=null;
no claim of scanner authentication, raw-response fidelity or exact
same-revision parity. No actual Muse API called by CI.

R2 validates exact bounded normalized schema, unique qualified nodes,
edge endpoints, reverse BFS shortest distances from root, reachability,
all reported counts, nonfinite/duplicate-key rejection. Scope only the
observed nontruncated zero-reported-unresolved shape. Zero unresolved
does not prove all dynamic calls were found. 27 nodes, 27 edges,
26 dependents, 16 files, 23 direct and 3 indirect symbols. Three
test-named symbols in validation/ have false scanner test-file flags.
Test naming is neither coverage nor evidence of upstream defect.

Exploratory comparison uses existing R1 pinned local Python blobs and
byte measurement, explicitly labels scanner revision unknown. Local
file/path and reviewed anchor checks do not establish complete recall
or prove the graph matches that revision. No token or GPU claims.
No automatic test omission, deployment, payments, remote writes.
Next: bounded graph traversal on observed topology with synthetic
adversarial graph controls and explicit unknown coverage; obtain
maintainer-confirmed source pin/structured export before exact parity.
