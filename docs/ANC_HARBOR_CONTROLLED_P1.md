# HARBOR Phase II P1 — source-bound graph adapter (draft)

P0 #69 merged e18b8a9de51fa69ad747c1756309d8a703d5f151; 50/50 workflows passed.
Run 46494228880, artifact 15413541836, tested
9f57d811867e86474fcd9d360bcc9b457676b5d0, tree e0bcdea609d15ce504cffcbbe3e2b594a38e87ed
matches merge. Report SHA-256
3c1c9014fb03959b0035a4c0e2be001348557b0f1cc4c8d5908fbd7a7bc8b0a2.
Exact pinned Python corpus: 123 files, 613156 source bytes, 648266 packed
bytes, 170856 cl100k_base reference tokens. P01–P06 lexical token counts:
65855, 17732, 12461, 8743, 2857, 2116.
Full-source model context fit remains unverified.

P1 establishes our own proposed normalization contract; it is not a
description of MuseHub's native format. No Gabriel assistance needed
to develop and exercise the adapter. Actual external graph mapping and
scanner provenance remain open. Exact commit/tree, pilot ID, scanner
version claim, caller-to-callee direction, depth 3, truncation and
unresolved records. Each node identifies a real Python definition by
path, qualified name and starting line, kind (class or function,
including methods as functions), plus exact source blob SHA-256.
Edges are declared pairs of addresses. Check unique nodes/edges, root,
reachability, depth and resource limits. Source definition identity is
checked independently; edge binding and scanner claims are not.
Unknown/out-of-scope symbols fail closed rather than being dropped.
Explicit unresolved/truncated observations may be measured but held.
External operator batch must contain all six pilot IDs in order;
origin EXTERNAL_OPERATOR_SUPPLIED is not authentication.
The normalized node shape is available in the local smoke generator.
No claim that the proposed contract covers all real scanner symbols;
agree mapping for other kinds, cross-language edges and unresolved
details before freezing.

Default CI constructs LOCAL_SYNTAX_SMOKE fixtures from exact Git source:
AST named-call candidates linked directly to the target by spelling.
No name resolution, import binding, transitive search or actual MuseHub
output. Unresolved marker always present. Do not report these as arms
C/D or as scanner accuracy. Measures full fixture path set and a
proposed 9-node/32 KiB connected frontier locality selection using P0
framing and tokenizer; all omitted observed symbols/files explicit.
Budget includes root and full unique files. Root too large holds.
No oracle or holdout answers used. Proposed policy may change before
joint freeze. Local smoke output is deterministic. No model calls.

Run:
    python -m validation.harbor_controlled_p1 --repo .
    python -m validation.harbor_controlled_p1 --repo . --external pilot-batch.json

Second command accepts our normalized draft schema, not a raw MuseHub
report. No authentication, remote fetch, credentials or publication.
Next independently prepare pilot rubrics, response schema, blind scoring,
model context-fit checks and runner dry-run. Do not use confirmatory
tasks or tune on their answers before protocol freeze.
