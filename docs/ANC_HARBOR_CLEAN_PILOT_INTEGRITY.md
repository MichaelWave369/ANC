# HARBOR — Witness: clean public pilot evidence integrity

PR #82 merged 1f7dd9827acd4e870e491920775308348604dbb3.
Its exact head e9c684998d48a9595c341f8408fdcc02d0ec684a had
63/63 successful PR workflows, including clean prefill run 46589220466.

This offline operator-side checker inspects a completed clean local
four-arm public pilot directory. It is not a reviewer scoring service,
model runner, authenticated evidence store, or live scanner integration.

    python -m validation.harbor_clean_pilot_integrity --repo . --run harbor-clean-pilot

The checker requires the original six local JSON files: census,
run-start, pilot-start, private mapping, reviewer packet and summary.
Each is bounded to 512 KiB by the existing receipt parser. Oversized
or incomplete records are held rather than truncated or reconstructed
from guesses. Use trusted private storage; directory checks are not a
sandbox or race-resistant file access guarantee.

It reconstructs the pinned inputs and anchors, checks the census and
runtime identity, selected task, settings and ordering, recomputes
private HMAC identifiers and response commitments, and regenerates the
expected reviewer packet. It checks the retained raw response hash and
length, citation structure and path scope, disposition, claimed token
accounting, and fail-stop sequence. A recorded all-arm capacity hold
must apply to every arm. After a runtime failure, remaining arms must
be recorded as not run. No valid response is inferred from missing data.

Oversized raw responses intentionally omitted by the runner retain only
claimed size/hash; those original bytes cannot be independently checked.
Matching records establish internal consistency, not authenticity:
coordinated edits to the full private record set can evade checks.
No actual runtime, model output provenance, semantic correctness,
reviewer identity, or perfect blinding is established by this tool.

The summary omits private key, mapping, raw answers, token counts and
arm labels. Keep the summary and original operator records private.
Only the original reviewer packet is intended for separately authorized
reviewer distribution; no automatic transfer or publication. The next
gate is review submission validation against the exact packet, followed
by reconciliation under explicitly agreed rules.

CI uses scripted fixtures and synthetic measurements, including an
all-arm hold and an interrupted mixed-result run. No actual model,
scanner or human rating is exercised. Historical source pins, four-arm
admission, rights review and joint protocol approval remain unchanged.
