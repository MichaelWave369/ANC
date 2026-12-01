# HARBOR — clean graph and pilot preflight

Baseline #76 merged 9dc3365fd84bee6975e16313c36aa0b29e97b82e, 57/57 workflows passed.
Run 46544463922 artifact 15438306864, tested
7743939fde9838319adc073788bc377ac0c88aa8 tree 9c8387cfe13bb3ae8abf25d0ca0a0eee3ad2d953
matches merge. Original report SHA-256 814e85c455645ebd846b63f314ad68e6ba920376d5eacdf44dc4aeca63bd8096.
Clean corpus pin remains 9a074bf23a3edd7df1584c4c1d07ff3d43b5216e.
113 files, 511322 source bytes, 541804 packed bytes, 139529 reference
tokens. Six lexical counts: 65855,17732,12460,8743,2857,2116.
Source scope changed; no performance improvement inferred.

Shared P1 graph helpers now accept explicit source identity, with
historical defaults unchanged. New clean pipeline validates receipts
against clean pin/tree and indexed definitions, derives graph contexts,
reuses exact prompt framing and checks 24 message identities and
48 synthetic arithmetic boundaries. Independently compares all 18
public rubric evidence spans via exact whole-file byte identity at
old and new pins. This is anchor continuity, not independent rubric
correctness or model quality. Historical rubric file unchanged.

Local syntax receipts are not MuseHub data. An optional normalized
external batch must use the clean batch schema, exact source identity
and all six tasks in order; external graph paths and claims remain
held even when complete is claimed. Edges not authenticated. No actual
model counts, generation or human ratings. CI only summary/digests.
The existing P2c/P2d native runtime entrypoints still use historical
source. Do not use them as clean-corpus runner until explicitly adapted.
Next: clean runtime entrypoint, independent review intake, and
snapshot-only distribution qualification. No publication performed.
