# HARBOR Phase II P2a — public pilot scoring rehearsal

P1 #70 merged 2c55eb8d419404f3b8c6b65eb39790817ae66dea; 51/51 workflows passed.
Run 46496672451, artifact 15415415922; tested
80471bea3a1fa16d19732dd19508dd6a24edc01b tree edc28a86aa754f7d5096f72de452d8bcd8d7b88d
matches merge. Original report SHA-256
604bcc9ed46e0104e37d5891ec44c9ea0ea7597931a4bf90bcb7683e3025d54d.
P01–P06 lexical reference tokens: 65855,17732,12461,8743,2857,2116.
Local syntax full: 32871,15745,5683,5886,2857,2116.
Local syntax bounded: 8277,8274,4731,5886,2857,2116.
All six held for unresolved bindings. These are not MuseHub results.

P2a independently prepares 18 draft public-pilot rubric items, three per
task, with source path and line-span anchors inspected at the exact
P0 corpus pin. Not exhaustive ground truth, not held-out answers.
Validate line ranges in provided context, strict response JSON and
bounded claims. Require explicit reviewer judgments supported/partial/
missing, cited span coverage, unsupported claim indices, critical unsafe
flag. Citation validity does NOT imply truth or semantic entailment.
Scoring is proposed equal-weight 0/1/2 item arithmetic, plus separately
reported unsupported claims and critical gates; not a finalized protocol.

CI rehearses 24 task/context combinations using actual pinned full and
lexical source and local syntax smoke full/bounded sets. Canned answers
copy rubric items only when their evidence file is present; judgments
are scripted, NOT model output, reviewer ratings or measured quality.
The report includes separate-shaped reviewer packets and identity
mapping with reproducible public fixture key and deterministic shuffle.
Both are in the same public artifact: this is explicitly not actual
blinding. Real evaluation requires a private random mapping and separate
distribution, two independent human reviews, predefined reconciliation
and error policy. No model context fit, execution, external transfer,
scanner provenance, joint approval or case-study publication.
No new runtime dependencies. Next P2b: model input/context-fit adapter,
local opt-in pilot runner, separate reviewer export and failure accounting.
