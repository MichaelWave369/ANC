# HARBOR Phase II — Controlled Convergence (P0 protocol proposal)

**Status: proposed for joint review, not preregistered or jointly approved.**
No confirmatory model run is permitted by this document. Merge of a
research-infrastructure PR is not Gabriel's agreement or release consent.

## Primary question

Does MuseHub semantic retrieval reduce reference context tokens compared
with conventional lexical retrieval while preserving relevant engineering
context and output quality? Keyhole is a separate experimental extension,
not part of the primary MuseHub claim. Historical R1–R9 results are
exploratory and must not be substituted for this study.

## Frozen candidate source and common scope

Repository MichaelWave369/ANC, Git commit 1d9a6ddf9681cf14a6be9d57895c6833cd739d9d,
tree b625101592972df083534ccd95a92056c3ba7c75. Use all tracked regular UTF-8 Python blobs at that
exact commit, including validation and tests. No generated working-tree files,
documentation, Rust or JS in any arm. A Python-only conclusion cannot be
generalized to other languages. Retrieve full Git objects; no new
benchmark code or answer keys in the study corpus. If the scanner cannot
restrict graph relationships to this scope, agree on a consistent mapping
and report excluded edges and unresolved calls before freezing.

Four arms: A all Python files; B all files containing the specified
case-sensitive ASCII identifier at identifier boundaries (including comments,
strings and definition, no ranking); C MuseHub selected caller/dependency
files plus definition; D same observed graph with a fixed Keyhole policy.
C depth, direction, treatment of unresolved/truncated graphs and D policy
and budgets are open for joint approval, not tuned on holdout answers.
Same sorted UTF-8 JSONL path/source framing, complete files, no per-arm
prompt tricks, identical question and response schema. Reference token
count: tiktoken 0.12.0 cl100k_base encode_ordinary of exact payload;
record actual model-input tokens separately including template, instructions,
question and generation overhead. Tokenizer vocabulary download may occur
during preflight; no source bytes sent to tokenizer service. Record
environment/package versions; package version is not a full supply-chain lock.
A must fit the selected model's verified effective context capacity with
output reserve. If not, hold or revise protocol jointly before evaluation,
never silently truncate A or call a smaller scope full repository.

## Task split and quality criteria (proposed)

Six public pilot prompts (one per category) in the draft JSON are for
debugging only, not confirmatory evidence. Thirty separately prepared
held-out tasks, five per category, make 36 total tasks. Two collaborators
agree tasks and source-backed rubrics before evaluating held-out outputs;
freeze commitments to task set, expected facts, mandatory evidence files,
critical omissions and scoring rules in a separate manifest. Keep answer
keys outside model-visible context, access controlled; holdout tasks may
be revealed to the runner only after retrieval and model settings freeze.
Do not select confirmatory tasks based on preliminary token savings.
For each task score relevant-context coverage independently of answer:
required evidence-file inclusion and required facts supported by selected
text. Record misses explicitly. No assumption that caller count is recall.
Require structured answers with claims, paths/line ranges, uncertainty.
Blind two reviewers to arm identity and token counts; randomized output
order, score correctness, evidence support, completeness and unsupported
claims on a pre-agreed rubric. Reconcile disagreement under fixed rules;
publish inter-rater agreement and raw deidentified scores if agreed.

Proposed primary outcome: paired C versus B quality score difference,
normalized 0–100; noninferiority margin 5 points, lower bound of a
one-sided 95% task-clustered paired confidence interval must exceed -5;
also zero missed preregistered critical evidence items in C and no
critical unsafe recommendations. Require positive paired token reduction.
Agree inference method and sample adequacy in advance; if uncertainty
too wide, report inconclusive rather than success. D versus C is a
separate exploratory comparison; cannot inherit C's conclusions.
Report A as a reference, per-category performance, misses, failure cases,
all arms and uncertainty. Proposed three repetitions per held-out task
(360 model calls across four arms), treat task as sampling unit, not
repetitions as independent tasks. Fix model/checkpoint, tokenizer/chat
template, temperature, top-p, seed support, maximum output, hardware,
timeouts, retry rules, scoring and randomization before confirmatory run.
No model selected yet. Record errors as outcomes under agreed rules.

## P0 and gates

P0 inventories exact Git blobs and measures full Python and six pilot
lexical contexts. This is deterministic preflight, not a quality experiment.
No MuseHub export, no actual model calls, no claims of inference/GPU savings.
Next: Gabriel confirms source commit/tree, scanner version and export schema;
both approve exact baseline, retrieval/task/rubric/model/analysis freeze.
P1 ingests and checks same-revision structured graph, with explicit
provenance and scope; P2 pilot, P3 joint freeze, P4 blinded holdout,
P5 joint analysis and publication review. No automatic test omission,
repository publication, execution grants, or case-study submission.

The JSON draft is machine-readable scope and pilot proposal, not an approval
record. Changes before freeze are allowed and versioned. Any later change
requires explicit amendment, disclosed separately from confirmatory results.
