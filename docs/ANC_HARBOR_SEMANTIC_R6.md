# HARBOR Semantic R6 — PhiNet synthetic context placement

R5 #64 merged b4f2117d4bcada07f13611a408e69f8f97e3103f; 45/45 workflows passed.
Run 46381224349 artifact 15357609987, tested
ac8bcc8afe93bad8674ed63ec15ed88e16cbb16d tree 530c1e122621c51ba3d097dd9257664a7c1287ec
matches merge. Report SHA-256
956bca95eeeb35ca126b59b29166f756391e10785d3b1eb1ed5f695515b36f91.
54 checks across three digest-only synthetic fixtures (18 each).
Current consent, policy, receipt replay and restart behavior qualified;
no source payload reuse or model state reuse.

R6 uses exact measured packed JSONL bytes from R4 artifact 15355341671
(report SHA-256 c2c3cee0c2f32a2fa0206a31dcae6d56f565cf86737c24d8a4480c2d0a99ef16).
Lexical/full observed/nine-node test-priority: 206260/100152/15543
packed bytes; 53243/26430/4056 tokens. R5 metadata bindings are checked
but do not independently bind these lengths. No source text transferred.
The nine-node arm omits three of four reviewed caller-file anchors.

PhiNet currently lives in PhiCloud phicloud.phinet_lab.py, pinned
40cacb905af886491547774a67b473112fac328f. Uses actual Worker, Task, simulate, verify and four policies.
No replacement simulator. Two invented CPU workers, synthetic fixed
work and RAM, constant per-context work across arms, 1 MiB/tick link.
Not actual network bandwidth or model timing. Batch sizes 1/6/9/27,
aggregate bundle rounds upward to MiB; also report individually rounded
amount without claiming a transport implementation. At one context
all arms round to 1 MiB, so do not expect scheduler differentiation.
At 9 contexts round to 2/1/1 MiB; at 27 to 6/3/1 MiB. Repeated
contexts are hypothetical independent copies, no deduplication.

288 plans (3 arms x 4 batches x 6 scenarios x 4 policies), plus four
held-dependency controls. Public remote allowed, explicit local-only,
private despite remote request, private origin offline, public origin
offline, insufficient RAM. Verify exact simulator receipts and
independently check simple duration/network arithmetic and hold reasons.
No actual dispatch, network, GPU, model, authority, privacy guarantee
for production, or task quality comparison. This does not establish
source revision parity with MuseHub or complete dependency recall.
CI pending. Next: use verified receipts as advisory input to a bounded
Agentora engineering task envelope without dispatch or automatic test omission.
