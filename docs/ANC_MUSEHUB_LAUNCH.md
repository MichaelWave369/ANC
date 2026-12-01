# ANC MuseHub research-preview launch

Source candidate: 3e39616c5b446a797ffe309811cec0cc3828af08
(PR #83 merge; its fixed head 20bac2a09e2b3e0df1e7762dcc22b9ceec964388
had 64/64 successful PR workflows). Do not substitute a moving main.

This is a separate full active-tree publication candidate, not the
113-file HARBOR study snapshot. It preserves every tracked byte, file
mode and the original license and rights notices. It does not copy
Git ancestry or remotes. No rights clearance is inferred from the
active-scope guard, MIT notice, repository ownership or CI.

## 1. Local review (PowerShell, from a full trusted ANC checkout)

After the preparation code is available in the checkout:

    python -m validation.musehub_release --repo . review --manifest ../anc-release-review.json
    Get-FileHash ../anc-release-review.json -Algorithm SHA256

Review the pinned source and every retained contribution, dependency,
asset and notice. Resolve uncertain rights before approval; if material
must be excluded, stop and qualify a new explicit source pin instead.
Record the review decision and exact manifest SHA-256 outside the
publication repository. The manifest's rights_review_complete=false
is a statement about what the tool can independently establish.

## 2. Prepare a new local Git repository only after review

    $digest = (Get-FileHash ../anc-release-review.json -Algorithm SHA256).Hash.ToLowerInvariant()
    $author = git config user.name
    $email = git config user.email
    python -m validation.musehub_release --repo . prepare --manifest ../anc-release-review.json --approve-reviewed-manifest-sha256 $digest --out ../anc-release-git --author-name $author --author-email $email

The explicit digest is an operator authorization to prepare locally,
not a signature, legal opinion or service publication authorization.
Choose author identity intentionally. The new path must not exist and
must be outside the source checkout. A failed preparation may leave an
incomplete directory; do not import it. Do not overwrite or delete an
existing repository to recover. The source tree and new root commit
must match exactly; no source history or private evidence is copied.

Some research validators require original historical Git objects.
Those historical experiments are reproducible from the authoritative
GitHub repository, not from this intentionally history-free copy.
Passing original CI does not establish standalone release CI parity.
The preparation tooling itself is not included in the older pinned
publication source. Keep GitHub as the canonical development repository.

## 3. Local Muse import (existing authenticated Muse CLI)

Based on the maintainer's previously supplied Git import workflow.
Use a fresh sibling directory; check installed CLI help if syntax differs.

    muse auth whoami --hub https://musehub.ai
    mkdir ../anc-release-muse
    cd ../anc-release-muse
    muse init --domain code
    muse bridge git-import ../anc-release-git --branch main
    muse checkout --force main

Only use force checkout in this fresh disposable Muse repository.
Check the import receipt, file paths, byte hashes, branch and absence
of original Git history. Inspect the installed CLI's git-status help
for drift verification; no claim that this operation has been run.
Stop if any fidelity check fails. Never share recovery keys or tokens.

## 4. Publish only after review and successful local import

The intended handle/repository is michaelwave369/anc. Check whether
the name already exists; do not overwrite an existing remote.
From the verified local Muse repository, the maintainer's publication
workflow is:

    muse hub connect https://musehub.ai
    muse hub repo create --name anc
    muse remote add origin https://musehub.ai/michaelwave369/anc
    muse push origin main

Verify the created repository visibility, owner, URL and remote head.
These are operator instructions, not an executed publication. If the
CLI asks about visibility or authentication, inspect the prompt before
proceeding. Do not create a second repository or force push to fix a
remote mismatch. Research preview only, no claim of a security audit,
currency, native model quality, or verified MuseHub semantic comparison.

CI prepares a disposable fresh Git root with synthetic approval only.
No Muse installation, account, external import, upload or publication.
The controlled HARBOR study remains an independent research track.
