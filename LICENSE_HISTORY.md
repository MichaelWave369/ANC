# ANC License History & Rights Review

## Current root software license (November 6, 2026)

The root [LICENSE](LICENSE) contains the MIT License, with copyright notice
"Copyright (c) 2026 Michael Hughes / PHI369 Labs".

**PR #16 was merged on November 6, 2026. A merge is not proof that all third-party rights are cleared.**
MIT coverage applies to code and documentation for which the named rightsholder
owns or has permission to grant MIT rights. GitHub repository ownership, sole
commit authorship, or attribution alone does **not** establish ownership of
every underlying contribution or asset.

## Historical license lineage

- Early ANC history: **GPL-3.0**, visible in the March 2026 license transition.
- March 26, 2026: switched to **AGPL-3.0** in commit
  [ea41644](https://github.com/MichaelWave369/ANC/commit/ea41644c0cd312245f82de93ce3cfafc60f33ecd).
- November 6, 2026: MIT license adopted in [PR #16](https://github.com/MichaelWave369/ANC/pull/16), following addition of the
  ANC-to-PhiShield R1 advisory interface.

Earlier releases already received under GPL-3.0 or AGPL-3.0 remain usable
under those historical grants. A new MIT grant cannot revoke rights already
given to earlier recipients, nor automatically relicense contributions made by
another rightsholder without permission.

## Ongoing rights review after merge

Confirm that **all software contributions** to be offered under MIT were
authored/owned by Michael Hughes / PHI369 Labs or have the necessary
relicensing permission. Review provenance of bot/assistant contributions and
any incorporated third-party source even where the Git author is the repository
owner. If needed, collect explicit rightsholder permission or retain
per-file notices and original license terms.

Historical attribution: earlier ANC materials credited **Hemavit** for
HQRMA/TIEKAT formulas and mathematical lineage. This record preserves
that credit for historical material; it is not current project branding,
an assertion of endorsement, a statement of present dependency, or a
claim of ownership of independent work.

The obsolete simulator implementations, associated tests, whitepaper
and illustrations were removed from the active tree as a group. The
[pre-cleanup Git snapshot](https://github.com/MichaelWave369/ANC/tree/06ccd37f84f070c4200153af93bb946dd723346c) retains them and their historical
notices. Their separate rights remain subject to review before any
redistribution of that snapshot or full history.

Do not assume that removing names or files resolves the provenance of
any retained code. Independently review retained implementations if
there is a question about origin or licensing. No new right to
relicense or publish historical third-party material is asserted here.

## Practical effect of MIT

MIT permits use, modification, redistribution, and commercial applications,
including proprietary derivatives, subject to its copyright/license notice
requirement. Unlike GPL-3.0 and AGPL-3.0, it does **not** require derivative
source publication. This is a deliberate choice for interoperable PhiOS,
PhiID, PhiCloud, and PhiShield integrations, rather than an anti-capture
mechanism guaranteed by the license.

This document is a provenance record, not legal advice.
