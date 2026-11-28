# Keyhole R5a–R5c — frozen synthetic findings

R5c source tree 419ed0b4ae441a488a1cc579a2bc45d606b0eb95, PR #39
head b6296673408298f08c18bbd56bb7559da0b15a38, CI run 46166042082,
artifacts 15271747573 (Windows) and 15271124499 (Ubuntu). Parsed reports
identical, tested commit 68f2c2a360072a6780beacea11a259241a7f6fcd
has same tree. 3024 comparisons, 1512 primary, 1512 paired relabeling
controls. Do not count the latter as independent cases.

Primary recovered edge totals (2592 possible per budget):

| Strategy | 3 | 6 | 9 |
| --- | ---: | ---: | ---: |
| fixed | 249 | 492 | 715 |
| random | 229 | 477 | 710 |
| degree | 256 | 529 | 767 |
| coverage | 252 | 537 | 774 |
| frontier | 257 | 515 | 760 |
| alternating | 234 | 503 | 764 |
| continuity | 234 | 504 | 752 |

Coverage recorded 255/552/819 disclosures versus continuity
237/526/820. Counts are aggregate, not equal realized disclosure.
Continuity did not exceed coverage at any aggregate budget, despite
exceeding random. Drift-family totals across budgets: continuity 356,
coverage 348, random 356, fixed 357. Persistent-family totals:
continuity 404, coverage 448. These are overlapping budget conditions,
not independent statistical replicates.

Retain R5a/R5b/R5c experiments and negative findings. Conventional
adaptive coverage is the reference candidate for future bounded
integration, not a certified universal best policy. No further tuning
against these seeds. Actual observation source/permissions, causal
semantics, privacy and empirical validation are open. No proof of
fraud, safety or cost superiority. R6 native signature work can
proceed independently of operational Keyhole adoption.
