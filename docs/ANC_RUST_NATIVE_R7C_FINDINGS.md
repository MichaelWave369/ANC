# R7c preliminary end-to-end timings

Run 46194765152, tested commit d9c6bb87d9edfe53ed3381221dfff154969278e1,
tree 350f1dd208db1b2a12cb03f0e447a96fa6489f57 matches merged PR #47.
Artifacts 15283360996, 15282858392, 15282748967, 15282748831,
15282707793, 15282369904. Reports excluding timing match across all
six environments; lockfiles match after CRLF normalization.
Each cell Python/Rust median milliseconds, six samples per backend,
warmup and alternating execution order. Rounded to two decimals.

| Environment | 9 events | 369 events | 4096 events |
|---|---:|---:|---:|
| Windows 3.11 | 26.87/64.59 | 38.72/87.57 | 163.78/326.15 |
| Windows 3.12 | 7.67/48.42 | 15.21/67.73 | 101.00/247.99 |
| Windows 3.13 | 10.41/65.77 | 20.15/90.93 | 129.72/361.32 |
| Ubuntu 3.11 | 27.94/61.58 | 39.63/86.69 | 161.65/346.22 |
| Ubuntu 3.12 | 13.68/65.11 | 25.67/90.10 | 148.16/353.88 |
| Ubuntu 3.13 | 7.29/34.51 | 13.81/48.67 | 82.93/193.56 |

Python faster in all 18 environment/scale pairs. No release flag
in R7c maturin build; default debug profile. Full report creation
and serialization/deserialization measured, not isolated kernel.
Do not compare runners as equivalent hardware; no memory or statistical
confidence study. Preserve negative result. R9 should compare controlled
release builds, isolate kernel versus conversion, measure memory and
repeat on representative local hardware. No automatic backend switch.
