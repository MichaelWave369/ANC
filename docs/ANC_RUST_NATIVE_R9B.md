# ANCHOR Rust Native R9b — phase attribution and Linux process memory

R9a merged a62e9c77423b5a2c7b64bc4a6c27f2302c1d9ccd, all 32
workflows passed. Run 46208962357 artifacts 15288734128 (Windows)
and 15288204121 (Ubuntu), tested commit e37e0c5d35201e1d63a80b9bf430b299dbe8aca5,
tree 867e10d7ecc356cab7099617aa13cab506c6a6a6 matches merged tree.
288 timed calls per runner, same report hashes across all profiles and
runners; Python lock SHA-256 (LF-normalized)
d500f7ed08d7d777e27c8f2d09d9b126119eeb38c84ac9a9ae27f9c1b4628eb5.
Median wall ms, rounded, paired release Python / release Rust:

| Events | Operation | Ubuntu | Windows |
|---:|---|---:|---:|
| 9 | snapshot | 12.360 / 12.855 | 11.894 / 18.558 |
| 9 | relations | 0.285 / 0.274 | 0.286 / 0.305 |
| 369 | snapshot | 22.769 / 16.267 | 23.084 / 22.898 |
| 369 | relations | 4.718 / 4.599 | 5.226 / 6.613 |
| 4096 | snapshot | 127.552 / 46.484 | 141.778 / 71.253 |
| 4096 | relations | 53.544 / 55.072 | 62.911 / 81.554 |

Large snapshot improvement ~2.74x and ~1.99x respectively.
Small and graph workload results mixed. No blanket backend recommendation.
Shared CI hardware, fixed synthetic fixture and limited samples constrain
inference. Preserve R7c debug findings and R9a original artifacts.

R9b adds native-only phase probe on Ubuntu 24.04, same pinned toolchain,
release wheel and release CLI. Same seed and three fixture scales, two
operations. Six samples per workload for context parse, observation parse
(includes validation, mesh construction, canonicalization and hashing),
graph build (includes repeated mesh validation for relations), report
materialization (includes graph structure traversal and witnesses for
relations), and serialization. Private report helper keeps graph bound
to observation; ordinary report API unchanged. Two warmups. Separate
Python binding measurements for context encoding, native call including
all native phases and conversion to Python string, then report decode.
Those two experiments overlap; do not subtract independently measured
medians or call these isolated algorithmic kernel timings. No timing
instrumentation in WASM or ordinary application interface.

Three fresh subprocesses per backend and workload (36 total) measure
Linux getrusage process lifetime peak RSS before and after one complete
application call; includes native allocations, interpreter/imports and
input loading. Increase is a difference of high-water marks, not
allocation volume or baseline-subtracted instantaneous RSS. Fresh
processes, alternating order; hash output after memory sampling.
No Windows memory comparison: metric intentionally Linux-only.
No production performance gate or default backend switch.
All outputs compared with Python reference. No dependencies added,
security or financial authority changes. CI pending. R9c next:
read-only PhiOS integration using measured and explicitly selected
backend, not automatic payment execution.
