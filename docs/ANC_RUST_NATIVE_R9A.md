# ANCHOR Rust Native R9a — controlled build-profile benchmarks

R8c merged 396ae4e8ffebb949480a00d2ec5bbeb66ccf5a96, all 31
workflows green. Run 46206415394 artifact 15287553852, tested
commit 176dfc746bd31364f66caf1a33311d26c1cdf79b and merged source
tree 3ff839b1e2ef556fc013af37a49134ade51f4039 match.
All 15 browser checks passed; exact reference reports. WASM binary
342851 bytes, SHA-256
4afec57b875f2c5070de9200efe47a9fe00abf6a881647185c5cbd3e505f705d
matches R8a/R8b and receipt. Lock SHA-256
8ffdd04d107d7c3c5cba01bfa41b20716deedfab895afe8ef46bf71fd00f8557
unchanged. This closes R8's experimental browser interface, not
a production security audit or deployment.

## Experiment

Retain R7c negative timing result. Compare reference Python and
two PyO3 wheels built from the same tree and pinned lock, using
Cargo dev and release profiles on each runner. Python 3.12, Rust
1.85.0, maturin 1.8.3; Ubuntu 24.04 and Windows runner.
Install wheels to distinct directories; four fresh subprocesses
in debug/release then release/debug order. Verify native function
identity, compiled binary location, hash, byte count, and
DEBUG_ASSERTIONS profile control. That flag is not a full proof
of optimization settings; use recorded commands and build logs.

Identical seed 936 fixtures at 9/9, 81/369 and 729/4096 scoped
pockets/events. Each scale includes complete 820-prefix mesh
and relational report (27 specified triples). Per block and
operation: equality check, two warmups per backend, six samples
per backend, alternating order. Compare every timed result
outside the timed interval and all report hashes across profiles.
Record raw elapsed wall and process CPU times in nanoseconds,
median per profile and paired Python/Rust wall ratio; retain
separate Python baselines for each profile. 288 timed calls per
runner, 576 across two runners, excluding warmups/checks.
No performance threshold; only correctness and build identity
gate CI. Record platform, Python/toolchain and extension hashes.
No changes to existing default backend or report schemas.

Application timings include validation, aggregation, report
creation, serialization, decoding, and interface overhead where
applicable. They exclude setup/import warmup, correctness checks,
and subprocess startup. CPU timing is process-wide. Shared runner
noise, fixed fixture seed and small sample count limit inference;
do not pool different hardware or claim general speed superiority.
No peak memory or kernel isolation yet. R9b will separate report
construction/conversion and measure memory, R9c PhiOS read-only
integration, R9d architecture and validation package.
No new dependencies or real financial authority. No local compiled
benchmark run during authoring; fresh CI results required.
