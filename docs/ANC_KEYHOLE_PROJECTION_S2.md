# Operation Keyhole Projection — S2 efficiency experiment

S1 PR #54 merged 5092b2a7311dd2d5c9198c8d34dd98b84f239c62; all 35 PR workflows passed including
R9d convergence and S1 conformance. Run 46235378481 artifact 15299622389,
tested commit 659dfafd74fa665e26826f7da627cf7b06f849d7; tested tree
497d3b144d98cbd457dafae9d516627f0dbca1fd matches merged tree. Python and Rust study rows
agree for all 27 cases. Full Python and Rust R9d receipts reproduce
six pinned reports. Artifact report SHA-256:
- python.json: b8976c3cadf798d72bd7e5a68e59317e07c09daa92aafd0fc8ae362c3f0dae0a
- rust.json: 06cec48d4726bfff8d6bb87efec6ba1f9769aafbba60acbdf566aa9d152016a2

S1 seed 936, 4096 events, max uint256 known amounts:
full canonical JSON 2204223 bytes; root 1012; nine first-level prefixes
8155; 27 selected leaves 24231. These are output sizes, not latency,
bandwidth or memory measurements. Full output includes canonical input;
projection deliberately omits it. All input validation remains mandatory.

## S2 experimental design

One Ubuntu 24.04 runner, Python 3.12, Rust 1.85.0, maturin 1.8.3,
locked release PyO3 wheel. No new dependencies. Same seed 936 fixtures
as R9a (ordinary fixture amounts), 9/9, 81/369, 729/4096 scoped
pockets/events. Eight arms per scale: Python and release Rust, each
full or 1/9/27 requested prefixes. Nested fixed selections include
root, eight first-level prefixes, eighteen second-level prefixes.
Selections are independent of fixture coverage; overlapping rows
must not be summed. Not the identical S1 max-amount/query experiment.

Compare every result to expected full reference or selected rows
with exact schema and false flags. Two warmups per arm, eight timed
calls per arm rotating all eight positions, 192 timed calls total.
Wall and process CPU durations include full application invocation
and conversion to Python objects. Exclude equality checks, hashing,
canonical output size measurement and fixture setup from timed interval.
No thresholds for speed. Preserve raw samples and medians.

Separate 72 fresh child processes (three per arm/scale), Linux only.
Parent samples child /proc/PID/statm resident pages after ready signal,
during one call, and while returned report is retained. Child does not
hash or serialize returned Python object until parent requests HASH.
Baseline is current RSS after fixture setup/imports, not lifetime
high-water; report observed peak, peak increase, retained RSS and
signed retained change. Sample count and maximum sample gap retained.
Requested 2ms polling is best effort. Short-lived peaks may be missed;
statm is approximate, scheduler noise/allocator retention matter,
and no exact peak, isolated allocation count or Windows inference
is implied. Separate runs prevent observer overhead from affecting
timing experiment. Memory samples require exact report digest match.
No automatic selection, payment authority, or API changes.

CI pending; next S3 browser projection only after review. S4 PhiOS
permissions must independently restrict output scope; projection is
not access control. S5 PhiStream/PhiNet research follows. MuseHub
onboarding (Operation ANCHOR: HARBOR) remains separate and requires
maintainer instructions, synthetic conformance and independent review;
no publication, credentials or live settlement requested here.
