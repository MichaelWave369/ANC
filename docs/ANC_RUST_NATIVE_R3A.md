# ANCHOR Rust Native R3a — cross-language fixture conformance

Experimental offline adapter, no payment authority. No third-party Rust
dependencies, changes to native core, or changes to Python P2/P3.
This is the first half of R3: native raw JSON ingestion and independent
native SHA-256 remain R3b gates. No claim of complete P2 wire parity.

Python generates a restricted ASCII tab-delimited fixture from the
unvalidated structured fixture fields and independently invokes P2/P3 on
JSON. Scope and snapshot times are passed separately. Rust parses typed
fields, uses the existing native mesh validation, and emits canonical P2
JSON with independently sorted coverage/events and exact decimal amounts,
plus all 820 prefix aggregates, signed net, and work counts. Only validated
ASCII identifier/path/enum fields are interpolated into JSON. The adapter
rejects malformed rows, invalid integer forms, excess records and invalid
typed observations. The fixture adapter is not a network or user API.

The comparator requires exact byte equality against Python canonical JSON
and computes SHA-256 with Python hashlib on each canonical byte stream
using P2's domain prefix; this checks digest inputs, not native crypto.
Three seeded P3 traces use the independent flat oracle at each prefix.
A full-scope 4096-event uint256-max fixture, reordered input, and an all-
unknown sparse empty snapshot exercise arithmetic/ordering/coverage.
14 negative cases compare typed rejection; missing/unknown JSON fields,
duplicate JSON keys, Unicode escapes, raw byte size and other raw parser
semantics are intentionally outside this fixture parity. The typed
adapter has its own bounded input size; there is no general raw-wire
equivalence claim. No timing or memory improvement claim.

## Run

    cargo +1.85.0 build --locked --offline -p anc-pocket-mesh --example p2_conformance
    python -m validation.rust_mesh_r3a --binary target/debug/examples/p2_conformance

On Windows append .exe to the binary path. CI uploads the deterministic
report and exact commit on Ubuntu and Windows. Rust 1.85.0 remains pinned.

R3b: introduce reviewed, locked JSON and SHA-256 dependencies, reject
duplicates and unknown fields at ingestion, independently hash canonical
bytes in Rust, and compare full raw wire rejection. Do not implement
custom cryptography. R4: relational/junction kernels, then Keyhole and
bindings. Python remains reference and all Phase I external gates remain.
