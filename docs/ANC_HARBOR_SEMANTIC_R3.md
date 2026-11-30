# HARBOR Semantic R3 — bounded Keyhole-inspired context selection

R2 #61 merged 623aa8bafde9fae194827d8e5da7719787211b16; 42/42 workflows passed.
Run 46345751758 artifact 15344321195, tested commit
11c66fc7ee7af736a25a9f92cb9c706e86d9ca2c tree f3fdc2c5acf3f083f0a38652e3f957cd40d9a2b6
matches merge. Report SHA-256
d08939b0a98c64d6b320dfd190117d0f80fd8b9f94ed5e04cfd422265fa090e6.
Graph SHA-256 126fa6bc7f1e8a08bc38a2ce3f37a9dd301f95347bcd76e6ad26afd6f10fc77c.
All 16 observed caller paths exist in R1 pin, all four reviewed
fixture anchor files retained. Context 94,919 versus 195,441 local
Python bytes (16 versus 32 files). Scanner head unknown: exploratory
comparison, not exact revision parity or complete recall.

## Fixed experimental design

Reuse actual R2 observation and R1 source inventory. All policies
receive the entire validated graph metadata; this is context selection
on a known graph, NOT partial graph discovery or a reduction in scanner
work. Keyhole-inspired Python lab, not a binding to the existing
anc-keyhole Rust partial-report algorithm (which operates on pocket
incident reports). No new runtime dependencies.

Reference: independent fixed-point reachability plus full-budget
breadth-first selection; all strategies must converge on the same
observed nodes/files/edges when budget suffices. Policies:
- Breadth-first: frontier distance then qualified address.
- Locality: already staged files first, then smaller incremental whole-file cost.
- Test Keyhole: fixed preference for scanner-flagged or test-named symbols,
  then already staged files, frontier distance, incremental cost, address.
No future degree/hidden oracle score. Frontier only opens through
selected nodes; a budget-blocked intermediate cannot silently expose
its descendants. Root consumes a node and its whole-file bytes.
Count unique file bytes once, separate from symbol selection; selecting
a file does not prove every symbol in it was inspected.

27 comparisons: three policies x five node budgets (3/6/9/18/27,
root included, full byte cap), plus three policies x four byte budgets
(16/32/64/96 KiB, all nodes allowed). Measure selected and omitted
observed nodes/files/edges, scanner test flags and test-named functions
separately, known anchor files missed, frontier remaining, stopping
reason and actual scoring/edge-examination counts. No timings or
token/GPU metrics. Test-priority gains, if any, can cost other coverage;
no universal optimality claim. Stable address tie-breaking, deterministic
report; graph ordering perturbation test checks selection equivalence.
Synthetic controls: uniform byte costs, expensive bridge, root over
budget, cycles, invalid budgets/missing local bytes. No production test
selection, inferred irrelevance, authorization or automatic merges.
Unknown real dependencies remain unknown even at full graph budget.
CI pending.

Next: review results, then actual PhiStream CPU staging and tokenizer
measurements on explicit context packing, including full-context controls.
Obtain scanner source pin before same-revision claims. No external
publication or payment actions.
