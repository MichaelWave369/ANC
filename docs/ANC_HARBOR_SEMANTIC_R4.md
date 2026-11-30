# HARBOR Semantic R4 — PhiStream context staging and tokenizer study

R3 #62 merged f70c796c2278c5c6e51b19b4647e557181b63239; 43/43 workflows passed. Run 46353511582,
artifact 15347128225, tested b26c438ba51055c90d71bfc81b06df5c35b7aad0
tree 20fc6ba58409becbbaf0a676d746553bcad0650a matches merge. Report SHA-256
087c0f853afe3172ce2d8ef22a97b7943ccede633b3a3587a36675070fe6dd1c.
Full observed graph context: 94,919 source bytes.
At 9 nodes BFS/locality/test-priority respectively 31,919/23,776/14,742
bytes, 3/3/7 test candidates and 3/4/3 missed reviewed anchor files.
At 32 KiB BFS/locality/test-priority select 12/14/14 nodes and 4/7/7
test candidates; all miss three reviewed anchor files. These are selection
trade-offs, not proof of task sufficiency.

R4 uses actual local Python bytes from R1 pin and R3 policies, not synthetic
model weights. Two controls (lexical and full observed graph), nine bounded
arms (three policies at 9 and 18 nodes and 32 KiB). Explicit sorted UTF-8
JSONL path/source frames; count actual tokens of these exact bytes using
tiktoken 0.12.0 cl100k_base encode_ordinary, verify token decode and frame
roundtrips. Token count excludes any model-specific chat template, tools
and instructions. This is one reference tokenizer, not Qwen/Ollama counts.
Six repeats per arm for pack/tokenize; actual pinned PhiStream _cpu_trial
and balanced_orders (pageable allocation vs reusable ordinary bytearray),
six paired repeats plus warmups. 132 measured staging trials, 66 token
counts/timings. Hash checks, raw samples and medians, payload identity,
selected graph nodes and missing anchors retained. OS cache uncontrolled,
no cold SSD claims; staging timing excludes hash checks as upstream
defines it. No GPU, inference, model quality, throughput or task correctness
measurements. No remote source upload; tokenizer vocabulary may be fetched
by tiktoken (CI-only pinned package version, not fully locked dependencies).
Uses public PhiStream pinned source a9ca0c9c77585b8b5e01f629a718dbf41456e125; private internal lab
interface, not production dependency. No other repository changes.

Scanner source SHA still unknown. This remains an exploratory local context
comparison. No authorization, test omission, publication or payment.
CI pending; next review actual raw measurements before any speed claims.

## CI dependency correction

Initial run 46362324131 (job 141660032559) passed all three framing tests
but failed before measurement importing PhiStream: ModuleNotFoundError:
No module named 'numpy'. PhiStream package initialization imports format
and engine; use the already qualified S5a CPU import dependencies
NumPy 2.2.6 and CPU-only PyTorch 2.6.0 alongside tiktoken 0.12.0.
CI now explicitly smoke-tests both actual CPU staging modes and the
reference tokenizer before the full study, rejects a CUDA-enabled torch
build and records pip freeze and the actual PhiStream checkout SHA.
No changes to benchmark algorithms, source pins, trials or acceptance gates;
no new ANC runtime dependencies. Corrected run still requires verification.
