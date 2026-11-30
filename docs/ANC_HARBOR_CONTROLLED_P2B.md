# HARBOR Phase II P2b — offline model input and context admission

P2a #71 merged c327ca31c10b8d09067a96e46c3d65a9d04f6159; 52/52 workflows passed.
Run 46515877185, artifact 15425691656. P2a uses canned answers and
scripted judgments, not measured quality. The present PR makes no claim
of independently verifying that artifact's report bytes.

P2b prepares all 24 public-pilot message inputs at the exact P0 Git pin.
Same system and task instructions, source JSONL nested in user message
JSON, no rubric/answer-key injection, no tool roles. Source is untrusted
evidence; framing is not a complete prompt-injection defense. The message
format is proposed; actual model chat template and tokenizer still need
to be frozen. It adds no model client and no runtime dependency.

A draft capacity receipt binds exact message digest, model artifact digest,
tokenizer digest, template digest, rendered prompt digest, claimed actual
model token count including special tokens, effective context and output
reserve. Exact-fit and one-token overflow are synthetic tests, 48 controls.
Reference cl100k_base tokens are NOT model-specific input tokens.
Arithmetic fit never grants execution; operator claims are not attestation.
No truncation, silent reduced full arm, model calls or network requests.

Local optional export of public-source inputs only:
    python -m validation.harbor_controlled_p2b --repo . --export harbor-pilot-inputs
Output directory must not exist. CI emits only digest/size summaries,
not source-containing message exports. Do not publish private review
mapping or confirmatory answer keys. No genuine blinding performed.

Next: implement model-specific rendering/tokenization and actual local
runtime capacity verification, record exact model/quantization and
hardware, then an explicit opt-in public pilot runner and separate
private review distribution. Ollama installed model and runtime capacity
must be checked on the user's machine; none assumed. Full arm is ~170856
reference tokens before chat framing, not a verified actual model count.
If full context cannot fit, hold or propose an amended common scope
before confirmatory evaluation; never silently truncate. No actual
MuseHub graph or joint approval yet. CI pending.
