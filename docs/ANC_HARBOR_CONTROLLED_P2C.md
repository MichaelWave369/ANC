# HARBOR Phase II P2c — optional local GGUF qualification

P2b #72 merged 084b7ef5aa2126325294ab71c893309a0c87ce50; 53/53 workflows passed.
Run 46531466467 artifact 15432556999; tested
6929f31722afd4c2a7341d3d06062ff7324a4f14, tree 03f5cb07a3714730a14e1f35af76569e23494faf matches merge.
Report SHA-256 f1f440d23058286515eba7b78107ed08922a81e6372a4e4bc22f6cfe6b4853c7.
24 prepared inputs, 48 synthetic capacity controls; no actual tokenizer.

P2c adds a local-only optional llama-cpp-python adapter. API reference:
https://llama-cpp-python.readthedocs.io/en/latest/api-reference/
Actual native library/model are not installed or exercised in CI.
CI tests a deliberately fake backend, not native compatibility.
No package installation or model download by the script.
Use a trusted, single-file GGUF and an explicitly pinned installed
llama-cpp-python version, whole-file SHA-256, requested context and
output reserve. The GGUF digest also commits to the embedded vocabulary;
it is not a separately extracted tokenizer fingerprint.
The code uses a candidate raw JSON-message renderer (same across arms),
not Qwen's or Ollama's native chat template. BOS enabled, special-token
parsing disabled. This is a new pilot rendering proposal, not a frozen
confirmatory setting. Real model quality could depend on the template.
Do not reuse counts as Ollama chat tokens.

Default: load vocabulary only, count exact rendered bytes with native
tokenizer for all 24 public pilot inputs, record token-ID digests and
arithmetic fit. Requested capacity is not allocated capacity. Explicit
single-prompt prefill opt-in loads weights after fit check, compares
tokens again, checks reported allocated context, resets and evaluates
exact token IDs; records actual retained IDs/count and elapsed time.
No generated answer or verified output-reserve execution. Hardware memory
allocation can fail; never assume context fit from metadata. Native
backend may not support every architecture or vocab-only loading.
No fallback, no automatic retries, no truncation. Model path not emitted.
Local trusted host only; file hashes before/after are not a defense against
malicious concurrent file replacement. No live MuseHub or quality claim.

Windows PowerShell example (replace path and choose explicit context):
    $model = 'C:\Models\your-model.gguf'
    $hash = (Get-FileHash $model -Algorithm SHA256).Hash.ToLower()
    $ver = python -c "import importlib.metadata as m; print(m.version('llama-cpp-python'))"
    python -m validation.harbor_controlled_p2c --repo . --model $model --sha256 $hash --llama-version $ver --context 32768 --reserve 2048

Only after reviewing census and available RAM/VRAM, optionally append
    --prefill P06 LEXICAL --approve-prefill
CPU default; --gpu-layers -1 requests full offload but does not guarantee
GPU support. Use a small explicit context first. Longer contexts may
require substantial memory and prefill time. Native install/build and
model suitability require local validation. No paid service needed.
No claim of Ollama integration; can use an existing compatible GGUF file
without changing Ollama. No need to install another model automatically.
CI pending. Next: obtain actual local census, evaluate feasibility and
then opt-in generation with identical counted token IDs, failure accounting,
and separate private reviewer exports.
