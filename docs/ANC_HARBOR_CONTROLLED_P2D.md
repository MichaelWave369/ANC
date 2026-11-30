# HARBOR Phase II P2d — opt-in local public pilot

P2c #73 merged 7c9a5d372e61701c1e4d7def9f27325931886cd1; 54/54 workflows passed.
Run 46536041497 is fake-backend qualification only. No real local
GGUF token census or prefill has been supplied. P2d adds a local runner,
not a claim of native library compatibility or measured quality.
Uses llama-cpp-python create_completion with a token-ID list:
https://llama-cpp-python.readthedocs.io/en/latest/api-reference/

One public task, all four local arms (full Python, lexical, local
syntax full/bounded). These latter arms are NOT MuseHub. Require
explicit model file SHA, installed library version, context, reserve
and RUN_LOCAL_PUBLIC_PILOT approval. Measure all four exact inputs
using P2c raw renderer (not native chat template). If any overflows,
hold all four without loading weights. Otherwise one local runtime,
randomized arm order, reset between calls; fixed greedy settings,
token-list prompt, output cap, no tools or automatic retries.
Verify reported usage and retained input token prefix after completion.
This is a local API witness, not independent hardware attestation.
No latency comparison claim; runtime reuse/cache state may affect timing.
Stop on runtime failure, record remaining arms NOT_RUN; non-stop,
oversized or invalid responses retained as failures, not silently
repaired. Oversized raw text omitted but hash/size retained. Fatal
process failures can leave a start record or incomplete directory;
never treat missing final summary as success. No automatic resume.

New output directory separates operator-only mapping/raw responses/
measurements from reviewer packet. Random secret HMAC IDs, random
run order and packet order by opaque ID; reviewers receive only packet,
not mapping, terminal output or operator folder. This reduces arm
disclosure but content may reveal source differences, so not a claim
of perfect blinding. POSIX 0700 is not a Windows ACL; use a trusted
local private directory and manually distribute reviewer packet only.
No CI upload of results, no cloud model, no held-out questions.

After P2c census, for a suitable trusted local GGUF on PowerShell:
    $model = 'C:\Models\your-model.gguf'
    $hash = (Get-FileHash $model -Algorithm SHA256).Hash.ToLower()
    $ver = python -c "import importlib.metadata as m; print(m.version('llama-cpp-python'))"
    python -m validation.harbor_controlled_p2d --repo . --model $model --sha256 $hash --llama-version $ver --context 32768 --reserve 2048 --task P06 --out harbor-pilot-p06 --approval RUN_LOCAL_PUBLIC_PILOT

32768 is illustrative and likely holds the full arm. Use actual P2c
counts; do not raise context beyond available hardware or metadata.
No model/package downloads. CPU default, optional GPU layer setting.
CI uses fake completion backend only. Next: independent review intake,
reconciliation and paired analysis tools, plus actual local capacity
evidence before any live comparison. No joint approval or publication.
