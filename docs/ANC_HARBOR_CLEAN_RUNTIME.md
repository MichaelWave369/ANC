# HARBOR — clean local runtime adapter

#77 merged 35af024b7a668a43b1204c5516157e3a054918ec, 58/58 workflows passed.
Clean pilot preflight run 46548276860, artifact 15439507089.
This milestone relies on the successful workflow; artifact bytes were
not independently audited here.

The clean source pin is unchanged (9a074bf23a3edd7df1584c4c1d07ff3d43b5216e).
Prepare all 24 local syntax pilot inputs from the pinned 113-file corpus,
verify the baseline payload and recheck 18 historical rubric anchors.
No historical runner or evidence pin changed. No external graph accepted
by this runtime. Use clean graph preflight separately for those receipts.

Default local command counts actual native tokens for all 24 inputs,
without loading model weights for generation. Record the model hash,
explicit library version, renderer, platform and context/reserve.
Census arithmetic is not runtime capacity evidence. Native library
and model not exercised in CI; fake backend and pinned source tests only.

PowerShell example, from a full ANC Git checkout with historical objects,
trusted local GGUF and compatible preinstalled llama-cpp-python:
    $model = 'C:\Models\your-model.gguf'
    $hash = (Get-FileHash $model -Algorithm SHA256).Hash.ToLower()
    $ver = python -c "import importlib.metadata as m; print(m.version('llama-cpp-python'))"
    python -m validation.harbor_clean_runtime --repo . --model $model --sha256 $hash --llama-version $ver --context 32768 --reserve 2048 --out harbor-clean-census

32K is an illustrative requested context, not a prediction of full-arm
fit. The reference corpus already exceeds 139K tokens before rendering;
actual GGUF tokenization differs. Do not force higher context or
silently truncate. Only after reviewing local census, optionally run
the same command with a NEW output directory and:
    --task P06 --approval RUN_CLEAN_LOCAL_PUBLIC_PILOT

Generation holds all four arms when any fails arithmetic capacity.
No weights loaded for generation in that case. Otherwise existing
P2d fixed settings, randomized order, exact token-list input, output
cap, no retries and separated reviewer packet/operator mapping apply.
Use CPU default or explicit GPU layers; RAM/VRAM allocation may fail.
Raw renderer is not a model chat template. A stopped or invalid answer
is not repaired. A crash may leave incomplete records; missing summary
means incomplete run. Reviewer packet does not establish perfect blinding;
local OS access controls remain operator responsibility. Do not publish
private records or reviewer material. No model/package download,
payment, network endpoint, actual MuseHub scanner, human score or
confirmatory claim. No joint approval.

Next: snapshot-only distribution qualification and a real local census;
then review and feasible pilot generation, if capacity permits.
