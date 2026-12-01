# Local / campus LLM discovery for OpenCode

Status: **partially investigated; blocked on cluster access. No deployment claimed.**

This file records only things that were actually observed. It is not a claim that a
campus inference service does or does not exist.

## What was checked (this session, local workstation)

| Check | Result |
| --- | --- |
| OpenCode config (`%USERPROFILE%\.config\opencode\opencode.json`) | `model = opencode/deepseek-v4.1-flash-free`; no custom provider defined |
| OpenCode custom providers | none configured |
| Local Ollama | installed, v0.40.8, service starts on demand |
| Local Ollama models | `smollm2:135m` only (270 MB) |
| Local vLLM / llama.cpp / SGLang / LM Studio | not installed |
| Repository docs mentioning a campus LLM endpoint | none found (HPC guide covers compute only) |

`smollm2:135m` is not a viable agentic coding model: 135 M parameters, weak tool-call
reliability, and no meaningful multi-file editing. It must not be used to edit the
research repository.

## What could not be checked from this session

The 95-model equal-budget grid was executed on the local workstation CPU, so the
cluster was not used in this session. The following remain **unverified** and should be
checked by the account holder, on the cluster, before any deployment decision:

```bash
# 1. Is a shared inference service documented or running?
module avail 2>&1 | grep -iE 'vllm|ollama|llama|sglang|tgi'
ls /opt /srv 2>/dev/null            # only world-readable locations
# 2. Are open-weight coding models already cached for this account?
du -sh ~/.cache/huggingface/hub 2>/dev/null
ls ~/.cache/huggingface/hub 2>/dev/null | head
# 3. Is an OpenAI-compatible endpoint advertised by campus IT / HPC admin?
#    (check the official portal; do not port-scan the campus network)
```

Do **not** scan internal networks, probe arbitrary hosts, or read other users'
directories. A shared service, if it exists, must be documented by IT/HPC, not
discovered by probing.

## Assessment of the realistic options

| Option | Feasibility | Notes |
| --- | --- | --- |
| Existing campus OpenAI-compatible endpoint | unknown | Preferred if IT documents one |
| Cached model served by vLLM/SGLang on 48 GB MIG | plausible, unverified | Needs a cached checkpoint and an authorised GPU job |
| Quantised 20B-class model on 24 GB MIG | plausible, unverified | 4-bit weights ≈ 12–14 GB; KV cache for 16–32K context must fit |
| Local Ollama on the workstation | not viable | only a 135 M model is installed; CPU-only |
| H200 | **not authorised** for this account | `AGENTS.md` and `STATE.md` record course QoS, 48 GB MIG, no H200 |

Mixture-of-experts models must fit **total** weights, not active parameters. For
example a 30B-A3B model still needs ~17–19 GB at 4-bit plus KV cache and runtime
overhead, which is tight but plausible on a 48 GB slice and not on a 24 GB slice at
32K context.

## If a deployment is authorised later

Minimal, reversible shape (no secrets committed):

```bash
# inside an authorised GPU allocation, never the login node
python -m vllm.entrypoints.openai.api_server \
  --model <cached-checkpoint> --served-model-name local-coder \
  --max-model-len 32768 --gpu-memory-utilization 0.90 \
  --api-key "$LOCAL_LLM_KEY" --host 127.0.0.1 --port 8000
# from the workstation
ssh -N -L 8000:127.0.0.1:8000 <user>@10.1.45.201
```

```jsonc
// ~/.config/opencode/opencode.json  (add a provider; keep the existing default)
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "local": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Plaksha local",
      "options": { "baseURL": "http://127.0.0.1:8000/v1", "apiKey": "{env:LOCAL_LLM_KEY}" },
      "models": { "local-coder": { "name": "local-coder", "tool_call": true } }
    }
  }
}
```

Acceptance tests before letting it touch the repository (a hello-world completion
proves nothing): model listing, streaming, one tool call, read a file, edit a scratch
file, run `pytest -q` on a scratch project, recover from a failing tool call, and a
3–5 step multi-file change. Only then point it at `phantom-jam-gns`.

## Bottom line

No verified campus-hosted model was found, and nothing was deployed. Research
completion did **not** depend on this: the missing equal-budget experiment was run on
CPU instead. The local Ollama install is not usable for agentic work.
