# Live gateway smoke evidence — 2026-12-29

Personal lab, not employer infrastructure or production. Evidence source: portfolio owner's Kaggle notebook output screenshot supplied in conversation on 2026-12-29. No raw screenshot, account identifiers or credentials are published.

Test runner: [kaggle_smoke.py](kaggle_smoke.py), as published at commit `e76600e5b26cb131020c16c384bc01bb6eae7ebd`. It configures an isolated vLLM 0.36.0 environment, SmolLM2-135M-Instruct, one visible GPU from the T4 x2 notebook configuration, and local FastAPI gateway. The smoke calls the gateway with a synthetic Kubernetes question, asserting a nonempty response, `simulation=false`, and `backend=stable`.

Observed output excerpt (transcribed from screenshot):

```text
vLLM local HTTP server: READY
LIVE GATEWAY INFERENCE: PASSED
CompletedProcess(..., returncode=0)
```

A generated answer about Kubernetes was displayed. A Python sitecustomize warning (`ModuleNotFoundError: No module named 'wrapt'`) and uv environment deprecation warning also appeared; the smoke finished with exit code 0. The warnings are not resolved. The model response was not assessed for factual quality.

**Scope:** one successful non-streaming gateway request in a personal GPU notebook, with real upstream model generation. This is user-provided execution evidence, not independently reproduced GPU CI. No throughput benchmark, true upstream token streaming, real canary backend, multi-GPU distributed serving, Kubernetes GPU scheduling, or production deployment was validated by this run. Default mock mode remains available.

Reproduce using the [gateway instructions](README.md).
