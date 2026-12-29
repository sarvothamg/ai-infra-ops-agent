# Optional local model gateway

Default execution remains offline/synthetic. The opt-in adapter accepts only explicit HTTP loopback IP addresses and ports, rejects redirects, disables proxy routing, forwards only the validated chat payload and a separately configured upstream token, and fails closed on malformed or unreachable upstream responses. A second local server is optional for canary routing. SSE is **buffered**, not token-by-token upstream streaming.

The 12 new HTTP fixture integration tests and the 27 original platform tests passed locally (39 total). The adapter passed a real non-streaming gateway-to-vLLM smoke test in the owner's personal Kaggle notebook on 2026-12-29. [Evidence and limitations](EVIDENCE.md). The independent [GPU and vLLM offline inference lab](../gpu_validation/README.md) has passed; it is not proof of this integrated API path.

## Personal runtime only

Start a previously installed compatible vLLM environment, in one terminal on a GPU-enabled personal runtime:

```bash
CUDA_VISIBLE_DEVICES=1 vllm serve HuggingFaceTB/SmolLM2-135M-Instruct --host 127.0.0.1 --port 8000 --dtype float16 --max-model-len 512 --gpu-memory-utilization 0.5 --enforce-eager
```

Keep it running. In another terminal, from `platform_lab`, configure the gateway:

```bash
export LAB_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export LAB_ADMIN_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export LAB_INFERENCE_URL=http://127.0.0.1:8000
export LAB_INFERENCE_MODEL=HuggingFaceTB/SmolLM2-135M-Instruct
python -m uvicorn app:from_env --factory --host 127.0.0.1 --port 8080
```

In a terminal with the same generated reader token, run `python gateway/live_gateway_smoke.py` from `platform_lab`. A nonempty real upstream response with `simulation=false` must be observed before claiming live gateway validation. Optional separate upstream API key: `LAB_UPSTREAM_TOKEN` (set only when the local server is explicitly configured for it). Optional separate canary endpoint: `LAB_CANARY_URL`. Both endpoints use the configured upstream model name. Use synthetic data only. Do not expose either service externally.

## Single-cell Kaggle runner

In a fresh personal Kaggle session with Internet and GPU T4 x2 enabled, clone this repository and run `python gateway/kaggle_smoke.py` from `platform_lab`. It installs vLLM 0.36.0 in an isolated temporary environment, binds both services to loopback, uses random temporary credentials and stops its own services at exit. It requires a real GPU session; the owner ran it successfully in a personal GPU notebook (see evidence). A successful run prints `LIVE GATEWAY INFERENCE: PASSED`.
