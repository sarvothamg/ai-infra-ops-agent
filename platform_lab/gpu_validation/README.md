# GPU and model inference lab verification — December 29, 2026

Personal Kaggle notebook, NVIDIA Tesla T4 x2 (15,360 MiB each), NVIDIA driver 580.178.04, driver-reported CUDA 13.0. Results below are recorded from the notebook output supplied by the portfolio owner, not rerun by GitHub Actions.

| Test | Outcome | Observed result |
|---|---|---|
| NVIDIA device discovery | PASS | 2 Tesla T4 GPUs |
| CUDA matrix multiplication | PASS | 4096 × 4096 float32 finite result on each GPU; 0.4453 s GPU 0, 0.0624 s GPU 1 (single run, not a standardized benchmark) |
| Transformers inference | PASS | SmolLM2-135M-Instruct, GPU 0, nonempty response, observed 6.47 s |
| vLLM offline inference | PASS | vLLM 0.36.0, same model, GPU 1, FP16, nonempty response, observed 3.74 s |
| Runtime CI | PASS | [Docker Compose and ephemeral kind Kubernetes](https://github.com/sarvothamg/ai-infra-ops-agent/actions/runs/52616875586) |

vLLM engine initialization was reported as 13.36 seconds; model loading used about 0.25 GiB. The run used eager execution, TRITON_ATTN and a sampler fallback because FlashInfer sampling was unsupported by compute capability 7.5. The environment emitted a sitecustomize/wrapt warning and BF16-to-FP16 conversion warnings; neither prevented completion. Shutdown completed normally.

The 6.47 and 3.74 second measurements are **not directly comparable**: prompts, generation budgets and framework setup differ. No throughput, quality or concurrency claim is made. The standalone GPU and model tests are not the platform's mock API, Kubernetes GPU device plugin, or a live production model serving deployment. No employer infrastructure or data was used.

Reproduction scripts: [CUDA](gpu_smoke.py), [Transformers](transformers_smoke.py), [vLLM](vllm_smoke.py). Run on an authorized personal GPU runtime with compatible PyTorch/Transformers, and use an isolated vLLM 0.36.0 environment. Test scripts are equivalent to the notebook cells supplied for the lab, with a main guard and explicit device configuration; GitHub CI does not execute hardware tests.

```bash
python gpu_smoke.py
python transformers_smoke.py
uv venv /tmp/vllm-env
uv pip install --python /tmp/vllm-env/bin/python 'vllm==0.36.0' --torch-backend=auto
CUDA_VISIBLE_DEVICES=1 /tmp/vllm-env/bin/python vllm_smoke.py
```
