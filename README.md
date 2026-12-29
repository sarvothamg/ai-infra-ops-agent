# Infrastructure Operations Advisor

Deduplicates fictional infrastructure alerts and provides deterministic read-only triage recommendations. No real infrastructure access or command execution.

## Run locally

Python 3.11+; standard library only.

```bash
python demo.py examples/fictional_input.json
python -m unittest discover -s tests -v
```

Fictional data only. This is a personal lab prototype, not a production integration. Extracted from the previously tested shared personal automation lab; see [source portfolio](https://github.com/sarvothamg/cloud-infrastructure-automation/tree/main/personal_ai_labs).

## Flagship extension: AI Infrastructure Platform Lab

[Explore the integrated platform, architecture and runnable tests](platform_lab/README.md). FastAPI, deterministic specialist handoffs, mock inference streaming and canary routing, synthetic GPU queue, generated Kubernetes tenant policies and monitoring configuration. **39 local platform tests and loopback HTTP smoke passed**; Docker Compose and ephemeral Kubernetes runtime passed in [GitHub Actions](https://github.com/sarvothamg/ai-infra-ops-agent/actions/runs/52616875586). Separate personal GPU tests passed on two NVIDIA T4 GPUs, including actual Transformers and vLLM offline inference. [GPU lab evidence and reproduction scripts](platform_lab/gpu_validation/README.md). The integrated API defaults to synthetic inference and GPU scheduling. [Optional local model adapter](platform_lab/gateway/README.md) implemented and verified against local HTTP fixtures (39 platform tests total); a real non-streaming gateway-to-vLLM request passed in the owner's personal Kaggle T4 notebook on 2026-12-29. [Live smoke evidence](platform_lab/gateway/EVIDENCE.md).
