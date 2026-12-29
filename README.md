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

[Explore the integrated platform, architecture and runnable tests](platform_lab/README.md). FastAPI, deterministic specialist handoffs, mock inference streaming and canary routing, synthetic GPU queue, generated Kubernetes tenant policies and monitoring configuration. **27 local tests and loopback HTTP smoke passed**; actual GPU, cluster, model inference and container deployment remain unverified.
