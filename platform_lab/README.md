# AI Infrastructure Platform Lab

An original, offline-first personal engineering lab extending the infrastructure advisor into a small platform for synthetic operations. **Not a production system.** The platform defaults to mock inference and synthetic GPU scheduling; an opt-in local inference adapter is available. Independent GPU and real model inference tests are documented below.

## Architecture

```mermaid
flowchart LR
  Client --> API[FastAPI + bearer roles + rate limits]
  API --> Router[Deterministic agent router]
  Router --> GPU[GPU specialist]
  Router --> K8s[Kubernetes specialist]
  Router --> VM[Virtualization specialist]
  Router --> SRE[SRE specialist]
  API --> Gateway[OpenAI-style streaming gateway]
  Gateway --> Stable[Mock stable backend]
  Gateway --> Canary[Mock canary backend]
  Gateway -. optional .-> Local[Local HTTP model server]
  API --> Scheduler[Synthetic GPU queue and reservations]
  API --> Policy[Tenant manifest generator]
  API --> Audit[(SQLite audit)]
  API --> Metrics[Prometheus metrics]
  Metrics --> Grafana[Grafana dashboard configuration]
```

| Capability | Implementation | Evidence / boundary |
|---|---|---|
| Agent orchestration | Four specialist routes, multiple handoffs, fixed read-only tools, human review | Deterministic routing, not an autonomous LLM |
| API platform | FastAPI, bearer roles, per-role rate limits, validation, SQLite audit | Local tests and HTTP smoke verified; not enterprise IAM |
| Inference serving | OpenAI-style chat response and SSE, deterministic canary selection and output word budget | Default mock responses; opt-in loopback adapter tested against HTTP fixtures and a real vLLM non-streaming request in a personal Kaggle notebook |
| GPU scheduling | Synthetic 80/40 GiB nodes, best-fit reservations, atomic rollback, queue reconsideration on release | Simulated memory; not a Kubernetes GPU scheduler |
| Kubernetes | Non-root deployment, resource/probe configuration and generated namespace, quota, default-deny network policy and read-only RBAC | Live ephemeral kind deployment and tenant objects/RBAC verified; no operator or network-policy traffic enforcement test |
| Observability | Prometheus exposition, stable labels, Grafana dashboard, optional ServiceMonitor | Prometheus target scrape and Grafana health verified in Compose |

## Run it locally

From this directory, Python 3.11+:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
export LAB_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export LAB_ADMIN_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
python -m uvicorn app:from_env --factory --host 127.0.0.1 --port 8080
```

Explore interactive OpenAPI docs at http://127.0.0.1:8080/docs. Configure tokens in the same shell for calls (or use the generated values in the docs):

```bash
curl -s http://127.0.0.1:8080/v1/ops/triage -H "Authorization: Bearer $LAB_TOKEN" -H "Content-Type: application/json" -d '{"tenant":"demo","incident":"GPU pod and HCX migration latency"}'
curl -sN http://127.0.0.1:8080/v1/chat/completions -H "Authorization: Bearer $LAB_TOKEN" -H "Content-Type: application/json" -d '{"model":"lab-model","messages":[{"role":"user","content":"synthetic test"}],"stream":true}'
curl -s http://127.0.0.1:8080/v1/gpu/jobs -H "Authorization: Bearer $LAB_ADMIN_TOKEN" -H "Content-Type: application/json" -d '{"tenant":"demo","vram_gib":40,"replicas":2}'
curl -s http://127.0.0.1:8080/v1/tenants/plan -H "Authorization: Bearer $LAB_ADMIN_TOKEN" -H "Content-Type: application/json" -d '{"name":"demo","cpu":4,"memory_gib":16,"gpus":1}'
curl -s http://127.0.0.1:8080/metrics
```

Optional Docker Compose: generate a distinct `GRAFANA_PASSWORD` in addition to both lab tokens, then `docker compose up --build`. Ports bind to localhost. Prometheus is on 9090 and Grafana on 3000. Dashboard is provisioned from the repository. Container runtime, API, Prometheus scrape and Grafana health verified in GitHub Actions.

Optional Kubernetes: in an explicitly authorized **personal** cluster only, build `ai-infra-lab:local`, load it into the cluster, create the `ai-infra-lab` namespace and `lab-tokens` Secret with your own generated values, then apply `k8s/platform.yaml`. Use a local port-forward. The separate GPU pod is an optional NVIDIA device-plugin smoke manifest, not used in the synthetic lab. ServiceMonitor requires Prometheus Operator. The main deployment was verified on ephemeral kind; the optional GPU pod and ServiceMonitor were not deployed.

## Real hardware and model validation

[GPU and inference test results and reproduction scripts](gpu_validation/README.md): two real NVIDIA Tesla T4 GPUs, CUDA computations on both, Transformers model generation and vLLM 0.36.0 offline generation on separate GPUs. Notebook output supplied by the portfolio owner; not a GitHub CI hardware test. The gateway defaults to simulated inference but its optional real vLLM route passed a separate personal lab test. The scheduler remains simulated.

## Local inference gateway extension

[Configuration, safety constraints and live smoke script](gateway/README.md). 12 additional loopback HTTP fixture tests passed. A real non-streaming gateway-to-vLLM request passed on 2026-12-29 (owner-provided notebook output). [Evidence](gateway/EVIDENCE.md).

## Verification

27 automated tests passed locally, including authentication, authorization, rate limit, agent handoffs, SSE, canary routing, GPU allocation/queue recovery, tenant isolation manifest generation, audit persistence, metric output and configuration consistency. A real local Uvicorn HTTP smoke check passed for health, triage, SSE, simulated GPU reservation and metrics. See [tests](tests/test_platform.py) for executable evidence. The mock scheduler, audit database, rate limit and queue are single-process lab design; audit is local only, memory state is lost on restart, and no TLS or tenant-specific identity enforcement is included. Use synthetic data only.

### Next validation gates
- Completed: Compose services, API, Prometheus scrape and Grafana health.
- Completed: ephemeral kind deployment, tenant policy objects and observer RBAC. NetworkPolicy traffic enforcement remains untested.
- Local model adapter passed HTTP contract and real vLLM non-streaming smoke tests; token throughput, true upstream streaming, and real canary backend remain unvalidated.
- Validate GPU-device-plugin scheduling on an authorized NVIDIA Kubernetes cluster; standalone CUDA computation already passed.

Runtime CI evidence: [Docker Compose and ephemeral Kubernetes jobs both passed](https://github.com/sarvothamg/ai-infra-ops-agent/actions/runs/52616875586). All data and infrastructure were temporary synthetic lab resources.
