"""Offline-first AI infrastructure engineering lab; all telemetry is synthetic."""
import hashlib
import hmac
import json
import os
import re
import sqlite3
import threading
import time
import uuid
import urllib.request
import urllib.error
from urllib.parse import urlsplit
from collections import Counter, defaultdict, deque
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

TENANT = re.compile(r"^[a-z][a-z0-9-]{0,30}[a-z0-9]$")


class Alert(BaseModel):
    incident: str = Field(min_length=1, max_length=500)
    tenant: str = Field(pattern=TENANT.pattern)


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class Completion(BaseModel):
    model: Literal["lab-model"]
    messages: list[Message] = Field(min_length=1, max_length=16)
    stream: bool = False
    max_tokens: int = Field(default=128, ge=1, le=512)


class Job(BaseModel):
    tenant: str = Field(pattern=TENANT.pattern)
    vram_gib: int = Field(ge=1, le=80)
    replicas: int = Field(ge=1, le=8)


class Tenant(BaseModel):
    name: str = Field(pattern=TENANT.pattern)
    cpu: int = Field(ge=1, le=32)
    memory_gib: int = Field(ge=1, le=128)
    gpus: int = Field(ge=0, le=8)


def tenant_objects(t: Tenant):
    name = "lab-" + t.name
    return [
        {"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": name}},
        {"apiVersion": "v1", "kind": "ResourceQuota", "metadata": {"name": "budget", "namespace": name},
         "spec": {"hard": {"requests.cpu": str(t.cpu), "requests.memory": f"{t.memory_gib}Gi",
                           "requests.nvidia.com/gpu": str(t.gpus), "pods": "20"}}},
        {"apiVersion": "networking.k8s.io/v1", "kind": "NetworkPolicy",
         "metadata": {"name": "default-deny", "namespace": name},
         "spec": {"podSelector": {}, "policyTypes": ["Ingress", "Egress"]}},
        {"apiVersion": "v1", "kind": "ServiceAccount", "metadata": {"name": "observer", "namespace": name},
         "automountServiceAccountToken": False},
        {"apiVersion": "rbac.authorization.k8s.io/v1", "kind": "Role",
         "metadata": {"name": "observer", "namespace": name},
         "rules": [{"apiGroups": [""], "resources": ["pods", "events"], "verbs": ["get", "list", "watch"]}]},
        {"apiVersion": "rbac.authorization.k8s.io/v1", "kind": "RoleBinding",
         "metadata": {"name": "observer", "namespace": name},
         "subjects": [{"kind": "ServiceAccount", "name": "observer", "namespace": name}],
         "roleRef": {"apiGroup": "rbac.authorization.k8s.io", "kind": "Role", "name": "observer"}}
    ]


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class LocalInference:
    """Opt-in loopback-only OpenAI-style upstream, with no network proxy or redirects."""
    def __init__(self, stable_url, model, canary_url=None, api_token=None, timeout=45):
        if not model or not 0 < timeout <= 120:
            raise ValueError("Configure a model name and timeout in (0, 120]")
        self.urls = {"stable": self.validate_url(stable_url)}
        if canary_url:
            self.urls["canary"] = self.validate_url(canary_url)
        self.model, self.api_token, self.timeout = model, api_token, timeout
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    @staticmethod
    def validate_url(url):
        parsed = urlsplit(url)
        if (parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "::1")
                or parsed.username or parsed.password or parsed.query or parsed.fragment
                or parsed.path not in ("", "/") or not parsed.port):
            raise ValueError("Upstream must be an explicit HTTP loopback address and port")
        return url.rstrip("/") + "/v1/chat/completions"

    def complete(self, route, body):
        payload = {"model": self.model, "messages": [m.model_dump() for m in body.messages],
                   "max_tokens": body.max_tokens, "stream": False, "temperature": 0}
        headers = {"Content-Type": "application/json"}
        if self.api_token:
            headers["Authorization"] = "Bearer " + self.api_token
        req = urllib.request.Request(self.urls[route], data=json.dumps(payload).encode(), headers=headers)
        try:
            with self.opener.open(req, timeout=self.timeout) as response:
                raw = response.read(1_048_577)
            if len(raw) > 1_048_576:
                raise ValueError("response limit")
            data = json.loads(raw)
            if not isinstance(data, dict) or data.get("object") != "chat.completion" or data.get("model") != self.model:
                raise ValueError("unexpected response")
            choice = data["choices"][0]
            reply = choice["message"]["content"]
            finish = choice["finish_reason"]
            if not isinstance(reply, str) or not reply.strip() or finish not in ("stop", "length"):
                raise ValueError("invalid completion")
            return reply, finish
        except urllib.error.HTTPError as exc:
            exc.close()
            raise HTTPException(502, "Local inference backend unavailable or invalid") from None
        except (OSError, urllib.error.URLError, ValueError, KeyError, IndexError, TypeError):
            # No upstream errors, prompts or credentials returned to caller.
            raise HTTPException(502, "Local inference backend unavailable or invalid") from None


class Platform:
    """State is process-local apart from a SQLite audit trail; no shell or cloud credentials."""
    def __init__(self, db, token, admin_token, rate=30, canary=20, inference=None):
        if not token or not admin_token or token == admin_token:
            raise ValueError("Configure distinct LAB_TOKEN and LAB_ADMIN_TOKEN")
        if not 0 <= canary <= 100 or rate < 1:
            raise ValueError("Invalid canary/rate configuration")
        self.tokens = [(hashlib.sha256(token.encode()).digest(), "reader"),
                       (hashlib.sha256(admin_token.encode()).digest(), "admin")]
        self.rate, self.canary = rate, canary
        self.inference = inference
        self.lock = threading.RLock()
        self.db = sqlite3.connect(db, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS audit (id TEXT PRIMARY KEY, timestamp REAL, role TEXT, action TEXT, outcome TEXT)")
        self.db.commit()
        self.hits = defaultdict(deque)
        self.counts = Counter()
        self.gpus = [{"node": "synthetic-a", "free": 80}, {"node": "synthetic-b", "free": 40}]
        self.jobs = {}

    def audit(self, role, action, outcome):
        with self.lock, self.db:
            self.db.execute("INSERT INTO audit VALUES (?, ?, ?, ?, ?)",
                            (uuid.uuid4().hex, time.time(), role, action, outcome))

    def auth(self, header):
        if not header or not header.startswith("Bearer "):
            raise HTTPException(401, "Bearer token required")
        digest = hashlib.sha256(header[7:].encode()).digest()
        for key, role in self.tokens:
            if hmac.compare_digest(key, digest):
                return role
        raise HTTPException(401, "Invalid token")

    def limit(self, role):
        now = time.monotonic()
        with self.lock:
            q = self.hits[role]
            while q and q[0] <= now-60:
                q.popleft()
            if len(q) >= self.rate:
                self.counts["rate_limited"] += 1
                raise HTTPException(429, "Rate limit exceeded", headers={"Retry-After": "60"})
            q.append(now)

    def triage(self, alert):
        # Explicit routing; no free-form tool execution. Tools return fictional fixtures.
        words = alert.lower()
        choices = []
        if any(w in words for w in ("gpu", "cuda", "vram", "oom")):
            choices.append(("gpu", "inspect_gpu_capacity", "Synthetic node capacity only; inspect queue and memory"))
        if any(w in words for w in ("kubernetes", "pod", "cluster", "node", "k8s")):
            choices.append(("kubernetes", "inspect_cluster", "Inspect pod events, requests and taints"))
        if any(w in words for w in ("hcx", "vmware", "migration", "vsphere")):
            choices.append(("virtualization", "inspect_migration", "Review source and destination readiness; confirm rollback"))
        if any(w in words for w in ("latency", "error", "incident", "timeout")):
            choices.append(("sre", "inspect_service_health", "Review request errors and saturation"))
        if not choices:
            choices.append(("sre", "inspect_service_health", "Collect symptoms and service health"))
        with self.lock:
            for a, _, _ in choices:
                self.counts["agent_" + a] += 1
        return {"mode": "deterministic_mock", "handoffs": [
            {"agent": a, "tool": tool, "finding": finding, "read_only": True} for a, tool, finding in choices],
            "decision": "human_review_required", "executed_changes": False}

    def backend(self, request_id):
        return "canary" if int(hashlib.sha256(request_id.encode()).hexdigest()[:8], 16) % 100 < self.canary else "stable"

    def complete(self, body, request_id):
        backend = self.backend(request_id)
        if self.inference:
            if backend not in self.inference.urls:
                backend = "stable"
            try:
                reply, finish = self.inference.complete(backend, body)
            except HTTPException:
                with self.lock:
                    self.counts["inference_error"] += 1
                raise
        else:
            words = f"Offline {backend} simulation. No model inference executed.".split()[:body.max_tokens]
            reply, finish = " ".join(words), "stop"
        with self.lock:
            self.counts["inference_" + backend] += 1
        return backend, reply, finish

    def reserve(self, gib, replicas):
        reservations = []
        for _ in range(replicas):
            eligible = [n for n in self.gpus if n["free"] >= gib]
            if not eligible:
                for n in reservations:
                    n["free"] += gib
                return []
            node = min(eligible, key=lambda x: x["free"])
            node["free"] -= gib
            reservations.append(node)
        return reservations

    def submit(self, job):
        with self.lock:
            reservations = self.reserve(job.vram_gib, job.replicas)
            jid = uuid.uuid4().hex
            result = {"id": jid, "tenant": job.tenant, "state": "reserved" if reservations else "queued",
                      "vram_gib": job.vram_gib, "replicas": job.replicas,
                      "nodes": [n["node"] for n in reservations], "simulation": True}
            self.jobs[jid] = result
            self.counts["gpu_" + result["state"]] += 1
            return result.copy()

    def release(self, jid):
        with self.lock:
            job = self.jobs.get(jid)
            if not job:
                raise HTTPException(404, "Unknown job")
            if job["state"] == "reserved":
                for node in job["nodes"]:
                    next(n for n in self.gpus if n["node"] == node)["free"] += job["vram_gib"]
            job["state"] = "released"
            # Reconsider pending jobs in arrival order; skip requests that cannot fit.
            for waiting in self.jobs.values():
                if waiting["state"] != "queued":
                    continue
                reservations = self.reserve(waiting["vram_gib"], waiting["replicas"])
                if reservations:
                    waiting["nodes"] = [n["node"] for n in reservations]
                    waiting["state"] = "reserved"
                    self.counts["gpu_reserved"] += 1
            return job.copy()

    def metrics(self):
        with self.lock:
            lines = ["# HELP lab_events_total Completed lab operations by category.",
                     "# TYPE lab_events_total counter"]
            categories = ("agent_gpu", "agent_kubernetes", "agent_virtualization", "agent_sre",
                          "inference_stable", "inference_canary", "inference_error", "gpu_reserved", "gpu_queued", "rate_limited")
            lines += [f'lab_events_total{{category="{k}"}} {self.counts[k]}' for k in categories]
            lines += ["# TYPE lab_gpu_free_gib gauge"]
            lines += [f'lab_gpu_free_gib{{node="{n["node"]}"}} {n["free"]}' for n in self.gpus]
            lines += ["# TYPE lab_gpu_pending_jobs gauge",
                      f'lab_gpu_pending_jobs {sum(j["state"] == "queued" for j in self.jobs.values())}']
            return "\n".join(lines) + "\n"


def create_app(db=":memory:", token=None, admin_token=None, rate=30, canary=20, inference=None):
    state = Platform(db, token, admin_token, rate, canary, inference)
    app = FastAPI(title="AI Infrastructure Platform Lab", version="1.0.0",
                  description="Personal infrastructure lab; optional loopback inference; no production access.")
    app.state.platform = state

    def reader(authorization: str | None = Header(default=None)):
        role = state.auth(authorization)
        state.limit(role)
        return role

    def admin(role=Depends(reader)):
        if role != "admin":
            raise HTTPException(403, "Admin token required")
        return role

    @app.get("/healthz")
    def health():
        return {"status": "ok", "mode": "simulation" if state.inference is None else "local_inference"}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics():
        return state.metrics()

    @app.post("/v1/ops/triage")
    def triage(body: Alert, role=Depends(reader)):
        result = state.triage(body.incident)
        state.audit(role, "triage", "recommended")
        return result

    @app.post("/v1/chat/completions")
    def completion(body: Completion, role=Depends(reader), x_request_id: str | None = Header(default=None, max_length=128)):
        rid = x_request_id or uuid.uuid4().hex
        try:
            backend, reply, finish_reason = state.complete(body, rid)
        except HTTPException:
            state.audit(role, "inference", "upstream_error")
            raise
        state.audit(role, "inference", backend)
        simulation = state.inference is None
        mode = "simulation" if simulation else "local_inference"
        envelope = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()), "model": body.model}
        if body.stream:
            def events():
                for delta, finish in [({"role": "assistant", "content": reply}, None), ({}, finish_reason)]:
                    data = dict(envelope, object="chat.completion.chunk",
                                choices=[{"index": 0, "delta": delta, "finish_reason": finish}])
                    yield "data: " + json.dumps(data) + "\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(events(), media_type="text/event-stream", headers={"X-Lab-Backend": backend, "X-Lab-Mode": mode, "X-Lab-Stream": "buffered"})
        return dict(envelope, object="chat.completion", simulation=simulation, backend=backend,
                    choices=[{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": finish_reason}])

    @app.post("/v1/gpu/jobs", status_code=201)
    def submit(body: Job, role=Depends(admin)):
        result = state.submit(body)
        state.audit(role, "gpu_submit", result["state"])
        return result

    @app.get("/v1/gpu/jobs/{jid}")
    def get_job(jid: str, role=Depends(admin)):
        with state.lock:
            if jid not in state.jobs:
                raise HTTPException(404, "Unknown job")
            return state.jobs[jid].copy()

    @app.delete("/v1/gpu/jobs/{jid}")
    def release(jid: str, role=Depends(admin)):
        result = state.release(jid)
        state.audit(role, "gpu_release", "released")
        return result

    @app.post("/v1/tenants/plan")
    def plan(body: Tenant, role=Depends(admin)):
        state.audit(role, "tenant_plan", "generated_only")
        return {"applied": False, "objects": tenant_objects(body)}

    @app.get("/v1/audit")
    def audit(role=Depends(admin)):
        with state.lock:
            rows = state.db.execute("SELECT timestamp, role, action, outcome FROM audit ORDER BY rowid DESC LIMIT 100").fetchall()
        return [{"timestamp": r[0], "role": r[1], "action": r[2], "outcome": r[3]} for r in rows]

    return app


def from_env():
    upstream = os.getenv("LAB_INFERENCE_URL")
    inference = None
    if upstream:
        inference = LocalInference(upstream, os.getenv("LAB_INFERENCE_MODEL"),
                                   os.getenv("LAB_CANARY_URL"), os.getenv("LAB_UPSTREAM_TOKEN"))
    elif os.getenv("LAB_CANARY_URL"):
        raise ValueError("LAB_CANARY_URL requires LAB_INFERENCE_URL")
    return create_app(os.getenv("LAB_DB", "/tmp/lab.db"), os.getenv("LAB_TOKEN"),
                      os.getenv("LAB_ADMIN_TOKEN"), int(os.getenv("LAB_RATE", "30")),
                      int(os.getenv("LAB_CANARY", "20")), inference)
