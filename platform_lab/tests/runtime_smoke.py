"""Live local/CI HTTP verification using synthetic inputs only."""
import json
import os
import time
import urllib.request

BASE = "http://127.0.0.1:8080"


def fetch(path, data=None, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    req = urllib.request.Request(BASE + path, data=json.dumps(data).encode() if data is not None else None, headers=headers)
    with urllib.request.urlopen(req, timeout=10) as result:
        return result.read()


if __name__ == "__main__":
    for attempt in range(60):
        try:
            assert json.loads(fetch("/healthz"))["mode"] == "simulation"
            break
        except (OSError, ValueError):
            time.sleep(2)
    else:
        raise RuntimeError("API health check failed")
    reader, admin = os.environ["LAB_TOKEN"], os.environ["LAB_ADMIN_TOKEN"]
    triage = json.loads(fetch("/v1/ops/triage", {"tenant": "demo", "incident": "gpu pod hcx latency"}, reader))
    assert len(triage["handoffs"]) == 4
    chat = fetch("/v1/chat/completions", {"model": "lab-model", "messages": [{"role": "user", "content": "fictional"}], "stream": True}, reader)
    assert b"data: [DONE]" in chat
    gpu = json.loads(fetch("/v1/gpu/jobs", {"tenant": "demo", "vram_gib": 10, "replicas": 1}, admin))
    assert gpu["state"] == "reserved"
    assert b"lab_gpu_free_gib" in fetch("/metrics")
    print("PASS: health, triage, SSE mock inference, synthetic GPU reservation, metrics")
