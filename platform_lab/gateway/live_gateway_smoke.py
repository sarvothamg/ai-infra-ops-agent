"""Opt-in actual loopback gateway smoke, against a separately running vLLM server."""
import json
import os
import urllib.request

def main():
    token = os.environ["LAB_TOKEN"]
    base = "http://127.0.0.1:8080"
    req = urllib.request.Request(base+"/v1/chat/completions",
        data=json.dumps({"model":"lab-model","messages":[{"role":"user","content":"What is Kubernetes?"}],"max_tokens":64}).encode(),
        headers={"Authorization":"Bearer "+token,"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=90) as response:
        data=json.load(response)
    assert data["simulation"] is False
    assert data["backend"] == "stable"
    assert data["choices"][0]["message"]["content"].strip()
    print("LIVE GATEWAY INFERENCE: PASSED")
    print(data["choices"][0]["message"]["content"])

if __name__ == "__main__":
    main()
