import json
import tempfile
import unittest
from pathlib import Path

import yaml
from fastapi.testclient import TestClient
from app import create_app

ROOT = Path(__file__).resolve().parents[1]
R = {"Authorization": "Bearer reader-test"}
A = {"Authorization": "Bearer admin-test"}
CHAT = {"model": "lab-model", "messages": [{"role": "user", "content": "fictional test"}]}


class PlatformTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app(token="reader-test", admin_token="admin-test", rate=1000)
        self.client = TestClient(self.app)

    def tearDown(self):
        self.client.close()
        self.app.state.platform.db.close()

    def test_health(self):
        self.assertEqual(self.client.get("/healthz").json()["mode"], "simulation")

    def test_missing_token(self):
        self.assertEqual(self.client.post("/v1/chat/completions", json=CHAT).status_code, 401)

    def test_bad_token(self):
        self.assertEqual(self.client.post("/v1/chat/completions", json=CHAT, headers={"Authorization": "Bearer wrong"}).status_code, 401)

    def test_reader_cannot_plan(self):
        self.assertEqual(self.client.post("/v1/tenants/plan", json={"name":"alpha","cpu":2,"memory_gib":4,"gpus":1}, headers=R).status_code, 403)

    def test_reader_cannot_schedule(self):
        self.assertEqual(self.client.post("/v1/gpu/jobs", json={"tenant":"alpha","vram_gib":4,"replicas":1}, headers=R).status_code, 403)

    def test_multi_agent_handoffs(self):
        data = self.client.post("/v1/ops/triage", headers=R, json={"tenant":"alpha","incident":"GPU pod HCX latency"}).json()
        self.assertEqual({x["agent"] for x in data["handoffs"]}, {"gpu","kubernetes","virtualization","sre"})
        self.assertTrue(all(x["read_only"] for x in data["handoffs"]))
        self.assertFalse(data["executed_changes"])

    def test_unknown_alert_routes_to_sre(self):
        data = self.client.post("/v1/ops/triage", headers=R, json={"tenant":"alpha","incident":"unknown"}).json()
        self.assertEqual(data["handoffs"][0]["agent"], "sre")

    def test_chat_mock(self):
        data = self.client.post("/v1/chat/completions", headers=R, json=CHAT).json()
        self.assertEqual(data["object"], "chat.completion")
        self.assertTrue(data["simulation"])
        self.assertNotIn("fictional test", str(data))

    def test_stream(self):
        resp = self.client.post("/v1/chat/completions", headers=R, json=dict(CHAT, stream=True))
        self.assertIn("text/event-stream", resp.headers["content-type"])
        self.assertIn("data: [DONE]", resp.text)
        chunk = json.loads(resp.text.splitlines()[0][6:])
        self.assertEqual(chunk["object"], "chat.completion.chunk")

    def test_canary_sticky_and_distribution(self):
        state = self.app.state.platform
        self.assertEqual(state.backend("same"), state.backend("same"))
        count = sum(state.backend(str(i)) == "canary" for i in range(1000))
        self.assertTrue(150 < count < 250)

    def test_canary_boundaries(self):
        state = self.app.state.platform
        state.canary = 0
        self.assertEqual(state.backend("one"), "stable")
        state.canary = 100
        self.assertEqual(state.backend("one"), "canary")

    def test_invalid_model(self):
        self.assertEqual(self.client.post("/v1/chat/completions", headers=R, json=dict(CHAT, model="unknown")).status_code, 422)

    def test_output_budget(self):
        data = self.client.post("/v1/chat/completions", headers=R, json=dict(CHAT, max_tokens=2)).json()
        self.assertEqual(len(data["choices"][0]["message"]["content"].split()),2)

    def test_rate_limit(self):
        app = create_app(token="reader-test", admin_token="admin-test", rate=1)
        with TestClient(app) as client:
            self.assertEqual(client.post("/v1/chat/completions", headers=R, json=CHAT).status_code, 200)
            self.assertEqual(client.post("/v1/chat/completions", headers=R, json=CHAT).status_code, 429)
        app.state.platform.db.close()

    def submit(self, gib, replicas=1):
        return self.client.post("/v1/gpu/jobs", headers=A, json={"tenant":"alpha","vram_gib":gib,"replicas":replicas}).json()

    def test_gpu_best_fit(self):
        job = self.submit(30)
        self.assertEqual(job["nodes"], ["synthetic-b"])
        self.assertEqual(job["state"], "reserved")

    def test_gpu_atomic_failure(self):
        job = self.submit(50, 2)
        self.assertEqual(job["state"], "queued")
        self.assertEqual([n["free"] for n in self.app.state.platform.gpus], [80,40])

    def test_gpu_free_idempotent(self):
        job = self.submit(20)
        for _ in range(2):
            self.assertEqual(self.client.delete("/v1/gpu/jobs/"+job["id"],headers=A).status_code,200)
        self.assertEqual([n["free"] for n in self.app.state.platform.gpus], [80,40])

    def test_gpu_queue_reconciles_on_release(self):
        first = self.submit(80)
        queued = self.submit(80)
        self.assertEqual(queued["state"], "queued")
        self.client.delete("/v1/gpu/jobs/"+first["id"], headers=A)
        status = self.client.get("/v1/gpu/jobs/"+queued["id"], headers=A).json()
        self.assertEqual(status["state"], "reserved")
        self.assertEqual(status["nodes"], ["synthetic-a"])

    def test_gpu_missing(self):
        self.assertEqual(self.client.delete("/v1/gpu/jobs/nope",headers=A).status_code,404)

    def test_tenant_objects(self):
        data = self.client.post("/v1/tenants/plan", headers=A, json={"name":"team-a","cpu":4,"memory_gib":16,"gpus":2}).json()
        self.assertFalse(data["applied"])
        objects = {x["kind"]:x for x in data["objects"]}
        self.assertEqual(objects["ResourceQuota"]["spec"]["hard"]["requests.nvidia.com/gpu"], "2")
        self.assertEqual(objects["NetworkPolicy"]["spec"]["policyTypes"], ["Ingress","Egress"])
        self.assertEqual(objects["Role"]["rules"][0]["verbs"], ["get","list","watch"])
        self.assertEqual(objects["RoleBinding"]["subjects"][0]["namespace"], "lab-team-a")

    def test_invalid_tenant(self):
        self.assertEqual(self.client.post("/v1/tenants/plan", headers=A, json={"name":"../evil","cpu":1,"memory_gib":1,"gpus":0}).status_code,422)

    def test_audit_no_prompt(self):
        self.client.post("/v1/chat/completions", headers=R, json=CHAT)
        records = self.client.get("/v1/audit", headers=A).json()
        self.assertEqual(records[0]["action"], "inference")
        self.assertNotIn("fictional test", str(records))
        self.assertEqual(self.client.get("/v1/audit", headers=R).status_code,403)

    def test_audit_persists(self):
        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp)/"audit.db")
            app = create_app(path,"reader-test","admin-test")
            with TestClient(app) as client:
                client.post("/v1/chat/completions",headers=R,json=CHAT)
            app.state.platform.db.close()
            app = create_app(path,"reader-test","admin-test")
            with TestClient(app) as client:
                self.assertEqual(len(client.get("/v1/audit",headers=A).json()),1)
            app.state.platform.db.close()

    def test_metrics(self):
        self.submit(80, 2)
        body = self.client.get("/metrics").text
        self.assertIn('lab_gpu_pending_jobs 1',body)
        self.assertIn('lab_events_total{category="gpu_queued"} 1',body)

    def test_tokens_distinct(self):
        with self.assertRaises(ValueError):
            create_app(token="same",admin_token="same")

    def test_manifests(self):
        docs = list(yaml.safe_load_all((ROOT/"k8s/platform.yaml").read_text()))
        deployment = next(x for x in docs if x["kind"]=="Deployment")
        service = next(x for x in docs if x["kind"]=="Service")
        monitor = yaml.safe_load((ROOT/"k8s/servicemonitor.example.yaml").read_text())
        pod = deployment["spec"]["template"]
        self.assertEqual(pod["metadata"]["labels"],service["spec"]["selector"])
        self.assertEqual(service["metadata"]["labels"],monitor["spec"]["selector"]["matchLabels"])
        self.assertFalse(pod["spec"]["automountServiceAccountToken"])
        self.assertTrue(pod["spec"]["containers"][0]["securityContext"]["readOnlyRootFilesystem"])
        gpu = yaml.safe_load((ROOT/"k8s/gpu-pod.example.yaml").read_text())
        self.assertEqual(gpu["spec"]["containers"][0]["resources"]["limits"]["nvidia.com/gpu"],1)

    def test_dashboard_queries(self):
        dashboard = json.loads((ROOT/"observability/dashboard.json").read_text())
        metrics = self.client.get("/metrics").text
        self.assertEqual(len(dashboard["panels"]),4)
        import re
        for panel in dashboard["panels"]:
            metric = re.search(r"lab_[a-z_]+",panel["targets"][0]["expr"]).group()
            self.assertIn(metric,metrics)
        config = yaml.safe_load((ROOT/"compose.yaml").read_text())
        self.assertIn("prometheus", config["services"])

if __name__ == "__main__":
    unittest.main()
