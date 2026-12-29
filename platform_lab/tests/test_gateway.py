"""HTTP loopback integration contract; no real model or external traffic."""
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from fastapi.testclient import TestClient
from app import LocalInference, create_app

MODEL = "local-model"
CHAT = {"model":"lab-model","messages":[{"role":"user","content":"synthetic prompt"}],"max_tokens":16}
READER = {"Authorization":"Bearer reader-test"}

class Upstream(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.received.append((self.path, body, self.headers.get("Authorization")))
        status, value = self.server.result
        self.send_response(status)
        if status == 302:
            self.send_header("Location", "http://127.0.0.1:9")
        self.send_header("Content-Type","application/json")
        self.end_headers()
        self.wfile.write(json.dumps(value).encode())

def fixture(content="actual upstream fixture"):
    return {"object":"chat.completion","model":MODEL,"choices":[{"message":{"content":content},"finish_reason":"length"}]}

class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.servers = []
        self.stable = self.server()
        self.canary = self.server()

    def server(self):
        server = ThreadingHTTPServer(("127.0.0.1",0), Upstream)
        server.received = []
        server.result = (200, fixture())
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        self.servers.append((server,th))
        return server

    def tearDown(self):
        for server, th in self.servers:
            server.shutdown()
            server.server_close()
            th.join()

    def url(self,s):
        return "http://127.0.0.1:"+str(s.server_port)

    def app(self, canary=0, enable_canary=True):
        backend = LocalInference(self.url(self.stable),MODEL,self.url(self.canary) if enable_canary else None,"upstream-test")
        return create_app(token="reader-test",admin_token="admin-test",canary=canary,inference=backend)

    def run_request(self, app, body=CHAT, headers=READER):
        with TestClient(app) as client:
            return client.post("/v1/chat/completions",json=body,headers=headers)

    def test_real_contract_and_token_isolation(self):
        result = self.run_request(self.app())
        self.assertEqual(result.status_code,200)
        data = result.json()
        self.assertFalse(data["simulation"])
        self.assertEqual(data["choices"][0]["message"]["content"], "actual upstream fixture")
        self.assertEqual(data["choices"][0]["finish_reason"],"length")
        path, body, auth = self.stable.received[0]
        self.assertEqual(path,"/v1/chat/completions")
        self.assertEqual(body["model"],MODEL)
        self.assertEqual(body["messages"], CHAT["messages"])
        self.assertEqual(body["max_tokens"],16)
        self.assertEqual(auth,"Bearer upstream-test")

    def test_canary(self):
        result = self.run_request(self.app(100))
        self.assertEqual(result.json()["backend"],"canary")
        self.assertEqual(len(self.canary.received),1)
        self.assertFalse(self.stable.received)

    def test_no_canary_routes_stable(self):
        result = self.run_request(self.app(100,False))
        self.assertEqual(result.json()["backend"],"stable")

    def test_buffered_sse_explicit(self):
        result = self.run_request(self.app(),dict(CHAT,stream=True))
        self.assertEqual(result.headers["x-lab-mode"],"local_inference")
        self.assertEqual(result.headers["x-lab-stream"],"buffered")
        self.assertIn("actual upstream fixture",result.text)
        self.assertIn('"finish_reason": "length"',result.text)
        self.assertIn("data: [DONE]",result.text)

    def test_no_unauthorized_upstream(self):
        result = self.run_request(self.app(),headers={})
        self.assertEqual(result.status_code,401)
        self.assertFalse(self.stable.received)

    def test_failure_is_not_simulated_success(self):
        self.stable.result=(503,{"error":"private upstream detail"})
        result=self.run_request(self.app())
        self.assertEqual(result.status_code,502)
        self.assertNotIn("private upstream detail",result.text)

    def test_redirect_denied(self):
        self.stable.result=(302,{})
        self.assertEqual(self.run_request(self.app()).status_code,502)

    def test_bad_response(self):
        self.stable.result=(200,{"choices":[]})
        self.assertEqual(self.run_request(self.app()).status_code,502)

    def test_nonobject_response(self):
        self.stable.result=(200,[])
        self.assertEqual(self.run_request(self.app()).status_code,502)

    def test_wrong_model(self):
        self.stable.result=(200,dict(fixture(),model="other"))
        self.assertEqual(self.run_request(self.app()).status_code,502)

    def test_disallow_nonloopback(self):
        for url in ["https://example.com:443","http://localhost:8080","http://127.0.0.1:8080/evil","http://127.0.0.1:8080/?token=x","http://user@127.0.0.1:8080"]:
            with self.subTest(url=url),self.assertRaises(ValueError):
                LocalInference(url,MODEL)

    def test_error_audit_and_metric(self):
        self.stable.result=(503,{})
        app=self.app()
        with TestClient(app) as client:
            self.assertEqual(client.get("/healthz").json()["mode"],"local_inference")
            self.assertEqual(client.post("/v1/chat/completions",headers=READER,json=CHAT).status_code,502)
            self.assertIn('lab_events_total{category="inference_error"} 1',client.get("/metrics").text)
            records=client.get("/v1/audit",headers={"Authorization":"Bearer admin-test"}).json()
            self.assertEqual(records[0]["outcome"],"upstream_error")
            self.assertNotIn("synthetic prompt",str(records))

if __name__=="__main__":
    unittest.main()
