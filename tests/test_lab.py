import json, unittest
from pathlib import Path
from lab import *
from demo import run
DATA=json.loads(Path("examples/fictional_input.json").read_text())
class TestLab(unittest.TestCase):
    def test_triage(self):
        t=infra_triage(DATA["events"]);self.assertEqual(t[0]["count"],2);self.assertTrue(all(x["execution"]=="none" for x in t))
    def test_unknown_triage(self):
        self.assertEqual(infra_triage([{"host":"lab","event":"unknown"}])[0]["priority"],"P3")
    def test_demo(self):
        before=json.dumps(DATA,sort_keys=True)
        self.assertIsNotNone(run(DATA))
        self.assertEqual(json.dumps(DATA,sort_keys=True),before)
