# Infrastructure Operations Advisor

Deduplicates fictional infrastructure alerts and provides deterministic read-only triage recommendations. No real infrastructure access or command execution.

## Run locally

Python 3.11+; standard library only.

```bash
python demo.py examples/fictional_input.json
python -m unittest discover -s tests -v
```

Fictional data only. This is a personal lab prototype, not a production integration. Extracted from the previously tested shared personal automation lab; see [source portfolio](https://github.com/sarvothamg/cloud-infrastructure-automation/tree/main/personal_ai_labs).
