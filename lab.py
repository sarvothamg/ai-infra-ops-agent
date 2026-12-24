"""Standalone fictional offline personal lab."""
from collections import Counter
def infra_triage(events):
    """Read-only event classification; recommendations never execute commands."""
    rules = {"disk_full":("P1","Inspect usage and approved retention policy"),
             "service_down":("P1","Verify service health and escalation path"),
             "certificate_expiring":("P2","Confirm expiry and schedule approved renewal"),
             "cpu_high":("P2","Check duration and capacity trends")}
    grouped = Counter((str(x["host"]), str(x["event"])) for x in events)
    result=[]
    for (host,event),count in sorted(grouped.items()):
        priority,action=rules.get(event,("P3","Collect more evidence"))
        result.append({"host":host,"event":event,"count":count,"priority":priority,"recommendation":action,"execution":"none"})
    return sorted(result,key=lambda x:(x["priority"],-x["count"],x["host"],x["event"]))
