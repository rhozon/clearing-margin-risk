from ccp import monitor


def test_thresholds_and_escalation():
    rules = monitor.load()
    assert monitor.status(4, rules["var_breaches_last_250"]) == "green"
    assert monitor.status(6, rules["var_breaches_last_250"]) == "amber"
    assert monitor.status(12, rules["var_breaches_last_250"]) == "red"
    assert monitor.status(0.995, rules["margin_coverage"]) == "green"
    assert monitor.status(0.98, rules["margin_coverage"]) == "red"
    rep = monitor.report({"kupiec_p": 0.03}, rules)
    assert rep[0]["status"] == "amber" and "one business day" in rep[0]["escalation"]
