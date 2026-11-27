"""Monitoring: compare each metric with its thresholds (config/monitoring.yml) and return a
traffic light with the escalation it triggers."""
from __future__ import annotations

from pathlib import Path

import yaml

ESCALATION = {"green": "none", "amber": "head of risk methodology, within one business day",
              "red": "CRO the same day; Risk Committee"}


def load(path: Path | str = Path(__file__).resolve().parents[1] / "config" / "monitoring.yml") -> dict:
    return yaml.safe_load(Path(path).read_text())["metrics"]


def status(value: float, rule: dict) -> str:
    if "red_below" in rule:
        return "red" if value < rule["red_below"] else ("amber" if value < rule["amber_below"] else "green")
    return "red" if value >= rule["red"] else ("amber" if value >= rule["amber"] else "green")


def report(values: dict, rules: dict | None = None) -> list[dict]:
    rules = rules or load()
    out = []
    for k, v in values.items():
        s = status(v, rules[k])
        out.append({"metric": k, "value": v, "status": s, "escalation": ESCALATION[s], "description": rules[k]["description"]})
    return out
