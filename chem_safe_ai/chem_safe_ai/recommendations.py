"""Safety messages derived from observed conditions and the model prediction.

Critical inputs (gas detected, critical temperature/pressure) ALWAYS produce a
precautionary message, independent of the predicted risk category.
These messages are general guidance for an educational tool; in a real plant,
follow your site's approved emergency procedures.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping

CRITICAL, WARNING, INFO = "critical", "warning", "info"

EMERGENCY_NOTE = "Follow your site's approved emergency response procedures."

# Normal / safe state for every observable input
SAFE_STATES = {
    "Temperature": "Normal",
    "Pressure": "Normal",
    "GasLeakage": "Not Detected",
    "Ventilation": "Good",
    "EquipmentCondition": "Good",
}


def get_hazard_summary(evidence: Mapping[str, str]) -> List[Dict[str, str]]:
    """List observed hazardous conditions (anything not in its safe state)."""
    hazards = []
    for var, safe in SAFE_STATES.items():
        state = evidence.get(var)
        if state is None or state == safe:
            continue
        severe = state in ("Critical", "Detected")
        hazards.append({
            "variable": var,
            "state": state,
            "severity": CRITICAL if severe else WARNING,
        })
    return hazards


def has_critical_input(evidence: Mapping[str, str]) -> bool:
    return (
        evidence.get("GasLeakage") == "Detected"
        or evidence.get("Temperature") == "Critical"
        or evidence.get("Pressure") == "Critical"
    )


def generate_recommendations(evidence: Mapping[str, str], predicted_category: str) -> List[Dict[str, Any]]:
    """Return a list of ``{level, title, message}`` dicts, most severe first."""
    recs: List[Dict[str, Any]] = []
    gas = evidence.get("GasLeakage") == "Detected"
    poor_vent = evidence.get("Ventilation") == "Poor"

    if gas:
        msg = ("Gas leakage detected. Treat as a real hazard: eliminate ignition sources, "
               "alert personnel, and isolate the source only if it is safe to do so. ")
        if poor_vent:
            msg += "Ventilation is poor, so gas may accumulate quickly - consider evacuating the affected area. "
        recs.append({"level": CRITICAL, "title": "Gas leakage detected", "message": msg + EMERGENCY_NOTE})
    if evidence.get("Temperature") == "Critical":
        recs.append({"level": CRITICAL, "title": "Critical temperature",
                     "message": "Temperature is at a critical level. Initiate the approved cooling / shutdown "
                                "procedure and notify the shift supervisor. " + EMERGENCY_NOTE})
    if evidence.get("Pressure") == "Critical":
        recs.append({"level": CRITICAL, "title": "Critical pressure",
                     "message": "Pressure is at a critical level. Check relief and safety valves, reduce "
                                "feed or load per procedure, and notify the shift supervisor. " + EMERGENCY_NOTE})

    if evidence.get("Temperature") == "High":
        recs.append({"level": WARNING, "title": "Elevated temperature",
                     "message": "Temperature is high. Increase monitoring and verify cooling systems."})
    if evidence.get("Pressure") == "High":
        recs.append({"level": WARNING, "title": "Elevated pressure",
                     "message": "Pressure is high. Increase monitoring and inspect pressure-relief devices."})
    if poor_vent and not gas:
        recs.append({"level": WARNING, "title": "Poor ventilation",
                     "message": "Ventilation is poor. Restore airflow and check extraction fans and ducts "
                                "before leaks or vapours can build up."})
    elif poor_vent and gas:
        recs.append({"level": WARNING, "title": "Poor ventilation with gas present",
                     "message": "Restore ventilation only if it can be done safely and per procedure."})
    if evidence.get("EquipmentCondition") == "Faulty":
        recs.append({"level": WARNING, "title": "Faulty equipment",
                     "message": "Equipment is reported faulty. Request inspection by qualified maintenance "
                                "staff and consider isolating the equipment."})

    category_msgs = {
        "High": "The model assigns its highest probability to HIGH risk. Escalate to qualified safety "
                "personnel and review operating conditions immediately.",
        "Medium": "The model assigns its highest probability to MEDIUM risk. Increase monitoring and "
                  "plan corrective actions for the conditions listed above.",
        "Low": "The model assigns its highest probability to LOW risk. Continue routine monitoring.",
    }
    level = {"High": CRITICAL, "Medium": WARNING, "Low": INFO}.get(predicted_category, INFO)
    recs.append({"level": level, "title": f"Most probable category: {predicted_category}",
                 "message": category_msgs.get(predicted_category,
                                              "Unrecognised category; review inputs manually.")})
    order = {CRITICAL: 0, WARNING: 1, INFO: 2}
    return sorted(recs, key=lambda r: order[r["level"]])
