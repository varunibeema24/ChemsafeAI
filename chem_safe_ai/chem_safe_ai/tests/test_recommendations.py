import pytest

import bayesian_model as bm
import recommendations as rec

NORMAL = {"Temperature": "Normal", "Pressure": "Normal", "GasLeakage": "Not Detected",
          "Ventilation": "Good", "EquipmentCondition": "Good"}


def recs_for(ev):
    return rec.generate_recommendations(ev, bm.predict_accident_risk(ev)["predicted_category"])


def levels(recs):
    return [r["level"] for r in recs]


def test_normal_conditions_have_no_alerts():
    recs = recs_for(NORMAL)
    assert levels(recs) == ["info"]
    assert rec.get_hazard_summary(NORMAL) == []


@pytest.mark.parametrize("var,state", [("GasLeakage", "Detected"), ("Temperature", "Critical"),
                                       ("Pressure", "Critical")])
def test_critical_inputs_trigger_critical_message(var, state):
    ev = {**NORMAL, var: state}
    assert rec.has_critical_input(ev)
    recs = rec.generate_recommendations(ev, "Low")  # even if the category were Low
    assert recs[0]["level"] == "critical"
    assert "emergency" in recs[0]["message"].lower()


def test_gas_with_poor_ventilation_escalates():
    recs = recs_for({**NORMAL, "GasLeakage": "Detected", "Ventilation": "Poor"})
    gas = next(r for r in recs if r["title"] == "Gas leakage detected")
    assert "evacuat" in gas["message"].lower()


def test_warning_level_conditions():
    recs = recs_for({**NORMAL, "Ventilation": "Poor", "EquipmentCondition": "Faulty", "Pressure": "High"})
    titles = {r["title"] for r in recs}
    assert {"Poor ventilation", "Faulty equipment", "Elevated pressure"} <= titles
    assert "critical" not in [r["level"] for r in recs if r["title"] in titles]


def test_category_message_matches_prediction_and_order():
    for cat in ("Low", "Medium", "High"):
        recs = rec.generate_recommendations(NORMAL, cat)
        assert recs[-1]["title"].endswith(cat)
    recs = recs_for({"Temperature": "Critical", "Pressure": "High", "GasLeakage": "Detected",
                     "Ventilation": "Poor", "EquipmentCondition": "Faulty"})
    order = {"critical": 0, "warning": 1, "info": 2}
    assert [order[l] for l in levels(recs)] == sorted(order[l] for l in levels(recs))


def test_hazard_summary_lists_only_abnormal_inputs():
    hz = rec.get_hazard_summary({**NORMAL, "Temperature": "High", "GasLeakage": "Detected"})
    assert {(h["variable"], h["severity"]) for h in hz} == {("Temperature", "warning"), ("GasLeakage", "critical")}
