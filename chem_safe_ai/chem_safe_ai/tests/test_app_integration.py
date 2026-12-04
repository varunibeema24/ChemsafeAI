"""Frontend checks: the UI must display backend results, never hardcoded predictions."""
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import bayesian_model as bm
import database as db

APP = str(Path(__file__).resolve().parent.parent / "app.py")
EVIDENCE = {"Temperature": "High", "Pressure": "Critical", "GasLeakage": "Detected",
            "Ventilation": "Poor", "EquipmentCondition": "Faulty"}


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEMSAFE_DB_PATH", str(tmp_path / "ui.db"))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    return at


def assess(at, evidence):
    at.radio(key="nav").set_value("Risk Assessment").run()
    for var, state in evidence.items():
        at.radio(key=f"in_{var}").set_value(state)
    next(b for b in at.button if b.label == "Assess Risk").click()
    at.run()
    assert not at.exception
    return at


def metrics(at):
    return {m.label: m.value for m in at.metric}


def test_every_page_renders(app):
    from app import PAGES  # noqa: F401  (import check only)
    for page in ["Overview Dashboard", "Risk Assessment", "Bayesian Network Explorer",
                 "Probability Tables", "Assessment History", "Reports"]:
        app.radio(key="nav").set_value(page).run()
        assert not app.exception, page


def test_displayed_probabilities_equal_inference_output(app):
    assess(app, EVIDENCE)
    expected = bm.predict_accident_risk(EVIDENCE)
    m = metrics(app)
    assert m["Low risk"] == f"{expected['low_probability']:.1%}"
    assert m["Medium risk"] == f"{expected['medium_probability']:.1%}"
    assert m["High risk"] == f"{expected['high_probability']:.1%}"
    assert app.session_state["current"]["predicted_category"] == expected["predicted_category"]


def test_ui_shows_whatever_backend_returns(app, monkeypatch):
    """Patch the backend with sentinel values: the UI must display exactly those."""
    def fake(evidence):
        return {"low_probability": 0.123, "medium_probability": 0.211, "high_probability": 0.666,
                "predicted_category": "High", "evidence": dict(evidence),
                "model_status": {"valid": True}, "intermediate_posteriors": {}}
    monkeypatch.setattr(bm, "predict_accident_risk", fake)
    assess(app, EVIDENCE)
    assert metrics(app) == {"Low risk": "12.3%", "Medium risk": "21.1%", "High risk": "66.6%"}


def test_changing_inputs_changes_displayed_results(app):
    assess(app, EVIDENCE)
    first = metrics(app)
    assess(app, {"Temperature": "Normal", "Pressure": "Normal", "GasLeakage": "Not Detected",
                 "Ventilation": "Good", "EquipmentCondition": "Good"})
    assert metrics(app) != first


def test_critical_input_shows_precaution_in_ui(app):
    assess(app, {**EVIDENCE, "Temperature": "Normal", "Pressure": "Normal"})
    page_text = " ".join(m.value for m in app.markdown)
    assert "Gas leakage detected" in page_text


# Replace the old test_save_button_persists_to_sqlite in tests/test_app_integration.py with this:
def test_assess_risk_autosaves_to_sqlite(app):
    assert db.count_assessments() == 0
    assess(app, EVIDENCE)
    expected = bm.predict_accident_risk(EVIDENCE)
    rows = db.list_assessments()
    assert len(rows) == 1
    assert rows[0]["predicted_category"] == expected["predicted_category"]
    assert rows[0]["high_probability"] == pytest.approx(expected["high_probability"])
    # a plain rerun must NOT create a duplicate row
    app.run()
    assert db.count_assessments() == 1


def test_app_source_has_no_hardcoded_or_random_predictions():
    src = Path(APP).read_text()
    assert "predict_accident_risk(" in src
    assert not re.search(r"\b(import random|from random|np\.random|numpy\.random)\b", src)
    # no literal probability assignments such as low_probability = 0.2
    assert not re.search(r"(low|medium|high)_probability\"?\]?\s*[:=]\s*0?\.\d", src)
