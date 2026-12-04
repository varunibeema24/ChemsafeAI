import pytest

import bayesian_model as bm
import database as db
import recommendations as rec
import report_generator as rg

EV1 = {"Temperature": "Critical", "Pressure": "High", "GasLeakage": "Detected",
       "Ventilation": "Poor", "EquipmentCondition": "Faulty"}
EV2 = {"Temperature": "Normal", "Pressure": "Normal", "GasLeakage": "Not Detected",
       "Ventilation": "Good", "EquipmentCondition": "Good"}


@pytest.fixture
def dbp(tmp_path):
    p = tmp_path / "test.db"
    db.init_db(p)
    return p


def make(ev, dbp, ts=None):
    res = bm.predict_accident_risk(ev)
    recs = rec.generate_recommendations(ev, res["predicted_category"])
    return db.save_assessment(res, recs, dbp, timestamp=ts), res, recs


def test_empty_database(dbp):
    assert db.count_assessments(dbp) == 0
    assert db.get_latest_assessment(dbp) is None
    assert db.list_assessments(dbp) == []
    assert db.category_distribution(dbp) == {"Low": 0, "Medium": 0, "High": 0}


def test_save_and_retrieve_round_trip(dbp):
    aid, res, recs = make(EV1, dbp, "2026-10-01 10:00:00")
    row = db.get_assessment(aid, dbp)
    assert row["id"] == aid and row["timestamp"] == "2026-10-01 10:00:00"
    assert (row["temperature"], row["pressure"], row["gas_leakage"], row["ventilation"],
            row["equipment_condition"]) == ("Critical", "High", "Detected", "Poor", "Faulty")
    assert row["low_probability"] == pytest.approx(res["low_probability"])
    assert row["medium_probability"] == pytest.approx(res["medium_probability"])
    assert row["high_probability"] == pytest.approx(res["high_probability"])
    assert row["predicted_category"] == res["predicted_category"]
    assert row["recommendations"] == recs
    assert db.get_assessment(9999, dbp) is None


def test_ids_increment_and_latest(dbp):
    a, _, _ = make(EV1, dbp, "2026-10-01 10:00:00")
    b, _, _ = make(EV2, dbp, "2026-10-02 10:00:00")
    assert b == a + 1 and db.count_assessments(dbp) == 2
    assert db.get_latest_assessment(dbp)["id"] == b
    assert db.format_assessment_id(b) == "CSA-00002"


def test_filtering(dbp):
    make(EV1, dbp, "2026-10-01 10:00:00")
    make(EV2, dbp, "2026-10-05 09:00:00")
    assert [r["predicted_category"] for r in db.list_assessments(dbp, categories=["High"])] == ["High"]
    assert len(db.list_assessments(dbp, date_from="2026-10-03")) == 1
    assert len(db.list_assessments(dbp, date_to="2026-10-01")) == 1
    assert len(db.list_assessments(dbp, inputs={"GasLeakage": ["Detected"]})) == 1
    assert len(db.list_assessments(dbp, inputs={"Ventilation": ["Good", "Poor"]})) == 2
    assert db.list_assessments(dbp, categories=["Medium"]) == []
    assert sum(db.category_distribution(dbp).values()) == 2
    with pytest.raises(ValueError):
        db.list_assessments(dbp, inputs={"Bogus": ["x"]})


def test_incomplete_assessment_rejected(dbp):
    res = bm.predict_accident_risk({"GasLeakage": "Detected"})
    with pytest.raises(ValueError):
        db.save_assessment(res, [], dbp)


def test_csv_export_contains_real_values(dbp):
    aid, res, _ = make(EV1, dbp)
    csv_text = rg.records_to_csv(db.list_assessments(dbp))
    assert "CSA-00001" in csv_text and f"{res['high_probability']:.6f}" in csv_text
    assert csv_text.splitlines()[0].startswith("Assessment ID,Timestamp")


def test_pdf_export_is_valid_pdf(dbp):
    make(EV1, dbp)
    assert rg.records_to_pdf(db.list_assessments(dbp))[:5] == b"%PDF-"
