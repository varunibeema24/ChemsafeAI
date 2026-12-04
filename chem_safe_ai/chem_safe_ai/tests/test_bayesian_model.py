import itertools
import math

import networkx as nx
import pytest

import bayesian_model as bm

NORMAL = {"Temperature": "Normal", "Pressure": "Normal", "GasLeakage": "Not Detected",
          "Ventilation": "Good", "EquipmentCondition": "Good"}
WORST = {"Temperature": "Critical", "Pressure": "Critical", "GasLeakage": "Detected",
         "Ventilation": "Poor", "EquipmentCondition": "Faulty"}


@pytest.fixture(scope="module")
def model():
    return bm.get_model()


# 1
def test_expected_nodes_exist(model):
    expected = {"Temperature", "Pressure", "EquipmentStress", "GasLeakage", "Ventilation",
                "GasAccumulation", "EquipmentCondition", "AccidentRisk"}
    assert set(model.nodes()) == expected


# 2
def test_expected_edges_exist(model):
    expected = {("Temperature", "EquipmentStress"), ("Pressure", "EquipmentStress"),
                ("EquipmentCondition", "EquipmentStress"), ("GasLeakage", "GasAccumulation"),
                ("Ventilation", "GasAccumulation"), ("EquipmentStress", "AccidentRisk"),
                ("GasAccumulation", "AccidentRisk")}
    assert set(model.edges()) == expected


# 3
def test_network_is_acyclic(model):
    assert nx.is_directed_acyclic_graph(nx.DiGraph(model.edges()))


# 4
def test_every_node_has_valid_cpd_matching_structure(model):
    for node in model.nodes():
        cpd = model.get_cpds(node)
        assert cpd is not None, f"{node} has no CPD"
        assert cpd.variable == node
        assert list(cpd.state_names[node]) == bm.STATES[node]
        assert set(cpd.variables[1:]) == set(model.predecessors(node))
        expected_cols = math.prod(len(bm.STATES[p]) for p in cpd.variables[1:])
        assert cpd.get_values().shape == (len(bm.STATES[node]), expected_cols)


# 5
def test_model_passes_check_model(model):
    assert model.check_model() is True
    status = bm.get_model_status()
    assert status["valid"] and status["is_dag"] and status["cpds"] == 8


# 6
def test_cpds_are_normalised(model):
    for node in model.nodes():
        cols = model.get_cpds(node).get_values().sum(axis=0)
        assert cols == pytest.approx(1.0, abs=1e-9), node
        assert (model.get_cpds(node).get_values() >= 0).all()


# 7, 8
def test_inference_returns_all_categories_and_sums_to_one():
    r = bm.predict_accident_risk(WORST)
    probs = [r["low_probability"], r["medium_probability"], r["high_probability"]]
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert sum(probs) == pytest.approx(1.0, abs=1e-6)
    for key in ("evidence", "model_status", "predicted_category"):
        assert key in r
    assert r["model_status"]["valid"] is True


def test_predicted_category_is_argmax_of_posterior():
    for ev in (NORMAL, WORST, {"GasLeakage": "Detected"}):
        r = bm.predict_accident_risk(ev)
        post = {"Low": r["low_probability"], "Medium": r["medium_probability"], "High": r["high_probability"]}
        assert r["predicted_category"] == max(post, key=post.get)


def _brute_force_posterior(model, evidence):
    """Independent check: enumerate the full joint distribution from the CPDs."""
    names = list(bm.STATES)
    totals = {s: 0.0 for s in bm.STATES["AccidentRisk"]}
    for combo in itertools.product(*(bm.STATES[n] for n in names)):
        assign = dict(zip(names, combo))
        if any(assign[k] != v for k, v in evidence.items()):
            continue
        p = 1.0
        for n in names:
            cpd = model.get_cpds(n)
            p *= float(cpd.to_factor().get_value(**{v: assign[v] for v in cpd.variables}))
        totals[assign["AccidentRisk"]] += p
    z = sum(totals.values())
    return {k: v / z for k, v in totals.items()}


@pytest.mark.parametrize("ev", [NORMAL, WORST, {"GasLeakage": "Detected", "Ventilation": "Poor"},
                                {"Temperature": "High", "EquipmentCondition": "Faulty"}, {}])
def test_inference_matches_brute_force_enumeration(model, ev):
    r = bm.predict_accident_risk(ev)
    bf = _brute_force_posterior(model, ev)
    assert r["low_probability"] == pytest.approx(bf["Low"], abs=1e-9)
    assert r["medium_probability"] == pytest.approx(bf["Medium"], abs=1e-9)
    assert r["high_probability"] == pytest.approx(bf["High"], abs=1e-9)


def test_evidence_is_passed_to_inference_engine(monkeypatch):
    engine = bm.get_inference_engine()
    calls = []
    original = engine.query

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(engine, "query", spy)
    bm.predict_accident_risk(WORST)
    assert any(c.get("evidence") == WORST and c.get("variables") == ["AccidentRisk"] for c in calls)


# 9
def test_identical_evidence_gives_identical_results():
    a, b = bm.predict_accident_risk(WORST), bm.predict_accident_risk(dict(WORST))
    for k in ("low_probability", "medium_probability", "high_probability", "predicted_category"):
        assert a[k] == b[k]


# 10
def test_changing_evidence_changes_posterior():
    base = bm.predict_accident_risk(NORMAL)
    for var, state in [("Temperature", "Critical"), ("Pressure", "High"), ("GasLeakage", "Detected"),
                       ("Ventilation", "Poor"), ("EquipmentCondition", "Faulty")]:
        changed = bm.predict_accident_risk({**NORMAL, var: state})
        assert changed["high_probability"] > base["high_probability"], var
        assert changed["low_probability"] < base["low_probability"], var


def test_risk_increases_with_hazard_severity():
    highs = [bm.predict_accident_risk({**NORMAL, "Temperature": t})["high_probability"]
             for t in ("Normal", "High", "Critical")]
    assert highs == sorted(highs) and len(set(highs)) == 3
    assert bm.predict_accident_risk(WORST)["high_probability"] > bm.predict_accident_risk(NORMAL)["high_probability"]
    assert bm.predict_accident_risk(WORST)["predicted_category"] == "High"
    assert bm.predict_accident_risk(NORMAL)["predicted_category"] == "Low"


# 11
def test_temperature_and_pressure_increase_equipment_stress():
    def severe(ev):
        return bm.query_posterior("EquipmentStress", ev)["Severe"]
    assert severe({"Temperature": "Normal"}) < severe({"Temperature": "High"}) < severe({"Temperature": "Critical"})
    assert severe({"Pressure": "Normal"}) < severe({"Pressure": "High"}) < severe({"Pressure": "Critical"})
    assert severe({"EquipmentCondition": "Good"}) < severe({"EquipmentCondition": "Faulty"})
    both = severe({"Temperature": "High", "Pressure": "High"})
    assert both > severe({"Temperature": "High", "Pressure": "Normal"})
    assert both > severe({"Temperature": "Normal", "Pressure": "High"})
    assert bm.query_posterior("EquipmentStress", {"Temperature": "Critical", "Pressure": "Critical"})["Low"] < \
        bm.query_posterior("EquipmentStress", {"Temperature": "Normal", "Pressure": "Normal"})["Low"]


# 12
def test_gas_leak_and_poor_ventilation_increase_gas_accumulation():
    def high(ev):
        return bm.query_posterior("GasAccumulation", ev)["High"]
    clean = high({"GasLeakage": "Not Detected", "Ventilation": "Good"})
    poor_only = high({"GasLeakage": "Not Detected", "Ventilation": "Poor"})
    leak_only = high({"GasLeakage": "Detected", "Ventilation": "Good"})
    both = high({"GasLeakage": "Detected", "Ventilation": "Poor"})
    assert clean < poor_only < leak_only < both
    # the two causes do not influence each other (independent roots)
    assert bm.query_posterior("GasAccumulation", {"GasLeakage": "Detected"})["High"] < both


# 13
@pytest.mark.parametrize("bad", [
    {"Temperature": "Extreme"},
    {"Temperature": "normal"},
    {"Humidity": "High"},
    {"AccidentRisk": "High"},
    {"GasLeakage": "Detected", "Ventilation": "Excellent"},
    {"Pressure": None},
])
def test_invalid_evidence_raises_clear_error(bad):
    with pytest.raises(bm.InvalidEvidenceError):
        bm.predict_accident_risk(bad)


@pytest.mark.parametrize("bad", [None, "Temperature=High", ["Temperature", "High"]])
def test_non_mapping_evidence_rejected(bad):
    with pytest.raises(bm.InvalidEvidenceError):
        bm.predict_accident_risk(bad)


def test_error_message_lists_valid_states():
    with pytest.raises(bm.InvalidEvidenceError, match="Normal, High, Critical"):
        bm.predict_accident_risk({"Temperature": "Boiling"})


def test_partial_evidence_is_supported():
    r = bm.predict_accident_risk({"GasLeakage": "Detected"})
    assert sum([r["low_probability"], r["medium_probability"], r["high_probability"]]) == pytest.approx(1.0)


def test_cpd_dataframes_come_from_model_and_are_normalised():
    for node in bm.STATES:
        df = bm.get_cpd_dataframe(node)
        cols = [c for c in df.columns if c.startswith("P(")]
        assert len(cols) == len(bm.STATES[node])
        assert df[cols].sum(axis=1).sub(1).abs().max() < 1e-9
        parents = bm.get_node_info(node)["parents"]
        assert len(df) == math.prod(len(bm.STATES[p]) for p in parents)


def test_layers_and_dot_are_derived_from_model(model):
    flat = [n for layer in bm.get_layers() for n in layer]
    assert sorted(flat) == sorted(model.nodes())
    dot = bm.to_dot()
    for a, b in model.edges():
        assert f'"{a}" -> "{b}"' in dot
