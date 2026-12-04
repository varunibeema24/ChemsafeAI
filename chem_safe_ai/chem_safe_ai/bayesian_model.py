"""Bayesian Network for ChemSafe AI.

This module owns *all* probabilistic reasoning in the project:

* network structure (``DiscreteBayesianNetwork``)
* Conditional Probability Distributions (``TabularCPD``)
* model validation (``check_model``)
* exact inference (``VariableElimination``)

IMPORTANT: every probability parameter below is an **illustrative** value chosen
by the developer so that the model behaves sensibly (hazard up => risk up).
They are NOT measured, calibrated or validated industrial accident rates.
"""
from __future__ import annotations

import itertools
import math
import warnings
from functools import lru_cache
from typing import Any, Dict, List, Mapping, Optional

import networkx as nx
import pandas as pd

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from pgmpy.factors.discrete import TabularCPD
    from pgmpy.inference import VariableElimination
    from pgmpy.models import DiscreteBayesianNetwork

# --------------------------------------------------------------------------
# Public constants (single source of truth for state names)
# --------------------------------------------------------------------------
DISCLAIMER = (
    "Results are estimates from an educational Bayesian Network using "
    "illustrative probability values. They are not validated industrial "
    "accident probabilities and must not replace professional safety "
    "assessment or approved emergency procedures."
)

STATES: Dict[str, List[str]] = {
    "Temperature": ["Normal", "High", "Critical"],
    "Pressure": ["Normal", "High", "Critical"],
    "EquipmentCondition": ["Good", "Faulty"],
    "GasLeakage": ["Not Detected", "Detected"],
    "Ventilation": ["Good", "Poor"],
    "EquipmentStress": ["Low", "Moderate", "Severe"],
    "GasAccumulation": ["Low", "Moderate", "High"],
    "AccidentRisk": ["Low", "Medium", "High"],
}

EDGES = [
    ("Temperature", "EquipmentStress"),
    ("Pressure", "EquipmentStress"),
    ("EquipmentCondition", "EquipmentStress"),
    ("GasLeakage", "GasAccumulation"),
    ("Ventilation", "GasAccumulation"),
    ("EquipmentStress", "AccidentRisk"),
    ("GasAccumulation", "AccidentRisk"),
]

TARGET = "AccidentRisk"
# Variables the user may observe (everything except the query target)
EVIDENCE_VARIABLES = [v for v in STATES if v != TARGET]
# The five sensor / operator inputs shown in the UI
INPUT_VARIABLES = ["Temperature", "Pressure", "GasLeakage", "Ventilation", "EquipmentCondition"]
INTERMEDIATE_VARIABLES = ["EquipmentStress", "GasAccumulation"]


class ChemSafeModelError(Exception):
    """Base class for model errors."""


class InvalidEvidenceError(ChemSafeModelError, ValueError):
    """Raised when evidence contains unknown variables or states."""


class InferenceFailedError(ChemSafeModelError):
    """Raised when the inference engine cannot produce a valid posterior."""


# --------------------------------------------------------------------------
# CPD parameters (illustrative)
# --------------------------------------------------------------------------
def _softmax_column(logits: List[float]) -> List[float]:
    """Turn logits into a probability column rounded to 4 d.p. that sums to 1."""
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    total = sum(exps)
    probs = [round(e / total, 4) for e in exps]
    # absorb rounding error in the largest entry so the column sums to exactly 1
    probs[probs.index(max(probs))] = round(1.0 - (sum(probs) - max(probs)), 4)
    return probs


# Hazard weights: how much each observed state contributes to physical stress.
_TEMP_W = {"Normal": 0.0, "High": 1.0, "Critical": 2.0}
_PRES_W = {"Normal": 0.0, "High": 1.0, "Critical": 2.0}
_EQUIP_W = {"Good": 0.0, "Faulty": 1.0}
_LEAK_W = {"Not Detected": 0.0, "Detected": 2.0}
_VENT_W = {"Good": 0.0, "Poor": 1.0}


def _equipment_stress_cpd() -> TabularCPD:
    """P(EquipmentStress | Temperature, Pressure, EquipmentCondition).

    Each of the 18 parent configurations gets an explicit, normalised column.
    Higher temperature / pressure / faulty equipment shift mass toward 'Severe'.
    """
    parents = ["Temperature", "Pressure", "EquipmentCondition"]
    columns = []
    for t, p, e in itertools.product(*(STATES[v] for v in parents)):
        s = _TEMP_W[t] + _PRES_W[p] + _EQUIP_W[e]
        columns.append(_softmax_column([2.0 - 1.0 * s, 0.8 - 0.1 * s, -2.0 + 1.0 * s]))
    values = [[c[i] for c in columns] for i in range(3)]
    return TabularCPD(
        "EquipmentStress", 3, values,
        evidence=parents, evidence_card=[len(STATES[v]) for v in parents],
        state_names={v: STATES[v] for v in ["EquipmentStress"] + parents},
    )


def _gas_accumulation_cpd() -> TabularCPD:
    """P(GasAccumulation | GasLeakage, Ventilation)."""
    parents = ["GasLeakage", "Ventilation"]
    columns = []
    for g, v in itertools.product(*(STATES[x] for x in parents)):
        s = _LEAK_W[g] + _VENT_W[v]
        columns.append(_softmax_column([2.5 - 1.5 * s, 0.3 + 0.2 * s, -2.5 + 1.5 * s]))
    values = [[c[i] for c in columns] for i in range(3)]
    return TabularCPD(
        "GasAccumulation", 3, values,
        evidence=parents, evidence_card=[len(STATES[v]) for v in parents],
        state_names={v: STATES[v] for v in ["GasAccumulation"] + parents},
    )


def _accident_risk_cpd() -> TabularCPD:
    """P(AccidentRisk | EquipmentStress, GasAccumulation) - fully explicit table.

    Column order (last parent varies fastest):
      (Low,Low) (Low,Mod) (Low,High) (Mod,Low) (Mod,Mod) (Mod,High)
      (Sev,Low) (Sev,Mod) (Sev,High)
    """
    values = [
        # Low
        [0.93, 0.70, 0.25, 0.70, 0.40, 0.12, 0.30, 0.12, 0.03],
        # Medium
        [0.06, 0.24, 0.40, 0.25, 0.40, 0.33, 0.40, 0.38, 0.17],
        # High
        [0.01, 0.06, 0.35, 0.05, 0.20, 0.55, 0.30, 0.50, 0.80],
    ]
    parents = ["EquipmentStress", "GasAccumulation"]
    return TabularCPD(
        TARGET, 3, values,
        evidence=parents, evidence_card=[3, 3],
        state_names={v: STATES[v] for v in [TARGET] + parents},
    )


def _root_cpd(variable: str, probs: List[float]) -> TabularCPD:
    return TabularCPD(
        variable, len(probs), [[p] for p in probs],
        state_names={variable: STATES[variable]},
    )


# Illustrative priors for the five observable root nodes.
ROOT_PRIORS: Dict[str, List[float]] = {
    "Temperature": [0.80, 0.15, 0.05],
    "Pressure": [0.80, 0.15, 0.05],
    "EquipmentCondition": [0.90, 0.10],
    "GasLeakage": [0.95, 0.05],
    "Ventilation": [0.85, 0.15],
}


# --------------------------------------------------------------------------
# Model construction
# --------------------------------------------------------------------------
def build_model() -> DiscreteBayesianNetwork:
    """Construct, populate and validate the Bayesian Network."""
    model = DiscreteBayesianNetwork(EDGES)
    model.add_nodes_from(STATES.keys())  # explicit node declaration
    cpds = [_root_cpd(v, p) for v, p in ROOT_PRIORS.items()]
    cpds += [_equipment_stress_cpd(), _gas_accumulation_cpd(), _accident_risk_cpd()]
    model.add_cpds(*cpds)
    model.check_model()  # raises on any structural / numerical problem
    return model


@lru_cache(maxsize=1)
def get_model() -> DiscreteBayesianNetwork:
    """Return the shared, validated model instance."""
    return build_model()


@lru_cache(maxsize=1)
def get_inference_engine() -> VariableElimination:
    return VariableElimination(get_model())


def get_model_status() -> Dict[str, Any]:
    """Re-validate the live model and describe it."""
    model = get_model()
    try:
        valid = bool(model.check_model())
        error = None
    except Exception as exc:  # pragma: no cover - only on a broken model
        valid, error = False, str(exc)
    return {
        "valid": valid,
        "error": error,
        "is_dag": nx.is_directed_acyclic_graph(nx.DiGraph(model.edges())),
        "nodes": len(model.nodes()),
        "edges": len(model.edges()),
        "cpds": len(model.get_cpds()),
        "inference_engine": "VariableElimination (exact)",
        "parameters": "Illustrative values - not calibrated to industrial data",
    }


# --------------------------------------------------------------------------
# Evidence validation & inference
# --------------------------------------------------------------------------
def validate_evidence(evidence: Mapping[str, str]) -> Dict[str, str]:
    """Check variable names and states; return a clean copy."""
    if evidence is None or not isinstance(evidence, Mapping):
        raise InvalidEvidenceError("Evidence must be a mapping of variable -> state.")
    clean: Dict[str, str] = {}
    for var, state in evidence.items():
        if var == TARGET:
            raise InvalidEvidenceError(f"'{TARGET}' is the query target and cannot be used as evidence.")
        if var not in STATES:
            raise InvalidEvidenceError(
                f"Unknown variable '{var}'. Valid variables: {', '.join(EVIDENCE_VARIABLES)}."
            )
        if state not in STATES[var]:
            raise InvalidEvidenceError(
                f"Invalid state '{state}' for '{var}'. Valid states: {', '.join(STATES[var])}."
            )
        clean[var] = state
    return clean


def query_posterior(variable: str, evidence: Optional[Mapping[str, str]] = None) -> Dict[str, float]:
    """Exact posterior P(variable | evidence) via Variable Elimination."""
    if variable not in STATES:
        raise InvalidEvidenceError(f"Unknown query variable '{variable}'.")
    clean = validate_evidence(evidence or {})
    if variable in clean:
        raise InvalidEvidenceError(f"'{variable}' is observed; it cannot also be queried.")
    try:
        factor = get_inference_engine().query(
            variables=[variable], evidence=clean or None, show_progress=False
        )
    except Exception as exc:
        raise InferenceFailedError(f"Inference failed: {exc}") from exc
    names = factor.state_names[variable]
    probs = [float(x) for x in factor.values]
    if any(math.isnan(p) for p in probs) or abs(sum(probs) - 1.0) > 1e-6:
        raise InferenceFailedError("Inference returned an invalid distribution (inconsistent evidence?).")
    return dict(zip(names, probs))


def predict_accident_risk(evidence: Mapping[str, str]) -> Dict[str, Any]:
    """Compute the posterior distribution of AccidentRisk given the evidence.

    Returns a dict with ``low_probability``, ``medium_probability``,
    ``high_probability``, ``predicted_category`` (the most probable state under
    the model), ``evidence``, ``model_status`` and (for explanation only)
    ``intermediate_posteriors`` for EquipmentStress / GasAccumulation.
    """
    clean = validate_evidence(evidence)
    posterior = query_posterior(TARGET, clean)
    predicted = max(posterior, key=lambda k: posterior[k])
    status = get_model_status()
    intermediate = {v: query_posterior(v, clean) for v in INTERMEDIATE_VARIABLES if v not in clean}
    return {
        "low_probability": posterior["Low"],
        "medium_probability": posterior["Medium"],
        "high_probability": posterior["High"],
        "predicted_category": predicted,
        "evidence": clean,
        "model_status": {
            "valid": status["valid"],
            "is_dag": status["is_dag"],
            "inference_engine": status["inference_engine"],
            "note": DISCLAIMER,
        },
        "intermediate_posteriors": intermediate,
    }


# --------------------------------------------------------------------------
# Introspection helpers used by the UI (all derived from the live model)
# --------------------------------------------------------------------------
def get_graph() -> nx.DiGraph:
    model = get_model()
    g = nx.DiGraph()
    g.add_nodes_from(model.nodes())
    g.add_edges_from(model.edges())
    return g


def get_node_info(node: str) -> Dict[str, Any]:
    model = get_model()
    g = get_graph()
    return {
        "node": node,
        "states": list(model.get_cpds(node).state_names[node]),
        "parents": sorted(g.predecessors(node)),
        "children": sorted(g.successors(node)),
        "ancestors": sorted(nx.ancestors(g, node)),
        "descendants": sorted(nx.descendants(g, node)),
    }


def get_layers() -> List[List[str]]:
    """Topological layers (roots first) used for diagram layout."""
    order = list(get_model().nodes())
    return [sorted(layer, key=order.index) for layer in nx.topological_generations(get_graph())]


def to_dot() -> str:
    """Graphviz DOT source generated from the live model."""
    model = get_model()
    lines = [
        "digraph ChemSafe {",
        "  rankdir=LR;",
        '  bgcolor="transparent";',
        '  node [shape=box, style="rounded,filled", fillcolor="#134e4a", color="#2dd4bf", '
        'fontcolor="white", fontname="Helvetica"];',
        '  edge [color="#94a3b8"];',
    ]
    for n in model.nodes():
        lines.append(f'  "{n}";')
    for a, b in model.edges():
        lines.append(f'  "{a}" -> "{b}";')
    lines.append("}")
    return "\n".join(lines)


def get_cpd_dataframe(node: str) -> pd.DataFrame:
    """Readable CPD table: one row per parent configuration, one column per state.

    Columns: parent variables..., then P(node = state) for each state.
    Root nodes yield a single row labelled 'Prior'.
    """
    cpd = get_model().get_cpds(node)
    states = cpd.state_names[node]
    parents = list(cpd.variables[1:])  # pgmpy column order: last parent fastest
    table = cpd.get_values()  # shape (n_states, n_parent_configs)
    if not parents:
        row = {f"P({node}={s})": float(table[i, 0]) for i, s in enumerate(states)}
        return pd.DataFrame([{"Configuration": "Prior (no parents)", **row}])
    combos = list(itertools.product(*(cpd.state_names[p] for p in parents)))
    rows = []
    for j, combo in enumerate(combos):
        row = dict(zip(parents, combo))
        for i, s in enumerate(states):
            row[f"P({node}={s})"] = float(table[i, j])
        rows.append(row)
    return pd.DataFrame(rows)
