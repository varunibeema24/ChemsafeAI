"""SQLite persistence for completed assessments."""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

INPUT_COLUMNS = {
    "temperature": "Temperature",
    "pressure": "Pressure",
    "gas_leakage": "GasLeakage",
    "ventilation": "Ventilation",
    "equipment_condition": "EquipmentCondition",
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS assessments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    temperature TEXT NOT NULL,
    pressure TEXT NOT NULL,
    gas_leakage TEXT NOT NULL,
    ventilation TEXT NOT NULL,
    equipment_condition TEXT NOT NULL,
    low_probability REAL NOT NULL,
    medium_probability REAL NOT NULL,
    high_probability REAL NOT NULL,
    predicted_category TEXT NOT NULL,
    recommendations TEXT NOT NULL
)
"""


def default_db_path() -> Path:
    env = os.environ.get("CHEMSAFE_DB_PATH")
    return Path(env) if env else Path(__file__).resolve().parent / "data" / "chemsafe.db"


def _connect(db_path: Optional[os.PathLike] = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path else default_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[os.PathLike] = None) -> None:
    with closing(_connect(db_path)) as conn:
        conn.execute(_SCHEMA)
        conn.commit()


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["recommendations"] = json.loads(d["recommendations"])
    return d


def format_assessment_id(assessment_id: int) -> str:
    return f"CSA-{int(assessment_id):05d}"


def save_assessment(result: Mapping[str, Any], recommendations: Sequence[Mapping[str, Any]],
                    db_path: Optional[os.PathLike] = None,
                    timestamp: Optional[str] = None) -> int:
    """Insert one assessment and return its ID."""
    init_db(db_path)
    ev = result["evidence"]
    missing = [v for v in INPUT_COLUMNS.values() if v not in ev]
    if missing:
        raise ValueError(f"Cannot save assessment; missing inputs: {', '.join(missing)}")
    ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with closing(_connect(db_path)) as conn:
        cur = conn.execute(
            """INSERT INTO assessments (timestamp, temperature, pressure, gas_leakage, ventilation,
               equipment_condition, low_probability, medium_probability, high_probability,
               predicted_category, recommendations) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (ts, ev["Temperature"], ev["Pressure"], ev["GasLeakage"], ev["Ventilation"],
             ev["EquipmentCondition"], result["low_probability"], result["medium_probability"],
             result["high_probability"], result["predicted_category"],
             json.dumps(list(recommendations))),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_assessment(assessment_id: int, db_path: Optional[os.PathLike] = None) -> Optional[Dict[str, Any]]:
    init_db(db_path)
    with closing(_connect(db_path)) as conn:
        row = conn.execute("SELECT * FROM assessments WHERE id = ?", (assessment_id,)).fetchone()
    return _row_to_dict(row) if row else None


def list_assessments(db_path: Optional[os.PathLike] = None, categories: Optional[Sequence[str]] = None,
                     date_from: Optional[str] = None, date_to: Optional[str] = None,
                     inputs: Optional[Mapping[str, Sequence[str]]] = None,
                     limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Newest first. ``inputs`` maps model variable name -> allowed states.
    Dates are 'YYYY-MM-DD' strings (inclusive)."""
    init_db(db_path)
    where, params = [], []
    if categories:
        where.append(f"predicted_category IN ({','.join('?' * len(categories))})")
        params += list(categories)
    if date_from:
        where.append("date(timestamp) >= date(?)")
        params.append(date_from)
    if date_to:
        where.append("date(timestamp) <= date(?)")
        params.append(date_to)
    if inputs:
        rev = {v: k for k, v in INPUT_COLUMNS.items()}
        for var, allowed in inputs.items():
            if var not in rev:
                raise ValueError(f"Unknown filter variable '{var}'")
            if allowed:
                where.append(f"{rev[var]} IN ({','.join('?' * len(allowed))})")
                params += list(allowed)
    sql = "SELECT * FROM assessments"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY id DESC"
    if limit:
        sql += " LIMIT ?"
        params.append(int(limit))
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_dict(r) for r in rows]


def count_assessments(db_path: Optional[os.PathLike] = None) -> int:
    init_db(db_path)
    with closing(_connect(db_path)) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM assessments").fetchone()[0])


def get_latest_assessment(db_path: Optional[os.PathLike] = None) -> Optional[Dict[str, Any]]:
    rows = list_assessments(db_path, limit=1)
    return rows[0] if rows else None


def category_distribution(db_path: Optional[os.PathLike] = None) -> Dict[str, int]:
    init_db(db_path)
    dist = {"Low": 0, "Medium": 0, "High": 0}
    with closing(_connect(db_path)) as conn:
        for row in conn.execute(
                "SELECT predicted_category, COUNT(*) c FROM assessments GROUP BY predicted_category"):
            dist[row["predicted_category"]] = int(row["c"])
    return dist
