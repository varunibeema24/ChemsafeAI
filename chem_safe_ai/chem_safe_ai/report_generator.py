"""CSV / PDF export of real assessment records."""
from __future__ import annotations

import csv
import io
from typing import Any, Dict, Sequence

from database import format_assessment_id

DISCLAIMER = ("Estimates from an educational Bayesian Network with illustrative parameters; "
              "not validated industrial accident probabilities.")

CSV_COLUMNS = [
    ("assessment_id", "Assessment ID"), ("timestamp", "Timestamp"),
    ("temperature", "Temperature"), ("pressure", "Pressure"), ("gas_leakage", "Gas Leakage"),
    ("ventilation", "Ventilation"), ("equipment_condition", "Equipment Condition"),
    ("low_probability", "Low Risk Probability"), ("medium_probability", "Medium Risk Probability"),
    ("high_probability", "High Risk Probability"), ("predicted_category", "Predicted Category"),
    ("recommendations", "Safety Recommendations"),
]


def _flatten(rec: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(rec)
    rid = rec.get("id")
    out["assessment_id"] = format_assessment_id(rid) if rid is not None else "UNSAVED"
    out["recommendations"] = " | ".join(
        f"[{r['level'].upper()}] {r['title']}: {r['message']}" for r in rec.get("recommendations", []))
    for k in ("low_probability", "medium_probability", "high_probability"):
        out[k] = f"{rec[k]:.6f}"
    return out


def records_to_csv(records: Sequence[Dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([h for _, h in CSV_COLUMNS])
    for rec in records:
        flat = _flatten(rec)
        writer.writerow([flat[k] for k, _ in CSV_COLUMNS])
    return buf.getvalue()


def pdf_available() -> bool:
    try:
        import reportlab  # noqa: F401
        return True
    except ImportError:
        return False


def records_to_pdf(records: Sequence[Dict[str, Any]], max_detail: int = 25) -> bytes:
    """Landscape PDF: summary table plus recommendations for the first ``max_detail`` records."""
    if not pdf_available():
        raise RuntimeError("PDF export needs the 'reportlab' package (pip install reportlab).")
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    from xml.sax.saxutils import escape

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4), leftMargin=24, rightMargin=24,
                            topMargin=24, bottomMargin=24, title="ChemSafe AI - Assessment Report")
    styles = getSampleStyleSheet()
    story = [Paragraph("ChemSafe AI - Assessment Report", styles["Title"]),
             Paragraph(escape(DISCLAIMER), styles["Italic"]), Spacer(1, 10)]
    header = ["ID", "Timestamp", "Temp", "Press", "Gas", "Vent", "Equip", "Low", "Medium", "High", "Predicted"]
    data = [header]
    for rec in records:
        f = _flatten(rec)
        data.append([f["assessment_id"], f["timestamp"], f["temperature"], f["pressure"], f["gas_leakage"],
                     f["ventilation"], f["equipment_condition"],
                     f"{rec['low_probability']:.1%}", f"{rec['medium_probability']:.1%}",
                     f"{rec['high_probability']:.1%}", f["predicted_category"]])
    table = Table(data, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
    ]))
    story.append(table)
    story.append(Spacer(1, 12))
    shown = [r for r in records[:max_detail] if r.get("recommendations")]
    if shown:
        story.append(Paragraph("Safety recommendations", styles["Heading2"]))
        for rec in shown:
            rid = format_assessment_id(rec["id"]) if rec.get("id") is not None else "UNSAVED"
            story.append(Paragraph(f"<b>{escape(rid)}</b> - {escape(str(rec['timestamp']))}", styles["Normal"]))
            for r in rec["recommendations"]:
                story.append(Paragraph(
                    f"&bull; [{escape(r['level'].upper())}] <b>{escape(r['title'])}</b>: {escape(r['message'])}",
                    styles["BodyText"]))
            story.append(Spacer(1, 6))
        if len(records) > max_detail:
            story.append(Paragraph(f"Detail shown for the first {max_detail} of {len(records)} records. "
                                   "Use the CSV export for the full data.", styles["Italic"]))
    doc.build(story)
    return buf.getvalue()
