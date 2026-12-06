"""Build data/golden_set.jsonl from data/golden_source.yaml.

Each output line holds, per case: the raw input, the stage-wise inputs, the stage-wise expected
outputs (every one validated against its Pydantic output schema), and tags.
Expected SLA outputs are computed with the deterministic contract engine (rules/sla_engine.py).

    python data/build_golden.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rules.sla_engine import assess  # noqa: E402
from schemas.classifier import ChangeRef, ClassifierInput, RootCauseClassification  # noqa: E402
from schemas.extractor import ExtractorInput, IncidentRecord  # noqa: E402
from schemas.rca import RCAInput, RCAReport  # noqa: E402
from schemas.validator import ValidatorInput  # noqa: E402

SERVICE_LABEL = {
    "core_banking": "Core banking", "internet_banking": "Internet banking", "mobile_banking": "Mobile banking",
    "upi_payments": "UPI payments", "card_switch": "Card switch", "atm_network": "ATM network",
    "loan_origination": "Loan origination", "data_warehouse": "Data warehouse",
    "email_collab": "Email and collaboration", "identity_access": "Identity and access", "other": "Other",
}


def synth_log(start: str, lines: int) -> str:
    """Realistic synthetic-monitor export for the long-input case (alert floods are repetitive by nature)."""
    t0 = datetime.fromisoformat(start)
    out = []
    for i in range(lines):
        t = t0 + timedelta(minutes=2 * i)
        node = "dns-int-02" if i % 3 else "dns-int-03"
        fail = node == "dns-int-02" and t < datetime.fromisoformat("2026-11-07T16:10:00+05:30")
        status = "SERVFAIL" if fail and i % 2 else "NOERROR"
        rtt = 2900 + (i * 37) % 900 if status == "SERVFAIL" else 12 + (i * 7) % 30
        loc = ["MUM-DC1", "CHN-DC2", "BLR-BR114", "DEL-BR032", "KOL-BR201"][i % 5]
        out.append(f"{t.strftime('%Y-%m-%d %H:%M:%S')} probe={loc} q=ib.clt-bnk.example A "
                   f"resolver={node} status={status} rtt_ms={rtt}")
    return "\n".join(out)


def sla_summary(sla) -> str:
    rules = ", ".join(sorted({v.rule_id for v in sla.violations})) or "none"
    rm = f"{sla.response_minutes} minutes" if sla.response_minutes is not None else "not recorded"
    sm = f"{sla.resolution_minutes} minutes" if sla.resolution_minutes is not None else "not recorded"
    pr = "a problem record was raised" if sla.problem_record_required else "no problem record was required"
    return f"Priority {sla.priority.value}. Response {rm}, resolution {sm}. Rules breached: {rules}; {pr}."


def build_rca(inc: IncidentRecord, cls: RootCauseClassification, sla, ref: dict) -> RCAReport:
    d0, d1 = inc.detected_at, inc.resolved_at
    title = f"{SERVICE_LABEL[inc.service.value]} - {inc.title[0].lower() + inc.title[1:]}"[:150]
    exec_summary = (
        f"Between {d0:%H:%M} IST on {d0:%d %B %Y} and {d1:%H:%M} IST on {d1:%d %B %Y}, "
        f"{inc.title[0].lower() + inc.title[1:]}. {ref['impact_statement']} "
        f"The root cause was identified as follows: {ref['root_cause_statement']} "
        f"Service was restored and the corrective actions below are being tracked.")
    return RCAReport(
        incident_id=inc.incident_id, title=title, priority=cls.computed_priority,
        root_cause_category=cls.category, executive_summary=exec_summary[:1200],
        impact_statement=ref["impact_statement"], timeline=inc.timeline,
        five_whys=[{"level": i + 1, "question": w["q"], "answer": w["a"]} for i, w in enumerate(ref["five_whys"])],
        root_cause_statement=ref["root_cause_statement"],
        contributing_factors=ref.get("contributing_factors", []),
        corrective_actions=ref["corrective_actions"], sla_summary=sla_summary(sla),
        lessons_learned=ref["lessons_learned"])


def main():
    src = yaml.safe_load((ROOT / "data" / "golden_source.yaml").read_text(encoding="utf-8"))["cases"]
    out_path = ROOT / "data" / "golden_set.jsonl"
    rows, problems = [], []
    for c in src:
        text = c["ticket_text"]
        if c.get("long_log"):
            text += synth_log(**c["long_log"]) + "\n"
        try:
            ext_in = ExtractorInput(ticket_text=text)
            inc = IncidentRecord.model_validate(c["expected_incident"])
            row = {"case_id": c["case_id"], "category": c["category"], "difficulty": c["difficulty"],
                   "edge_case": c["edge_case"], "edge_type": c.get("edge_type"),
                   "stages": {"incident_extractor": {"input": ext_in.model_dump(mode="json"),
                                                     "expected": inc.model_dump(mode="json")}}}
            if c["expected_classification"]:
                changes = [ChangeRef(**x) for x in c.get("recent_changes", [])]
                cls_in = ClassifierInput(incident=inc, recent_changes=changes)
                cls = RootCauseClassification.model_validate(c["expected_classification"])
                sla = assess(inc, cls)
                row["stages"]["rootcause_classifier"] = {"input": cls_in.model_dump(mode="json"),
                                                         "expected": cls.model_dump(mode="json")}
                row["stages"]["sla_policy_validator"] = {
                    "input": ValidatorInput(incident=inc, classification=cls).model_dump(mode="json"),
                    "expected": sla.model_dump(mode="json")}
                if c.get("rca_reference"):
                    rca = build_rca(inc, cls, sla, c["rca_reference"])
                    row["stages"]["rca_report_generator"] = {
                        "input": RCAInput(incident=inc, classification=cls, sla=sla).model_dump(mode="json"),
                        "expected": rca.model_dump(mode="json")}
            rows.append(row)
        except Exception as e:  # noqa: BLE001
            problems.append(f"{c['case_id']}: {e}")
    if problems:
        print("GOLDEN SET INVALID:\n  " + "\n  ".join(problems)); sys.exit(1)
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_stage = {s: sum(1 for r in rows if s in r["stages"]) for s in
               ["incident_extractor", "rootcause_classifier", "sla_policy_validator", "rca_report_generator"]}
    print(f"Wrote {len(rows)} cases -> {out_path.relative_to(ROOT)}; edge cases: "
          f"{sum(r['edge_case'] for r in rows)}; stage coverage: {n_stage}")


if __name__ == "__main__":
    main()
