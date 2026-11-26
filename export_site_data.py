"""Export the dashboard data from the saved case500 analysis."""
import argparse
import csv
import json
from pathlib import Path
import re

FIELDS = {
    "outage_type": ("type", str),
    "outage_id": ("id", int),
    "pm_feasible": ("pmFeasible", lambda value: value == "True"),
    "acopf_termination_status": ("solverStatus", str),
    "gridsfm_feas_probability": ("probability", float),
    "audit_gridsfm_p_balance_mae_mw": ("meanP", float),
    "audit_gridsfm_q_balance_mae_mvar": ("meanQ", float),
    "audit_gridsfm_p_balance_max_mw": ("maxP", float),
    "audit_gridsfm_q_balance_max_mvar": ("maxQ", float),
    "audit_gridsfm_thermal_violation_count": ("overloads", int),
    "audit_gridsfm_passes_audited_necessary_conditions": ("passesAudit", lambda value: value == "True"),
    "objective_pct_error": ("objectiveError", float),
    "pm_acopf_runtime_seconds": ("pmSeconds", float),
    "gridsfm_inference_seconds": ("modelSeconds", float),
    "pm_diagnosis": ("diagnosis", str),
    "diagnosis_explanation": ("diagnosisDetail", str),
}


def export(source, destination):
    audit = source / "pq_gridsfm_audit_20261010"
    destination.mkdir(parents=True, exist_ok=True)
    with (audit / "all_case_audit.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("The case audit is empty.")

    cases = [
        {
            name: convert(row[field]) if row[field] else None
            for field, (name, convert) in FIELDS.items()
        }
        for row in rows
    ]
    with (destination / "cases.json").open("w") as file:
        json.dump(cases, file, separators=(",", ":"), allow_nan=False)
        file.write("\n")

    with (destination / "case500-results.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(FIELDS))
        writer.writeheader()
        writer.writerows({field: row[field] for field in FIELDS} for row in rows)

    summary = (source / "summary-benchmarks.md").read_text()
    summary = summary.replace("(pq_gridsfm_audit_20261010/report.md)", "(physics-audit.md)")
    # Retain upstream filenames as references when their artifacts are outside this export.
    summary = re.sub(
        r"\[([^\]]+)\]\((?!physics-audit\.md\))([^\s)]+)\)",
        lambda match: f"{match[1]} (`{match[2]}`)" if match[1] != match[2] else f"`{match[1]}`",
        summary,
    )
    (destination / "benchmark-summary.md").write_text(summary)
    (destination / "physics-audit.md").write_text((audit / "report.md").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("source", nargs="?", type=Path, default=root, help="Study checkout (defaults to this repository)")
    args = parser.parse_args()
    export(args.source, root / "docs" / "data")
