"""Export the dashboard data from the saved case500 analysis."""
import argparse
from collections import defaultdict
import csv
import json
from math import degrees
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

AUDIT_FIELDS = {
    "p_imbalanced_bus_count": ("pBusCount", int),
    "q_imbalanced_bus_count": ("qBusCount", int),
    "generator_p_violation_count": ("generatorPCount", int),
    "generator_q_violation_count": ("generatorQCount", int),
    "generator_p_max_excess_mw": ("generatorPExcess", float),
    "generator_q_max_excess_mvar": ("generatorQExcess", float),
    "voltage_violation_count": ("voltageCount", int),
    "angle_violation_count": ("angleCount", int),
    "independent_ac_flow_discrepancy_max_mw_mvar": ("flowDiscrepancy", float),
}


def export_audit_details(audit, rows):
    base_mva = json.loads((audit / "powermodels_network.json").read_text())["baseMVA"]
    # The audit logs equipment excesses only when they exceed its bound tolerance.
    families = {"thermal": ("thermalExcess", base_mva), "voltage": ("voltageExcess", 1),
                "angle": ("angleExcess", degrees(1))}
    maxima = defaultdict(dict)
    with (audit / "violation_details.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            if row["method"] != "GridSFM" or row["family"] not in families:
                continue
            case = maxima[row["outage_type"], row["outage_id"]]
            name, factor = families[row["family"]]
            case[name] = max(case.get(name, 0), float(row["excess"]) * factor)

    for row in rows:
        case_maxima = maxima.get((row["outage_type"], row["outage_id"]), {})
        summary = {}
        for field, (name, convert) in AUDIT_FIELDS.items():
            value = row[f"audit_gridsfm_{field}"]
            summary[name] = convert(value) if value else None
        for family, count_field in [("thermal", "thermal_violation_count"),
                                    ("voltage", "voltage_violation_count"),
                                    ("angle", "angle_violation_count")]:
            name, _ = families[family]
            violations = row[f"audit_gridsfm_{count_field}"]
            if violations and (int(violations) > 0) != (name in case_maxima):
                raise ValueError(f"Missing or inconsistent {family} details for {row['outage_type']} {row['outage_id']}")
            summary[name] = case_maxima.get(name, 0) if violations else None
        yield summary


def export(source, destination):
    audit = source / "results/physics-audit"
    destination.mkdir(parents=True, exist_ok=True)
    with (audit / "all_case_audit.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("The case audit is empty.")

    cases = [
        {
            **{name: convert(row[field]) if row[field] else None for field, (name, convert) in FIELDS.items()},
            "audit": detail,
        }
        for row, detail in zip(rows, export_audit_details(audit, rows), strict=True)
    ]
    with (destination / "cases.json").open("w") as file:
        json.dump(cases, file, separators=(",", ":"), allow_nan=False)
        file.write("\n")

    with (destination / "case500-results.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(FIELDS))
        writer.writeheader()
        writer.writerows({field: row[field] for field in FIELDS} for row in rows)

    summary = (source / "guides/summary-benchmarks.md").read_text()
    summary = summary.replace("(../results/physics-audit/report.md)", "(physics-audit.md)")
    # Repository links must still work when the report is downloaded from Pages.
    repository_url = "https://github.com/satyakibanik/physics-aware-gridsfm-evaluation/blob/main/"
    summary = re.sub(r"\]\(\.\./([^\s)]+)\)", rf"]({repository_url}\1)", summary)
    (destination / "benchmark-summary.md").write_text(summary)
    (destination / "physics-audit.md").write_text((audit / "report.md").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("source", nargs="?", type=Path, default=root, help="Study checkout (defaults to this repository)")
    args = parser.parse_args()
    export(args.source, root / "docs" / "data")
