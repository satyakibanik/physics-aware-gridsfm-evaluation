"""Merge PowerModels failure reruns with the original N-1 output.

Merge the saved October 8 failure diagnostics into a per-case CSV. The exporter
also corrects the historical per-unit demand mistakenly labeled as island MW.
"""

from pathlib import Path
import csv
import io
import math
import re

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "results/benchmark/pglib_opf_case500_n1_results.csv"
RERUNS = ROOT / "results/failure-diagnostics/pglib_case500_failure_reruns_20261008.csv"
GEN_RERUNS = ROOT / "results/failure-diagnostics/pglib_case500_gen_relax_reruns_20261008.csv"
RESULT_CSV = ROOT / "results/failure-diagnostics/pglib_case500_failure_diagnostics_20261008.csv"


def read_julia_csv(path):
    # Julia's resumable output can contain NUL padding if interrupted during
    # append; remove it before parsing. Completed records remain newline-delimited.
    raw = path.read_bytes().replace(b"\x00", b"")
    return pd.read_csv(io.BytesIO(raw), dtype={"outage_id": str})


def parse_overloads(value):
    found = []
    for item in str(value or "").split(";"):
        match = re.fullmatch(r"\s*(\d+):flow=([0-9.eE+-]+),rate_a=([0-9.eE+-]+)\s*", item)
        if not match:
            continue
        branch, flow, rating = match.groups()
        flow, rating = float(flow), float(rating)
        ratio = flow / rating if rating > 0 else math.nan
        found.append((branch, flow, rating, ratio))
    return sorted(found, key=lambda row: row[3], reverse=True)


def is_true(value):
    return str(value).strip().lower() in ("true", "1")


def reason(row):
    original = row["acopf_termination_status"]
    if original == "TIME_LIMIT":
        status = row.get("retry_termination_status", "")
        if status == "LOCALLY_SOLVED" or is_true(row.get("retry_feasible")):
            return "Solved on the longer retry; the original 60 s timeout was not evidence of infeasibility."
        return (f"Longer retry ended {status} with primal status "
                f"{row.get('retry_primal_status', '')}; remains unresolved, not a confirmed infeasibility.")
    if original == "OTHER_ERROR":
        return (f"Retry returned {row.get('retry_termination_status', '')} with "
                f"{row.get('retry_primal_status', '')}; Ipopt reported Restoration Failed. "
                "This is a solver failure with an infeasible iterate, not a thrown Julia exception.")

    stranded = float(row.get("load_mw_without_generation") or 0)
    stranded_components = int(row.get("load_islands_without_generation") or 0)
    if stranded_components > 0 and stranded > 0:
        message = (f"Outage islands off {stranded:.3f} MW of load in {stranded_components} component(s) "
                   "with no in-service generator; this topology explains the AC infeasibility.")
    elif is_true(row.get("relaxed_thermal_feasible")):
        message = "AC-OPF solved after removing branch thermal ratings; thermal limits are implicated."
    elif is_true(row.get("relaxed_thermal_voltage_feasible")):
        message = ("AC-OPF solved only after relaxing both branch thermal ratings and bus voltage bounds; "
                   "these limits jointly explain the failed constrained solve.")
    elif is_true(row.get("relaxed_generator_feasible")):
        message = ("AC-OPF solved after widening generator P and Q bounds, after thermal and voltage "
                   "relaxations alone failed; generator capability limits are implicated. This test did "
                   "not separate active-power from reactive-power limits.")
    else:
        message = ("Still LOCALLY_INFEASIBLE after thermal ratings were removed and voltage bounds were "
                   "widened; these two limit families alone do not explain the result. Check generator P/Q "
                   "limits, island balance, AC equations, and Ipopt initialization/local convergence.")

    if row.get("pf_termination_status") == "LOCALLY_SOLVED":
        overload_n = int(row.get("pf_branch_overload_count") or 0)
        voltage_n = int(row.get("pf_voltage_violation_count") or 0)
        message += f" AC PF did solve, with {overload_n} overloaded branches and {voltage_n} voltage violations."
    else:
        message += f" AC PF termination was {row.get('pf_termination_status', '')}, so no valid PF violation profile was available."
    return message


def main():
    baseline = pd.read_csv(BASELINE, dtype={"outage_id": str})
    reruns = read_julia_csv(RERUNS)
    gen_reruns = read_julia_csv(GEN_RERUNS)
    # Replace local-failure records with the extended generator-bound diagnostic.
    local_ids = set(gen_reruns["outage_id"].astype(str))
    reruns = reruns[~reruns["outage_id"].astype(str).isin(local_ids)]
    reruns = pd.concat([reruns, gen_reruns], ignore_index=True, sort=False)
    baseline["outage_id"] = baseline["outage_id"].astype(str)
    reruns["outage_id"] = reruns["outage_id"].astype(str)
    failed = baseline[
        baseline["acopf_termination_status"].isin(
            ["LOCALLY_INFEASIBLE", "TIME_LIMIT", "OTHER_ERROR"]
        )
    ].copy()
    merged = failed.merge(reruns, on="outage_id", how="left", suffixes=("", "_rerun"))
    # The dated 20261008 raw reruns stored per-unit island demand under an MW
    # header. Preserve that original field and correct the exported interpretation.
    merged["source_island_load_reported_pu"] = merged["load_mw_without_generation"]
    merged["load_mw_without_generation"] *= 100.0
    network_path = ROOT / "results/physics-audit" / "powermodels_network.json"
    if network_path.exists():
        import json
        from audit_gridsfm_case500 import topology
        network = json.loads(network_path.read_text())
        for index, row in merged.iterrows():
            _, components = topology(network, "branch", int(row["outage_id"]))
            merged.loc[index, "load_mw_without_generation"] = sum(
                c["load_mw"] for c in components if c["generator_count"] == 0
            )

    tops, ratios = [], []
    for value in merged["pf_branch_overloads"]:
        parsed = parse_overloads(value)
        ratios.append(parsed[0][3] if parsed else math.nan)
        tops.append("; ".join(f"branch {b} {ratio:.2f}x ({flow:.3f}/{rating:.3f} pu)"
                             for b, flow, rating, ratio in parsed[:3]))
    merged["pf_worst_overload_ratio"] = ratios
    merged["pf_top_overloaded_branches"] = tops
    merged["pf_violation_profile_status"] = merged["pf_termination_status"].map(
        lambda status: "validated PF solution" if status in ("LOCALLY_SOLVED", "OPTIMAL", "ALMOST_LOCALLY_SOLVED")
        else "candidate values only; PF did not solve"
    )
    merged["retry_ipopt_exit"] = merged["outage_id"].map(
        {"261": "Restoration Failed", "521": "Restoration Failed"}
    ).fillna("")
    merged["diagnostic_reason"] = merged.apply(reason, axis=1)

    # Put the most useful interpretation fields first while retaining every
    # original PowerModels field and detailed rerun output for auditability.
    priority = [
        "outage_id", "from_bus", "to_bus", "acopf_termination_status",
        "acopf_primal_status", "pf_termination_status", "pf_voltage_violation_count",
        "pf_violation_profile_status", "pf_voltage_violations", "pf_branch_overload_count", "pf_worst_overload_ratio",
        "pf_top_overloaded_branches", "pf_branch_overloads", "components_after_outage",
        "load_islands_without_generation", "load_mw_without_generation", "retry_kind",
        "retry_limit_seconds", "retry_termination_status", "retry_primal_status",
        "retry_feasible", "retry_runtime_seconds", "relaxed_thermal_status",
        "relaxed_thermal_feasible", "relaxed_thermal_voltage_status",
        "relaxed_thermal_voltage_feasible", "relaxed_generator_status",
        "relaxed_generator_feasible", "relaxed_generator_runtime_seconds",
        "retry_ipopt_exit", "retry_solver_summary", "retry_exception",
        "diagnostic_reason",
    ]
    columns = [column for column in priority if column in merged.columns]
    columns += [column for column in merged.columns if column not in columns]
    merged = merged[columns].sort_values("outage_id", key=lambda s: s.astype(int))
    merged.to_csv(RESULT_CSV, index=False)

    print(f"Wrote {RESULT_CSV}")
    print("Status counts:")
    print(merged["acopf_termination_status"].value_counts().to_string())


if __name__ == "__main__":
    main()
