
"""Analyze GridSFM vs. PowerModels benchmark results.

Usage:
    python scripts/python/analyze_gridsfm_benchmarks.py <comparison.csv> [--outdir rerun/benchmark]

Input:
    comparison.csv: CSV produced by the GridSFM/PowerModels comparison pipeline.
    Expected columns include outage_type, pm_feasible, gridsfm_feasible,
    gridsfm_feas_probability, pm_objective, gridsfm_objective,
    objective_pct_error, gridsfm_inference_seconds, and violation counts.

Outputs:
    Writes plots and benchmark tables to the chosen output directory.
    Generated artifacts include the feasibility confusion matrix, probability
    distribution, ROC curve, objective comparison plots, constraint-violation
    summary, PF-severity agreement chart, outage-type timing chart, and CSV
    exports for the full summary plus outage/severity breakdowns.
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix, accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score, matthews_corrcoef,
    roc_auc_score, average_precision_score, brier_score_loss, roc_curve
)

def normalize_bool(s):
    if s.dtype == object:
        return s.astype(str).str.lower().eq("true")
    return s.astype(bool)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", help="PowerModels vs GridSFM comparison CSV")
    parser.add_argument("--outdir", default="rerun/benchmark")
    parser.add_argument("--pm-results", default=None,
                        help="PowerModels main CSV used to add runtimes and solver termination details")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    pm_results_path = args.pm_results
    if pm_results_path is None:
        reference_filename = "pglib_opf_case500_n1_results.csv"
        candidates = (Path(args.csv).with_name(reference_filename), Path(reference_filename))
        pm_results_path = next((path for path in candidates if path.exists()), None)
    if pm_results_path:
        pm_ref = pd.read_csv(pm_results_path)
        join_cols = ["outage_type", "outage_id"]
        keep_cols = join_cols + [c for c in (
            "pm_pf_runtime_seconds", "pm_acopf_runtime_seconds",
            "acopf_termination_status", "acopf_primal_status", "pf_termination_status",
        ) if c in pm_ref.columns and c not in df.columns]
        if len(keep_cols) > len(join_cols):
            pm_ref["outage_id"] = pd.to_numeric(pm_ref["outage_id"], errors="coerce").astype("Int64")
            df["outage_id"] = pd.to_numeric(df["outage_id"], errors="coerce").astype("Int64")
            df = df.merge(pm_ref[keep_cols], on=join_cols, how="left", validate="one_to_one")
    for column in ("pm_acopf_runtime_seconds", "gridsfm_inference_seconds"):
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    if "speedup" not in df.columns and {
        "pm_acopf_runtime_seconds", "gridsfm_inference_seconds"
    }.issubset(df.columns):
        df["speedup"] = df["pm_acopf_runtime_seconds"] / df["gridsfm_inference_seconds"]
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    for c in ["pm_feasible", "gridsfm_feasible", "feasibility_match"]:
        df[c] = normalize_bool(df[c])

    valid = df[df["gridsfm_error"].isna() | df["gridsfm_error"].eq("")].copy()

    y = valid["pm_feasible"].to_numpy()
    yp = valid["gridsfm_feasible"].to_numpy()
    p = valid["gridsfm_feas_probability"].astype(float).to_numpy()

    tn, fp, fn, tp = confusion_matrix(y, yp, labels=[False, True]).ravel()
    brier_value = brier_score_loss(y, p)
    baseline_probability = float(y.mean()) if len(y) else np.nan
    baseline_brier = float(np.mean((y.astype(float) - baseline_probability) ** 2)) if len(y) else np.nan
    brier_skill = 1.0 - brier_value / baseline_brier if baseline_brier > 0 else np.nan
    bin_ids = np.minimum((p * 10).astype(int), 9)
    calibration_rows = []
    for bin_id in range(10):
        mask = bin_ids == bin_id
        if mask.any():
            calibration_rows.append({
                "bin_lower": bin_id / 10.0, "bin_upper": (bin_id + 1) / 10.0,
                "n": int(mask.sum()), "mean_predicted_probability": float(p[mask].mean()),
                "observed_feasible_fraction": float(y[mask].mean()),
            })
    calibration = pd.DataFrame(calibration_rows)
    ece = (sum(row["n"] * abs(row["mean_predicted_probability"] -
                               row["observed_feasible_fraction"])
               for _, row in calibration.iterrows()) / len(valid)) if len(valid) else np.nan
    calibration.to_csv(outdir / "gridsfm_feasibility_calibration.csv", index=False)

    both = valid[valid["pm_feasible"] & valid["gridsfm_feasible"]].copy()
    both["objective_signed_error"] = both["gridsfm_objective"] - both["pm_objective"]

    print("\n=== DATASET ===")
    print("Cases:", len(valid))
    print(valid["outage_type"].value_counts())
    print("PM feasible:", int(valid["pm_feasible"].sum()))
    print("PM infeasible:", int((~valid["pm_feasible"]).sum()))

    print("\n=== FEASIBILITY CLASSIFICATION ===")
    print("Accuracy:", accuracy_score(y, yp))
    print("Balanced accuracy:", balanced_accuracy_score(y, yp))
    print("Precision (feasible):", precision_score(y, yp, zero_division=0))
    print("Recall/sensitivity (feasible):", recall_score(y, yp, zero_division=0))
    print("Specificity (infeasible):", tn / (tn + fp))
    print("F1:", f1_score(y, yp, zero_division=0))
    print("MCC:", matthews_corrcoef(y, yp))
    print("ROC AUC:", roc_auc_score(y, p))
    print("PR AUC:", average_precision_score(y, p))
    print("Brier score:", brier_value)
    print("Prevalence-only Brier baseline:", baseline_brier)
    print("Brier skill vs prevalence baseline:", brier_skill)
    print("Expected calibration error (10 bins):", ece)
    print("TN, FP, FN, TP:", tn, fp, fn, tp)
    print("False-feasible infeasible cases:", int(fp), "of", int((~y).sum()))
    if "acopf_termination_status" in valid.columns:
        print("PM infeasible solver statuses:")
        print(valid.loc[~valid["pm_feasible"], "acopf_termination_status"].value_counts(dropna=False))

    feasibility_type_rows = []
    for outage_type, group in valid.groupby("outage_type"):
        gy = group["pm_feasible"].to_numpy()
        gyp = group["gridsfm_feasible"].to_numpy()
        gtn, gfp, gfn, gtp = confusion_matrix(gy, gyp, labels=[False, True]).ravel()
        has_both_classes = np.unique(gy).size == 2
        specificity = gtn / (gtn + gfp) if (gtn + gfp) else np.nan
        feasibility_type_rows.append({
            "outage_type": outage_type, "n": len(group),
            "pm_feasible": int(gy.sum()), "pm_infeasible": int((~gy).sum()),
            "accuracy": accuracy_score(gy, gyp),
            "balanced_accuracy": balanced_accuracy_score(gy, gyp) if has_both_classes else np.nan,
            "precision_feasible": precision_score(gy, gyp, zero_division=0),
            "recall_feasible": recall_score(gy, gyp, zero_division=0),
            "specificity_infeasible": specificity,
            "infeasible_recall": specificity,
            "f1_feasible": f1_score(gy, gyp, zero_division=0),
            "mcc": matthews_corrcoef(gy, gyp) if has_both_classes else np.nan,
            "roc_auc": roc_auc_score(gy, group["gridsfm_feas_probability"]) if has_both_classes else np.nan,
            "pr_auc_feasible": average_precision_score(gy, group["gridsfm_feas_probability"]),
            "brier_score": brier_score_loss(gy, group["gridsfm_feas_probability"]),
            "tn": int(gtn), "fp": int(gfp), "fn": int(gfn), "tp": int(gtp),
            "specificity_note": "" if (gtn + gfp) else "Not evaluable: no PM-infeasible cases in this outage category",
        })
    feasibility_by_type = pd.DataFrame(feasibility_type_rows)
    feasibility_by_type.to_csv(outdir / "gridsfm_feasibility_by_outage_type.csv", index=False)
    false_feasible = valid.loc[~valid["pm_feasible"]].copy()
    useful_failure_cols = [c for c in (
        "outage_type", "outage_id", "gridsfm_feas_probability", "gridsfm_feasible",
        "gridsfm_branch_overload_count", "gridsfm_voltage_violation_count",
        "gridsfm_max_branch_overload_percent", "gridsfm_total_overload_percent",
        "p_balance_mae_pu", "p_balance_rmse_pu", "p_balance_max_pu",
        "q_balance_mae_pu", "q_balance_rmse_pu", "q_balance_max_pu",
        "acopf_termination_status", "acopf_primal_status",
        "pm_pf_voltage_violation_count", "pm_pf_branch_overload_count",
    ) if c in false_feasible.columns]
    false_feasible[useful_failure_cols].to_csv(
        outdir / "gridsfm_false_feasible_cases.csv", index=False
    )
    if "acopf_termination_status" in valid.columns:
        status_columns = [c for c in (
            "gridsfm_feas_probability", "gridsfm_branch_overload_count",
            "gridsfm_max_branch_overload_percent", "p_balance_mae_pu",
            "q_balance_mae_pu", "p_balance_max_pu", "q_balance_max_pu",
        ) if c in valid.columns]
        by_status = valid.groupby("acopf_termination_status")[status_columns].agg(
            ["count", "mean", "median", "max"]
        )
        by_status.to_csv(outdir / "gridsfm_diagnostics_by_pm_solver_status.csv")

    # Examine whether physical residuals and overload magnitudes rank the
    # PM-infeasible cases, even when the learned feasibility head is saturated.
    if (~y).any() and y.any():
        infeasible_target = ~y
        signal_rows = []
        signals = {
            "one_minus_feasibility_probability": 1.0 - valid["gridsfm_feas_probability"].astype(float),
            "predicted_branch_overload_count": valid["gridsfm_branch_overload_count"],
        }
        for column in (
            "gridsfm_max_branch_overload_percent", "gridsfm_total_overload_percent",
            "p_balance_mae_pu", "p_balance_max_pu", "q_balance_mae_pu", "q_balance_max_pu",
        ):
            if column in valid.columns:
                signals[column] = valid[column]
        for name, values in signals.items():
            values = pd.to_numeric(values, errors="coerce")
            keep = values.notna()
            if keep.sum() == 0 or values[keep].nunique() < 2:
                auc, ap = np.nan, np.nan
            else:
                auc = roc_auc_score(infeasible_target[keep], values[keep])
                ap = average_precision_score(infeasible_target[keep], values[keep])
            signal_rows.append({"signal": name, "n": int(keep.sum()),
                                "roc_auc_for_pm_infeasible": auc,
                                "average_precision_for_pm_infeasible": ap,
                                "score_direction": "higher means more infeasible"})
        pd.DataFrame(signal_rows).to_csv(
            outdir / "gridsfm_infeasibility_signal_metrics.csv", index=False
        )

    # A threshold sweep separates ranking quality from the operating point.
    threshold_rows = []
    for threshold in np.linspace(0.0, 1.0, 101):
        pred = p >= threshold
        t_n = int(((~y) & (~pred)).sum())
        f_p = int(((~y) & pred).sum())
        f_n = int((y & (~pred)).sum())
        t_p = int((y & pred).sum())
        feasible_recall = t_p / (t_p + f_n) if t_p + f_n else np.nan
        infeasible_recall = t_n / (t_n + f_p) if t_n + f_p else np.nan
        precision = t_p / (t_p + f_p) if t_p + f_p else 0.0
        f1 = 2 * precision * feasible_recall / (precision + feasible_recall) if precision + feasible_recall else 0.0
        threshold_rows.append({
            "threshold": threshold,
            "threshold_role": "Exploratory on this dataset; choose on validation data for final use",
            "accuracy": (t_p + t_n) / len(y) if len(y) else np.nan,
            "balanced_accuracy": (feasible_recall + infeasible_recall) / 2
            if np.isfinite(feasible_recall) and np.isfinite(infeasible_recall) else np.nan,
            "precision_feasible": precision,
            "feasible_recall": feasible_recall,
            "infeasible_recall_specificity": infeasible_recall,
            "f1_feasible": f1,
            "false_feasible_rate": f_p / (f_p + t_n) if f_p + t_n else np.nan,
            "false_infeasible_rate": f_n / (f_n + t_p) if f_n + t_p else np.nan,
            "tn": t_n, "fp": f_p, "fn": f_n, "tp": t_p,
        })
    threshold_table = pd.DataFrame(threshold_rows)
    threshold_table.to_csv(outdir / "gridsfm_feasibility_threshold_analysis.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(threshold_table["threshold"], threshold_table["balanced_accuracy"], label="Balanced accuracy")
    ax.plot(threshold_table["threshold"], threshold_table["feasible_recall"], label="Feasible recall")
    ax.plot(threshold_table["threshold"], threshold_table["infeasible_recall_specificity"], label="Infeasible recall / specificity")
    ax.set_xlabel("Feasibility probability threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.02)
    ax.set_title("Feasibility metrics across thresholds")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "10_feasibility_thresholds.png", dpi=180)
    plt.close(fig)

    print("\n=== OBJECTIVE ACCURACY ===")
    print("Cases:", len(both))
    print("MAE:", both["objective_abs_error"].mean())
    print("RMSE:", np.sqrt(np.mean(both["objective_signed_error"] ** 2)))
    print("MAPE (%):", both["objective_pct_error"].mean())
    print("Median APE (%):", both["objective_pct_error"].median())
    print("P90 APE (%):", both["objective_pct_error"].quantile(0.90))
    print("P95 APE (%):", both["objective_pct_error"].quantile(0.95))
    print("Mean signed bias:", both["objective_signed_error"].mean())
    for t in [1, 2, 5]:
        print(f"Within {t}%:", (both["objective_pct_error"] <= t).mean())

    print("\n=== CONSTRAINT QUALITY ===")
    print("PM OPF mean voltage violations:", valid["pm_opf_voltage_violation_count"].mean())
    print("PM OPF mean branch overloads:", valid["pm_opf_branch_overload_count"].mean())
    print("GridSFM mean voltage violations:", valid["gridsfm_voltage_violation_count"].mean())
    print("GridSFM mean branch overloads:", valid["gridsfm_branch_overload_count"].mean())
    print("GridSFM zero-overload rate:", (valid["gridsfm_branch_overload_count"] == 0).mean())

    # Physics, constraint-magnitude, and runtime diagnostics are produced by
    # the extended comparison runner. Summarize them by reference outcome.
    physics_columns = [c for c in (
        "p_balance_mae_pu", "p_balance_rmse_pu", "p_balance_max_pu",
        "q_balance_mae_pu", "q_balance_rmse_pu", "q_balance_max_pu",
        "p_balance_mae_mw", "p_balance_max_mw",
        "q_balance_mae_mvar", "q_balance_max_mvar",
        "gridsfm_maximum_voltage_violation_pu", "gridsfm_total_voltage_violation_pu",
        "gridsfm_max_branch_loading_percent", "gridsfm_max_branch_overload_percent",
        "gridsfm_mean_overload_percent_among_violated_branches",
        "gridsfm_total_overload_percent",
    ) if c in valid.columns]
    if physics_columns:
        physics_by_label = valid.groupby("pm_feasible")[physics_columns].agg(["count", "mean", "median", "max"])
        physics_by_label.to_csv(outdir / "gridsfm_physics_by_pm_feasibility.csv")
        print("\n=== PHYSICS / VIOLATION MAGNITUDES BY PM FEASIBILITY ===")
        print(physics_by_label.to_string())
        if {"p_balance_mae_pu", "q_balance_mae_pu"}.issubset(valid.columns):
            fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
            labels = [False, True]
            p_groups = [valid.loc[valid.pm_feasible == value, "p_balance_mae_pu"].dropna() for value in labels]
            q_groups = [valid.loc[valid.pm_feasible == value, "q_balance_mae_pu"].dropna() for value in labels]
            axes[0].boxplot(p_groups, tick_labels=["PM infeasible", "PM feasible"], showfliers=False)
            axes[0].set_ylabel("Active balance MAE (p.u.)")
            axes[1].boxplot(q_groups, tick_labels=["PM infeasible", "PM feasible"], showfliers=False)
            axes[1].set_ylabel("Reactive balance MAE (p.u.)")
            fig.suptitle("GridSFM AC power-balance residuals")
            fig.tight_layout()
            fig.savefig(outdir / "09_power_balance_residuals.png", dpi=180)
            plt.close(fig)

    runtime_columns = [c for c in (
        "pm_acopf_runtime_seconds", "gridsfm_inference_seconds", "speedup"
    ) if c in valid.columns]
    if runtime_columns:
        runtime_rows = []
        for column in runtime_columns:
            values = pd.to_numeric(valid[column], errors="coerce").dropna()
            runtime_rows.append({
                "metric": column, "n": int(values.size), "mean": values.mean(),
                "median": values.median(), "p90": values.quantile(.90),
                "p95": values.quantile(.95), "max": values.max(), "total": values.sum(),
            })
        pd.DataFrame(runtime_rows).to_csv(outdir / "gridsfm_benchmark_runtime_metrics.csv", index=False)
        if "pm_acopf_runtime_seconds" in valid.columns and "gridsfm_inference_seconds" in valid.columns:
            by_type_runtime = valid.groupby("outage_type")[[
                "pm_acopf_runtime_seconds", "gridsfm_inference_seconds", "speedup"
            ]].agg(["count", "mean", "median", lambda s: s.quantile(.90), lambda s: s.quantile(.95), "max", "sum"])
            by_type_runtime.to_csv(outdir / "gridsfm_benchmark_runtime_by_outage_type.csv")
            print("\n=== RUNTIME BY OUTAGE TYPE ===")
            print(by_type_runtime.to_string())

    print("\n=== GRIDSFM INFERENCE TIME ===")
    print(valid["gridsfm_inference_seconds"].describe(percentiles=[0.5, 0.9, 0.95, 0.99]))

    summary_rows = [
        ("Dataset", "Contingencies", float(len(valid))),
        ("Dataset", "Branch outages", float((valid["outage_type"] == "branch").sum())),
        ("Dataset", "Generator outages", float((valid["outage_type"] == "generator").sum())),
        ("Dataset", "PM feasible", float(valid["pm_feasible"].sum())),
        ("Dataset", "PM infeasible", float((~valid["pm_feasible"]).sum())),
        ("Feasibility", "Accuracy", accuracy_score(y, yp)),
        ("Feasibility", "Balanced accuracy", balanced_accuracy_score(y, yp)),
        ("Feasibility", "Precision feasible", precision_score(y, yp, zero_division=0)),
        ("Feasibility", "Recall feasible", recall_score(y, yp, zero_division=0)),
        ("Feasibility", "Specificity infeasible", float(tn / (tn + fp)) if (tn + fp) > 0 else np.nan),
        ("Feasibility", "F1 feasible", f1_score(y, yp, zero_division=0)),
        ("Feasibility", "MCC", matthews_corrcoef(y, yp)),
        ("Feasibility", "ROC AUC", roc_auc_score(y, p)),
        ("Feasibility", "PR AUC feasible", average_precision_score(y, p)),
        ("Feasibility", "Brier score", brier_value),
        ("Feasibility", "Prevalence-only Brier baseline", baseline_brier),
        ("Feasibility", "Brier skill vs prevalence baseline", brier_skill),
        ("Feasibility", "Expected calibration error, 10 bins", ece),
        ("Feasibility", "True negatives", float(tn)),
        ("Feasibility", "False positives", float(fp)),
        ("Feasibility", "False negatives", float(fn)),
        ("Feasibility", "True positives", float(tp)),
        ("Objective", "Cases compared", float(len(both))),
        ("Objective", "MAE", both["objective_abs_error"].mean()),
        ("Objective", "RMSE", np.sqrt(np.mean(both["objective_signed_error"] ** 2))),
        ("Objective", "MAPE percent", both["objective_pct_error"].mean()),
        ("Objective", "Median absolute percent error", both["objective_pct_error"].median()),
        ("Objective", "90th percentile percent error", both["objective_pct_error"].quantile(0.90)),
        ("Objective", "95th percentile percent error", both["objective_pct_error"].quantile(0.95)),
        ("Objective", "Mean signed bias", both["objective_signed_error"].mean()),
        ("Objective", "Within 1 percent", float((both["objective_pct_error"] <= 1).mean())),
        ("Objective", "Within 2 percent", float((both["objective_pct_error"] <= 2).mean())),
        ("Objective", "Within 5 percent", float((both["objective_pct_error"] <= 5).mean())),
        ("Constraints", "PM OPF mean voltage violations", valid["pm_opf_voltage_violation_count"].mean()),
        ("Constraints", "PM OPF mean branch overloads", valid["pm_opf_branch_overload_count"].mean()),
        ("Constraints", "GridSFM mean voltage violations", valid["gridsfm_voltage_violation_count"].mean()),
        ("Constraints", "GridSFM mean branch overloads", valid["gridsfm_branch_overload_count"].mean()),
        ("Constraints", "GridSFM zero-overload rate", float((valid["gridsfm_branch_overload_count"] == 0).mean())),
        ("Runtime", "GridSFM mean inference seconds", valid["gridsfm_inference_seconds"].mean()),
        ("Runtime", "GridSFM median inference seconds", valid["gridsfm_inference_seconds"].median()),
        ("Runtime", "GridSFM p95 inference seconds", valid["gridsfm_inference_seconds"].quantile(0.95)),
    ]
    pd.DataFrame(summary_rows, columns=["section", "metric", "value"]).to_csv(
        outdir / "gridsfm_benchmark_summary.csv", index=False
    )

    by_outage_rows = []
    for outage_type, group in valid.groupby("outage_type"):
        y = group["pm_feasible"].to_numpy()
        yp = group["gridsfm_feasible"].to_numpy()
        p = group["gridsfm_feas_probability"].astype(float).to_numpy()
        row = {
            "outage_type": outage_type,
            "n": int(len(group)),
            "pm_feasible": int(group["pm_feasible"].sum()),
            "pm_infeasible": int((~group["pm_feasible"]).sum()),
            "accuracy": accuracy_score(y, yp),
            "balanced_accuracy": balanced_accuracy_score(y, yp) if np.unique(y).size == 2 else np.nan,
            "recall_feasible": recall_score(y, yp, zero_division=0),
            "specificity_infeasible": (
                np.nan
                if (~y).sum() == 0
                else ((~y) & (~yp.astype(bool))).sum() / ((~y).sum())
            ),
            "specificity_note": (
                "Not evaluable: no PM-infeasible cases in this outage category"
                if (~y).sum() == 0 else ""
            ),
            "roc_auc": np.nan if np.unique(y).size < 2 else roc_auc_score(y, p),
            "objective_mape_percent": np.nan,
            "objective_median_ape_percent": np.nan,
            "grid_mean_overloads": group["gridsfm_branch_overload_count"].mean(),
            "grid_mean_runtime_s": group["gridsfm_inference_seconds"].mean(),
        }
        feasible_obj = group[group["pm_feasible"] & group["gridsfm_feasible"]]
        if not feasible_obj.empty:
            row["objective_mape_percent"] = feasible_obj["objective_pct_error"].mean()
            row["objective_median_ape_percent"] = feasible_obj["objective_pct_error"].median()
        by_outage_rows.append(row)
    pd.DataFrame(by_outage_rows).to_csv(outdir / "gridsfm_benchmark_by_outage_type.csv", index=False)

    valid_with_severity = valid.copy()
    valid_with_severity["pf_severity"] = (
        valid_with_severity["pm_pf_voltage_violation_count"].fillna(0).astype(float)
        + valid_with_severity["pm_pf_branch_overload_count"].fillna(0).astype(float)
    )
    severity_labels = ["PF severity <= 5", "PF severity 6-7", "PF severity >= 8"]
    valid_with_severity["severity_bin"] = pd.cut(
        valid_with_severity["pf_severity"],
        bins=[-1, 5, 7, np.inf],
        labels=severity_labels,
        include_lowest=True,
    )
    severity_rows = []
    for label in severity_labels:
        group = valid_with_severity[valid_with_severity["severity_bin"] == label].copy()
        if group.empty:
            continue
        feasible_obj = group[group["pm_feasible"] & group["gridsfm_feasible"]]
        severity_rows.append({
            "severity_bin": label,
            "n": int(len(group)),
            "feasibility_accuracy": float(group["feasibility_match"].mean()),
            "grid_feas_probability": float(group["gridsfm_feas_probability"].mean()),
            "objective_mape_percent": float(feasible_obj["objective_pct_error"].mean()) if not feasible_obj.empty else np.nan,
            "grid_mean_overloads": float(group["gridsfm_branch_overload_count"].mean()),
        })
    pd.DataFrame(severity_rows).to_csv(outdir / "gridsfm_benchmark_by_severity.csv", index=False)

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    cm = np.array([[tn, fp], [fn, tp]])
    ax.imshow(cm)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["GridSFM infeasible", "GridSFM feasible"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["PM infeasible", "PM feasible"])
    ax.set_xlabel("GridSFM prediction")
    ax.set_ylabel("PowerModels reference")
    ax.set_title("Feasibility confusion matrix at threshold 0.5")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(outdir / "01_feasibility_confusion_matrix.png", dpi=180)
    plt.close(fig)

    # Probability distributions
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.hist(valid.loc[~valid["pm_feasible"], "gridsfm_feas_probability"], bins=30, alpha=0.6, label="PM infeasible")
    ax.hist(valid.loc[valid["pm_feasible"], "gridsfm_feas_probability"], bins=30, alpha=0.6, label="PM feasible")
    ax.axvline(0.5, linestyle="--", label="Threshold 0.5")
    ax.set_xlabel("GridSFM feasibility probability")
    ax.set_ylabel("Contingency count")
    ax.set_title("GridSFM feasibility scores vs PowerModels reference")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "02_feasibility_probability_distribution.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    if not calibration.empty:
        ax.plot(calibration["mean_predicted_probability"],
                calibration["observed_feasible_fraction"], marker="o", label="GridSFM")
    ax.set_xlabel("Mean predicted feasibility probability")
    ax.set_ylabel("Observed PowerModels feasible fraction")
    ax.set_title("Feasibility reliability diagram")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "11_feasibility_calibration.png", dpi=180)
    plt.close(fig)

    # ROC curve
    # The outage-type summary loop reuses local names; restore the full-dataset
    # vectors here so the ROC plot is not accidentally based on its last group.
    roc_y = valid["pm_feasible"].to_numpy()
    roc_p = valid["gridsfm_feas_probability"].astype(float).to_numpy()
    fpr, tpr, _ = roc_curve(roc_y, roc_p)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(fpr, tpr, label=f"ROC AUC = {roc_auc_score(roc_y, roc_p):.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Feasibility discrimination")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "03_feasibility_roc_curve.png", dpi=180)
    plt.close(fig)

    # Objective scatter
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.scatter(both["pm_objective"], both["gridsfm_objective"], s=18, alpha=0.55)
    lo = min(both["pm_objective"].min(), both["gridsfm_objective"].min())
    hi = max(both["pm_objective"].max(), both["gridsfm_objective"].max())
    ax.plot([lo, hi], [lo, hi], linestyle="--", label="Perfect agreement")
    ax.set_xlabel("PowerModels AC-OPF objective")
    ax.set_ylabel("GridSFM predicted objective")
    ax.set_title("Post-contingency objective comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "04_objective_scatter.png", dpi=180)
    plt.close(fig)

    # Objective error distribution
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.hist(both["objective_pct_error"], bins=45)
    ax.axvline(both["objective_pct_error"].median(), linestyle="--",
               label=f"Median = {both['objective_pct_error'].median():.2f}%")
    ax.set_xlabel("Absolute objective error (%)")
    ax.set_ylabel("Contingency count")
    ax.set_title("GridSFM objective error distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "05_objective_error_distribution.png", dpi=180)
    plt.close(fig)

    # Constraint violations
    stages = ["PowerModels PF", "PowerModels AC-OPF", "GridSFM prediction"]
    v = [
        valid["pm_pf_voltage_violation_count"].mean(),
        valid["pm_opf_voltage_violation_count"].mean(),
        valid["gridsfm_voltage_violation_count"].mean(),
    ]
    o = [
        valid["pm_pf_branch_overload_count"].mean(),
        valid["pm_opf_branch_overload_count"].mean(),
        valid["gridsfm_branch_overload_count"].mean(),
    ]
    x = np.arange(len(stages))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.bar(x - width/2, v, width, label="Voltage violations")
    ax.bar(x + width/2, o, width, label="Branch overloads")
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylabel("Mean violation count per contingency")
    ax.set_title("Constraint violations before and after corrective optimization")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "06_constraint_violations.png", dpi=180)
    plt.close(fig)

    # PF severity vs feasibility agreement
    valid = valid.copy()
    valid["pf_severity"] = (
        valid["pm_pf_voltage_violation_count"].fillna(0).astype(float)
        + valid["pm_pf_branch_overload_count"].fillna(0).astype(float)
    )
    severity_labels = ["PF severity <= 5", "PF severity 6-7", "PF severity >= 8"]
    severity_bins = pd.cut(
        valid["pf_severity"],
        bins=[-1, 5, 7, np.inf],
        labels=severity_labels,
        include_lowest=True,
    )
    severity_agreement = (
        valid.assign(severity_bucket=severity_bins)
        .groupby("severity_bucket")["feasibility_match"]
        .mean()
        .reindex(severity_labels)
        .mul(100)
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(severity_agreement.index, severity_agreement.values, color="tab:blue")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Feasibility agreement (%)")
    ax.set_xlabel("Post-contingency PF violation severity")
    ax.set_title("GridSFM feasibility agreement declines for more severe contingencies")
    for bar, value in zip(bars, severity_agreement.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 2, f"{value:.1f}%", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(outdir / "07_feasibility_agreement_by_pf_severity.png", dpi=180)
    plt.close(fig)

    # Inference time by outage type
    by_outage = (
        valid.groupby("outage_type")["gridsfm_inference_seconds"]
        .mean()
        .reindex(["branch", "generator"])
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(by_outage.index, by_outage.values, color="tab:blue")
    ax.set_ylim(0, max(by_outage.values) * 1.2 if len(by_outage) else 1)
    ax.set_ylabel("Mean GridSFM inference time (s)")
    ax.set_xlabel("Contingency type")
    ax.set_title("GridSFM inference time by outage type")
    for bar, value in zip(bars, by_outage.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.3f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(outdir / "08_gridsfm_inference_time_by_outage_type.png", dpi=180)
    plt.close(fig)

if __name__ == "__main__":
    main()
