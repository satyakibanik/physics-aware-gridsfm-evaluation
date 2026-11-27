# PowerModels / GridSFM case500 follow-up

Updated 2026-10-10. Original feasibility classifications and solver statuses are retained. Independent island capacity checks now diagnose all four timeout cases and restoration-failure case 521; restoration-failure case 261 remains unresolved.

Verified 114 original PowerModels failures, 112 GridSFM-feasible predictions among them, and 780 jointly classified feasible cases.

## Separate generator P and Q limits

The solver CSV tests P-only and Q-only relaxations independently, both under original thermal/voltage limits and under the earlier relaxed thermal/voltage context. Each solve records primal status and Ipopt raw status. Nearly feasible and locally solved points remain distinct. Widening a bound is a diagnostic intervention, not an admissible OPF solution.

- `original_P`: 84/86 feasible; termination counts {'LOCALLY_SOLVED': 84, 'ALMOST_LOCALLY_SOLVED': 1, 'LOCALLY_INFEASIBLE': 1}.
- `original_Q`: 0/86 feasible; termination counts {'LOCALLY_INFEASIBLE': 86}.
- `tv_P`: 85/86 feasible; termination counts {'LOCALLY_SOLVED': 85, 'TIME_LIMIT': 1}.
- `tv_Q`: 0/86 feasible; termination counts {'LOCALLY_INFEASIBLE': 85, 'TIME_LIMIT': 1}.

Strict follow-up for outage 424 (original_P): LOCALLY_SOLVED, FEASIBLE_POINT, maximum modified-model constraint violation 4.1146e-11.

Strict follow-up for outage 432 (original_PQ): LOCALLY_SOLVED, FEASIBLE_POINT, maximum modified-model constraint violation 1.0551e-11.

Final per-case split conclusions (including strict follow-ups):

- P_only_sufficient_with_original_thermal_voltage_limits: 85.
- P_and_Q_both_required_with_original_thermal_voltage_limits: 1.

Outage 432 islands bus 330. Its load is 28.607 MW and 6.953 MVAr, but the generators have total Pmax=4 MW and Qmax=1.864 MVAr. Both capability ranges must be widened to balance that component. For the other 85 generator-limit cases, P-only relaxation is sufficient with the original thermal and voltage bounds.

PowerModels failure diagnoses from independent topology/limit checks:

- island_excess_mandatory_Pmin: 90 cases.
- load_island_without_generator: 19 cases.
- thermal_limits_implicated: 3 cases.
- solver_outcome_unresolved: 1 cases.
- island_insufficient_Pmax: 1 cases.

## Islanding and correction of the previous MW column

The earlier load_mw_without_generation field mistakenly reported per-unit demand as MW. The 19 generator-free islands strand 14.2–157.1 MW on the 100 MVA base. island_components.csv now reports demand, generator P/Q bounds, and a conservative thermal-loss upper bound for every disconnected component. A positive proven_pmin_excess_mw means minimum generation exceeds the maximum load-plus-loss absorption possible under the original limits. A positive proven_pmax_shortfall_mw means maximum generation cannot supply the island load.

## Caveats in GridSFM-feasible predictions

The feasibility probability is distinct from the predicted operating point. We check original generator bounds, voltages, angle differences, thermal ratings, independent AC branch equations, and nodal P/Q balance. Audit tolerances are 1e-4 pu for balance, 1e-3 pu for float32-derived flow consistency, and 1e-5 pu for bound violations. Threshold sensitivity is reported separately. These are engineering diagnostics, not fitted classification cutoffs.

For 114 PowerModels failures, 0/114 GridSFM operating points pass all audited necessary conditions. Mean nodal active/reactive MAE: 16.76 MW / 28.86 MVAr; mean per-case maximum: 195.7 MW / 442.9 MVAr. Thermal violations occur in 110 cases.

For 780 jointly feasible classifications, 0/780 GridSFM operating points pass all audited necessary conditions. Mean nodal active/reactive MAE: 15.58 MW / 13.35 MVAr; mean per-case maximum: 118.8 MW / 145 MVAr. Thermal violations occur in 772 cases.

Among the 112 failed-PowerModels cases classified feasible by GridSFM, all 112 fail both nodal P and Q balance; 108 have thermal overloads and 108 have independently established island power incompatibility. None violate the audited generator P/Q, voltage, or branch-angle bounds. These caveat categories overlap.

Voltage and generator outputs use the model's bounded output transform; compliance with those bounds can coexist with failed power balance. Branch flows are computed from predicted voltage magnitudes and angles using AC pi models, so there is no independent branch-flow head to adjust balance afterward. The audit cross-checks those derived flows with PowerModels parameters.

The GridSFM double-precision recomputation differs from stored float32 branch flows by at most 0.025076 MW/MVAr. This small numerical difference is well below the nodal balance failures, and is not classified as an independent branch-equation failure at the documented flow tolerance.

## Main differences within the same 780 cases

These metrics use only the exact jointly classified feasible cohort. Regression closeness does not imply that the predicted point satisfies the AC constraints.

- Voltage magnitude MAE (pu): 0.002224.
- Aligned angle MAE (degrees): 1.056.
- Generator P MAE (MW): 1.02.
- Generator Q MAE (MVAr): 5.002.
- Directional branch P MAE (MW): 11.35.
- Directional branch Q MAE (MVAr): 6.409.
- Branch apparent-power MAE (MVA): 11.2.
- Branch loading MAE (percentage points): 2.632.
- Angle MAE after aligning each disconnected component separately: 1.055 degrees.
- Objective mean absolute percentage error: 0.9839%; mean signed percentage difference: -0.9517%.
- pg_total_difference_mw: mean -83.61, median -67.84.
- qg_total_difference_mvar: mean 60.15, median 61.96.
- real_loss_difference_mw: mean 41.59, median 41.62.

The small voltage/angle errors can produce larger flow changes on low-impedance branches. The object-ranking files show, for example, about 120.84 MW mean absolute P-flow error on branch 59 and 113.84 MW on branch 408; both have reactance around 0.001 pu. Generator 92 has about 29.88 MW Pg MAE, generator 80 about 25.51 MW, and generator 8 about 39.46 MVAr Qg MAE. These localized changes are larger than the all-object averages.

## Independent reference verification

Checked all 785 feasible PowerModels sidecar solutions. Worst active/reactive nodal residuals: 2.79518e-08 MW / 2.32685e-07 MVAr. Maximum independently recomputed branch-flow discrepancy: 9.36362e-11 MW/MVAr. Failed PowerModels cases have no feasible-reference dispatch/voltage sidecar, so paired regression metrics for those cases are unavailable. Returned PF candidate values are not used as feasible references.

## Output files

- pm_failed_gridsfm_caveats.csv: 114 failure cases and GridSFM constraint caveats.
- joint_feasible_case_differences.csv: 780 paired cases, constraints and signed aggregate differences.
- caveat_categories.csv / cohort_metric_summary.csv: cohort and cause summaries.
- island_components.csv / generator_pq_split.csv / relaxed_dispatch_bound_excess.csv: solver and topology evidence.
- violation_details.csv / worst_bus_residuals.csv: specific buses, generators and branches.
- largest_bus_changes.csv / largest_generator_changes.csv / largest_branch_changes.csv: object-level changes in the 780 cases.

Remaining questions include restoration failure 261, initialization sensitivity, and whether an AC repair/projection can make GridSFM predictions feasible without losing their speed advantage. Lower predicted objective values require feasibility repair before being interpreted as cost improvements.
