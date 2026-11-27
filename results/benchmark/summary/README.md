# GridSFM N-1 Physics Diagnostics — 2026-10-06

## Dataset and interpretation

This analysis covers 899 branch and generator contingencies. PowerModels AC-OPF is the solver-based feasibility reference. The 114 reference-infeasible cases are all branch outages; 108 ended `LOCALLY_INFEASIBLE`, four `TIME_LIMIT`, and two `OTHER_ERROR`. Keep the six timeout/error cases distinct from solver-reported local infeasibility when interpreting classifier performance.

## Main findings

- At the 0.5 feasibility threshold, GridSFM called 112 of 114 PowerModels-infeasible cases feasible. Specificity was 1.8%, balanced accuracy 50.6%, and MCC 0.042. The classifier score is therefore not a safe infeasibility screen in this run.
- The feasibility score is overconfident: its Brier score (0.126) is worse than a constant prevalence-only predictor (0.111), with negative Brier skill (-0.136) and 10-bin ECE 0.124. 890 of 899 scores fall in the 0.9–1.0 bin, where the observed feasible fraction is 87.5% despite a mean score of 99.5%.
- GridSFM's mean nodal active-balance MAE was 0.168 p.u. for reference-infeasible cases and 0.156 p.u. for feasible cases; active-balance MAE alone did not separate the classes well. Mean reactive-balance MAE was 0.289 p.u. versus 0.135 p.u.; maximum active and reactive residuals also rose for infeasible cases. These are useful diagnostic signals, not proof of the cause of AC-OPF infeasibility.
- Across this dataset, the ROC AUC for ranking reference-infeasible cases was 0.885 for maximum active residual, 0.834 for reactive residual MAE, and 0.800 for maximum reactive residual. These exploratory, in-sample values need validation before using residual cutoffs as a screening rule.
- The learned feasibility probabilities are highly concentrated near one in both classes. Raising the threshold to 0.99 increased infeasible specificity to 26.3%, while still labeling 84 infeasible cases feasible and reducing feasible recall to 95.2%.
- Predicted voltage violations are zero across the dataset because GridSFM constrains its voltage head to the bus limits. This metric alone cannot explain infeasible-case classification here. Predicted branch overload magnitudes are somewhat higher for infeasible cases, but overlap substantially.
- Median GridSFM inference time was 0.289 s, compared with 1.114 s median PowerModels AC-OPF time. The median of per-case speedup ratios was about 3.75×; speedup outliers make the mean ratio larger.

## Power-balance definition

Residuals aggregate GridSFM's AC branch flows at each bus, then compare them against generator injection, load demand, and shunt injection using the same sign convention as GridSFM's physics stress calculation. Residuals are reported in p.u. and converted to MW/MVAr using a 100 MVA base. The calculation is a check of the predicted AC operating point and its branch flows; it is not the PowerModels infeasibility certificate.

## Next checks

1. Separate local infeasibility from timeout and solver errors in all classifier summaries.
2. Inspect the 112 false-feasible branch outages by branch ID, PF overload severity, maximum P/Q residual, and maximum branch overload. Compare them against matched feasible branch outages.
3. Compare feasibility-head scores with physics-stress inputs or per-component violation predictions to determine whether the head is ignoring or miscalibrated on stress features.
4. Evaluate any candidate residual or probability threshold on a separate validation set. The threshold sweep in this folder is exploratory and must not be treated as a final operating point.

## Files

[`case500_n1_powermodels_vs_gridsfm_20261006_physics.csv`](../case500_n1_powermodels_vs_gridsfm_20261006_physics.csv) contains per-contingency outputs. The benchmark rerun generates `_bus.csv`, `_generator.csv`, and `_branch.csv` sidecars with detailed comparisons. The CSVs in this directory summarize feasibility, physics, runtime, outage type, solver status, false-feasible cases, calibration, and threshold behavior. Run the benchmark analyzer to generate PNGs for classification, calibration, and balance and threshold diagnostics.
