# GridSFM Benchmark Summary

Updated: 2026-10-10

## Follow-up: separate P/Q limits and audit predicted operating points

The [2026-10-10 report](physics-audit.md) adds 344 controlled P-only/Q-only OPFs, strict follow-ups for two special cases, and an independent physics audit of all 899 GridSFM predictions and all 785 feasible PowerModels references. Per-case results are in [114 PowerModels failures](https://github.com/satyakibanik/physics-aware-gridsfm-evaluation/blob/main/results/physics-audit/pm_failed_gridsfm_caveats.csv) and [780 jointly classified feasible cases](https://github.com/satyakibanik/physics-aware-gridsfm-evaluation/blob/main/results/physics-audit/joint_feasible_case_differences.csv).

Of the 86 cases previously solved after joint generator-bound relaxation, **85 solve with only generator P bounds widened while retaining original thermal and voltage limits**. The remaining case, outage 432, requires both P and Q capability relaxation: its island at bus 330 demands 28.607 MW and 6.953 MVAr, but its generators have total Pmax=4 MW and Qmax=1.864 MVAr. Q-only relaxation resolves none of the 86. Outage 424 initially returned nearly feasible; a strict follow-up returned FEASIBLE_POINT with maximum modified-model constraint violation 4.1e-11. The strict combined-P/Q follow-up for 432 had maximum violation 1.1e-11. Relaxed OPFs remain diagnostic interventions; they do not satisfy the original generator limits.

Topology and island capacity bounds explain the original 114 failures more specifically:

| Diagnosis | Cases |
|---|---:|
| Island minimum active generation exceeds local load plus maximum allowable losses | 90 |
| Load island has no generator | 19 |
| Island lacks both P and Q capability (outage 432) | 1 |
| Thermal limits implicated by a successful thermal-relaxed solve | 3 |
| Solver restoration failure remains unresolved (outage 261) | 1 |

The 90 minimum-generation cases include all four original timeouts and restoration-failure case 521. Their solver statuses alone remain inconclusive, but the independent capacity inequalities establish a conflict with the original operating limits. Thermal attribution for outages 70, 82 and 277 remains an intervention-based diagnosis rather than a global infeasibility proof.

**Unit correction:** the previous `load_mw_without_generation` column omitted the conversion from PowerModels' per-unit demand. The 19 load-only islands strand **14.2–157.1 MW**, rather than 0.142–1.571 MW. The earlier diagnostic exporter and report have been corrected; the new island CSV uses the exact parsed demand.

GridSFM's probability head and its operating point have different outcomes. Of the 114 PowerModels failures, GridSFM labels 112 feasible; all 112 have nodal active and reactive imbalance, and 108 have thermal overloads. Across all 114 failures, all fail balance and 110 have overloads. In the 780 jointly classified feasible cases, all GridSFM points fail P/Q balance and 772 have overloads. These findings persist even with a loose 10 MW/MVAr maximum nodal residual threshold. No predicted generator, voltage or angle bound violations were found at the documented tolerance; generator and voltage heads clip outputs into their bounds. Thus bounded individual outputs coexist with an inconsistent network operating point.

For the same 780 cases, mean per-case VM MAE is 0.002224 pu; aligned angle MAE is about 1.056 degrees; generator Pg/Qg MAE is 1.02 MW/5.00 MVAr; directional branch P/Q MAE is 11.35 MW/6.41 MVAr; and apparent-power MAE is 11.20 MVA. Mean total Pg is 83.61 MW lower, total Qg is 60.15 MVAr higher, and branch real losses are 41.59 MW higher than PowerModels. Objective MAPE remains 0.984%, with a signed bias of -0.952%. These apparent cost reductions cannot be treated as feasible savings.

Mean nodal P/Q MAE for the 780 is 15.58 MW/13.35 MVAr, and mean per-case maximum residuals are 118.82 MW/144.98 MVAr. The reference check supports the implementation: across all 785 feasible PowerModels sidecars, the worst nodal residuals were 2.8e-8 MW and 2.3e-7 MVAr. GridSFM's independent double-precision flow recomputation differs from its stored float32 flows by at most 0.0251 MW/MVAr, far below its balance errors. Branch flows are derived from predicted voltages through AC pi models; the main inconsistency is between those flows and predicted generator injections.

Remaining work: investigate outage 261, test AC feasibility repair of GridSFM predictions, and evaluate how repair changes objective accuracy and runtime. Object-level hotspots and per-case caveats are provided in the new report directory.

## Scope and artifacts

The case500 N-1 run compares GridSFM predictions with PowerModels AC-OPF for 899 contingencies: 728 branch outages and 171 generator outages. PowerModels is the solver-based reference in this analysis, not absolute physical ground truth.

The original comparison outputs are `case500_n1_powermodels_vs_gridsfm_20261006.csv` and its `_bus.csv`, `_generator.csv`, and `_branch.csv` detail files. A second, identical inference pass added physics, constraint-magnitude, and runtime diagnostics in [`case500_n1_powermodels_vs_gridsfm_20261006_physics.csv`](https://github.com/satyakibanik/physics-aware-gridsfm-evaluation/blob/main/results/benchmark/case500_n1_powermodels_vs_gridsfm_20261006_physics.csv) and sibling detail files. The original scalar predictions and regression metrics match between the two runs. The analyzer outputs are in [the benchmark summary](https://github.com/satyakibanik/physics-aware-gridsfm-evaluation/blob/main/results/benchmark/summary/README.md).

## Results

### Feasibility classification

PowerModels labeled 785 cases feasible and 114 infeasible. All 114 infeasible cases were branch outages; no generator outage was labeled infeasible.

At GridSFM's 0.5 threshold:

| PowerModels reference | GridSFM feasible | GridSFM infeasible |
|---|---:|---:|
| Feasible | 780 | 5 |
| Infeasible | 112 | 2 |

This gives 87.0% accuracy, 50.6% balanced accuracy, 99.4% feasible recall, 1.8% infeasible recall/specificity, and MCC 0.042. The high ordinary accuracy is mostly explained by the large feasible class; it hides that GridSFM marked 112 of 114 reference-infeasible cases feasible. The current feasibility head is not reliable as an infeasibility screen.

PowerModels solver statuses for those 114 cases were 108 `LOCALLY_INFEASIBLE`, four `TIME_LIMIT`, and two `OTHER_ERROR`. Subsequent retries ended at iteration limits or restoration failures. The October 10 island-capacity analysis independently explains five of those six; outage 261 remains unresolved.

### Probability quality and thresholds

The GridSFM feasibility score is a model probability estimate, not a constraint certificate. Its ROC AUC for ranking feasible cases above infeasible cases was 0.747, while the fixed 0.5 classification had poor infeasible detection. Scores are heavily saturated: 890 cases scored from 0.9 to 1.0, with mean score 0.995 and observed feasible fraction 87.5% in that bin.

The Brier score was 0.126, worse than the 0.111 Brier score from always predicting the dataset's feasible prevalence. Brier skill was -0.136 and 10-bin expected calibration error was 0.124, indicating substantial overconfidence. At threshold 0.99, infeasible recall rose to 26.3%, but 84 of 114 infeasible cases were still called feasible; feasible recall fell to 95.2%. The threshold sweep is exploratory on this same dataset and is not a validated operating point.

### Objective and detailed outputs

Objective errors were calculated for 780 cases where both GridSFM and PowerModels classified the case feasible and the reference objective was available. Mean MAPE was 0.98%, median 0.78%, P90 1.63%, and P95 2.15%. 93.7% were within 2% and 99.6% within 5%. Mean signed objective error was -4,361 in the case's objective units, so GridSFM tended to underpredict the objective.

For the 785 PowerModels-feasible cases with sidecars, mean per-contingency VM MAE was 0.00226 p.u.; mean VA MAE was 0.0187 radians; mean Pg MAE was 0.0104 p.u.; mean Qg MAE was 0.0505 p.u.; mean branch P/Q MAE was 0.114/0.0648 p.u.; and mean branch Smax MAE was 0.112 p.u. These errors describe regression against feasible AC-OPF sidecars and do not establish feasibility on the 114 infeasible cases.

### Constraint magnitudes and power balance

GridSFM predicted no voltage-limit violations in any case. Its voltage head clips predictions to bus limits, so this zero count is built into the output range and does not show that the full AC solution is feasible.

GridSFM averaged 2.08 overloaded branches per contingency, versus 0.0022 AC-OPF overloads for PowerModels-feasible cases. The mean maximum GridSFM overload was 9.51% in the reference-infeasible group and 6.84% in the feasible group; these distributions overlap and are not a standalone classifier.

Power-balance residuals aggregate predicted branch flows at each bus and compare them with generation, load, and shunt injections using GridSFM's sign convention. Values are reported in p.u. and converted using a 100 MVA base. Mean per-contingency residuals were:

| Residual | PM-infeasible group | PM-feasible group |
|---|---:|---:|
| Active balance MAE | 0.168 p.u. (16.8 MW) | 0.156 p.u. (15.6 MW) |
| Reactive balance MAE | 0.289 p.u. (28.9 MVAr) | 0.135 p.u. (13.5 MVAr) |
| Maximum active residual, averaged across cases | 1.96 p.u. | 1.20 p.u. |
| Maximum reactive residual, averaged across cases | 4.43 p.u. | 1.49 p.u. |

Active MAE alone barely separated the classes. Reactive MAE and maximum P/Q residuals were larger for reference-infeasible cases. As exploratory univariate signals for ranking infeasible cases, maximum active residual had ROC AUC 0.885, reactive MAE 0.834, and maximum reactive residual 0.801. These values were measured on the same 899 cases and require validation before use as screening thresholds.

The residual sign convention was checked against a PowerModels AC-OPF solution for branch outage 1: PM active and reactive balance MAE were approximately 2.4e-14 and 7.6e-14 p.u., respectively. That check supports the topology, units, and sign handling for that case. The residuals remain diagnostics; they are not an AC-OPF infeasibility certificate.

### Runtime

| Method | Mean | Median | P90 | P95 | Maximum | Total across 899 cases |
|---|---:|---:|---:|---:|---:|---:|
| PowerModels AC-OPF | 1.535 s | 1.114 s | 1.648 s | 1.929 s | 62.896 s | 1,379.8 s |
| GridSFM inference | 0.300 s | 0.289 s | 0.313 s | 0.334 s | 0.870 s | 269.5 s |

Median per-case speedup was 3.75x. The ratio of total runtimes was 5.12x; a small number of long PowerModels solves lift the mean. By outage type, mean speedup ratios were 5.59x for branch outages and 3.61x for generator outages. Model loading was outside the per-contingency GridSFM inference timer.

## Gotchas and limits

- AC-OPF sidecars intentionally contain only feasible PowerModels solutions. Therefore, PowerModels voltage and thermal violation magnitudes are missing for the 114 infeasible cases; GridSFM magnitudes and residuals are available for all 899 cases.
- PowerModels' PF outputs include violation counts/details but not bus/branch PF solution sidecars. To compare violation magnitudes against the post-contingency PF reference for infeasible cases, the Julia runner would need to save PF voltages and branch flows as additional sidecars.
- Generator-outage specificity is unevaluable because the reference set contains no infeasible generator outages. Do not interpret its high accuracy as evidence of infeasibility detection.
- A balanced nodal P/Q result is necessary for a physical AC operating point but does not guarantee voltage, thermal, generator-limit, or AC-OPF feasibility.
- The feasibility labels inherit solver outcomes. A timeout or solver error should not automatically be equated with physical infeasibility.
- Objective and bus/generator/branch regression metrics are available only for cases with feasible PowerModels AC-OPF sidecars.
- Thresholds, AUCs for diagnostic features, and class comparisons are exploratory and in-sample. Avoid selecting a final screening rule from these same 899 cases.

## Takeaways

1. GridSFM is fast and its objective prediction error is low on the feasible cases compared.
2. Its current feasibility probabilities are overconfident and miss nearly all PowerModels-infeasible branch outages at threshold 0.5.
3. The P/Q residual checks revealed physical inconsistency in predicted operating points, with substantially larger reactive residuals in the reference-infeasible group. Maximum active residual and reactive MAE ranked those cases better than the feasibility score's default classification, but need held-out validation.
4. Thermal overloads are common in GridSFM outputs even for PowerModels-feasible cases, and the voltage head's clipping makes voltage-violation counts uninformative here.
5. Use GridSFM as a fast approximate predictor only with independent feasibility verification for now; these results do not support replacing AC-OPF or using its current feasibility head as a safe screening gate.

## Further investigation

1. Review the 112 false-feasible branch outages in [gridsfm_false_feasible_cases.csv](https://github.com/satyakibanik/physics-aware-gridsfm-evaluation/blob/main/results/benchmark/summary/gridsfm_false_feasible_cases.csv), ranked by P/Q residual and overload magnitude. Compare them with matched feasible branch outages.
2. Continue investigating restoration-failure outage 261. The four timeouts and restoration-failure outage 521 are independently explained by island minimum-generation conflicts in the October 10 audit.
3. Save the feasibility logit and component-level physics-stress inputs from inference. Check whether high residual/overload signals are reaching the feasibility head and whether the head saturates near one despite them.
4. Inspect label construction, training distribution, and out-of-distribution indicators for branch outages, since all reference-infeasible cases are branch outages while all generator outages are reference-feasible.
5. Add PowerModels PF bus-voltage and branch-flow sidecars to measure reference PF violation magnitudes for cases with infeasible OPF results.
6. Validate any residual-based or probability-based screening rule on a separate validation set, then evaluate once on an untouched test set. Include missed-infeasible counts and class-specific recall, not accuracy alone.

## Reproduction

The diagnostic runner is [run_gridsfm_n1_compare.py](https://github.com/satyakibanik/physics-aware-gridsfm-evaluation/blob/main/scripts/python/run_gridsfm_n1_compare.py); the analysis and generated tables/plots are produced by [analyze_gridsfm_benchmarks.py](https://github.com/satyakibanik/physics-aware-gridsfm-evaluation/blob/main/scripts/python/analyze_gridsfm_benchmarks.py). The analyzer output folder contains feasibility-by-outage-type and solver-status summaries, runtime summaries, calibration and threshold tables, the false-feasible case list, and figures.
