# Recompute the case500 benchmark and physics audit

Run from the repository root in a separate clone so you can replace the archived results while retaining them in the original checkout. Install the Python analysis dependencies from the [README](../README.md). For inference, use Python 3.10–3.12 and install the bundled GridSFM source. Put the separately obtained GridSFM-Open v1.1 checkpoint in `checkpoints/gridsfm_open_v1.1.pt`.

```sh
python -m pip install -e ./model
julia --project=scripts/julia -e 'using Pkg; Pkg.instantiate()'
```

The bundled Julia lockfile records the PowerModels and Ipopt environment from the study checkout. The solver runner appends to existing logs, so use a fresh output directory each time. A quick reference-only smoke run can set `PGLIB_N1_MAX_OUTAGES=1`. The audit expects the full study cohort.

```sh
mkdir -p rerun
PGLIB_N1_LOG=rerun/pm_reference.csv \
PGLIB_N1_BUS_LOG=rerun/pm_bus.csv \
PGLIB_N1_GENERATOR_LOG=rerun/pm_generator.csv \
PGLIB_N1_BRANCH_LOG=rerun/pm_branch.csv \
julia --project=scripts/julia scripts/julia/run_pglib_case500_n1.jl

python scripts/python/check_n1_outage_mapping.py \
  --grid data/inputs/case500_goc_base.pyg.json --pm-results rerun/pm_reference.csv
python scripts/python/run_gridsfm_n1_compare.py --grid data/inputs/case500_goc_base.pyg.json \
  --checkpoint checkpoints/gridsfm_open_v1.1.pt --pm-results rerun/pm_reference.csv \
  --pm-bus-results rerun/pm_bus.csv --pm-generator-results rerun/pm_generator.csv \
  --pm-branch-results rerun/pm_branch.csv \
  --output results/benchmark/case500_n1_powermodels_vs_gridsfm_20261006_physics.csv

python scripts/python/analyze_gridsfm_benchmarks.py results/benchmark/case500_n1_powermodels_vs_gridsfm_20261006_physics.csv \
  --pm-results rerun/pm_reference.csv --outdir results/benchmark/summary
```

The mapping report should show zero missing outage IDs. The detailed comparisons are joined by outage type and PowerModels component ID. The physics audit uses those sidecars and reruns inference for the reference failures, which lack reference solution sidecars.

## Failure diagnostics and independent audit

The following commands replace the archived baseline and diagnostic inputs in the rerun clone. The archived October 8 diagnostics combined two passes, while the current Julia runner performs the extended relaxation sequence in a single pass. The P/Q split runner resumes from existing output, so move the archived split files away before starting it.

```sh
cp rerun/pm_reference.csv results/benchmark/pglib_opf_case500_n1_results.csv
PGLIB_FAILURE_OUTPUT=rerun/failure_reruns.csv julia --project=scripts/julia scripts/julia/diagnose_pglib_case500_failures.jl
cp rerun/failure_reruns.csv results/failure-diagnostics/pglib_case500_gen_relax_reruns_20261008.csv

audit_dir=results/physics-audit
mv "$audit_dir/generator_pq_split.csv" "$audit_dir/relaxed_dispatch_bound_excess.csv" rerun/
julia --project=scripts/julia scripts/julia/separate_pq_limits.jl
PGLIB_VERIFY_STRICT=true julia --project=scripts/julia scripts/julia/verify_pq_near_solution.jl
PGLIB_VERIFY_OUTAGE=432 PGLIB_VERIFY_Q=true PGLIB_VERIFY_STRICT=true \
  julia --project=scripts/julia scripts/julia/verify_pq_near_solution.jl

python scripts/python/audit_gridsfm_case500.py --checkpoint checkpoints/gridsfm_open_v1.1.pt
python scripts/python/generate_paper_figures.py
```

PowerModels solves AC power flow and AC-OPF per outage. The audit recomputes AC branch flows and checks nodal P/Q balance, generator bounds, voltage, angle, and thermal limits. The audit verifies the paper’s cohort counts and stops if those counts change. For the published values and cohort memberships, use the archived CSVs. See the [physics audit report](../results/physics-audit/report.md) for definitions and tolerances.
