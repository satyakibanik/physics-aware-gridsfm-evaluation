# Physics-Aware Evaluation of GridSFM for Post-Contingency AC Optimal Power Flow

Reproduction code and companion website for Satyaki Banik’s study of GridSFM-Open v1.1 on 899 N−1 branch and generator contingencies in the synthetic PGLib-OPF case500 network. The study compares GridSFM with PowerModels.jl and Ipopt and independently checks predicted operating points against the AC equations and equipment limits.

The arXiv link is pending. The [companion website](https://satyakibanik.github.io/physics-aware-gridsfm-evaluation/) includes an interactive case explorer and downloadable case data.

## Reproduce the figures and analyses

From the repository root, use Python 3.10 or newer. These commands use the archived results and require no model checkpoint or Julia installation.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export MPLCONFIGDIR="$PWD/.mplconfig"

python scripts/python/generate_paper_figures.py
python scripts/python/analyze_gridsfm_benchmarks.py results/benchmark/case500_n1_powermodels_vs_gridsfm_20261006_physics.csv \
  --pm-results results/benchmark/pglib_opf_case500_n1_results.csv --outdir rerun/benchmark
python scripts/python/summarize_pglib_case500_failure_diagnostics.py
python scripts/python/audit_gridsfm_case500.py --refresh-report
```

The figure script writes the five manuscript figures to [figures/](figures/). The benchmark analyzer writes its own diagnostic plots and tables to `rerun/benchmark/`. The last two commands regenerate the failure diagnostics CSV and the audit report and cohort tables in place, using saved component-aligned angle metrics. Run those commands in a separate checkout to preserve the original snapshot. The archived wall-clock times are measurements from the study run.

| Folder | Contents |
| --- | --- |
| [scripts/](scripts/) | Python analysis, plotting, and site export scripts, plus Julia solvers and their environment |
| [data/inputs/](data/inputs/) | PGLib case500 MATPOWER case and the matching GridSFM graph |
| [results/](results/) | Archived comparisons, benchmark summaries, failure diagnostics, and the physics audit |
| [figures/](figures/) | Five manuscript figures |
| [guides/](guides/) | Benchmark rerun instructions and the study summary |
| [model/](model/) | GridSFM source code used for inference |
| [docs/](docs/) | Static companion site and downloadable results |

## Recompute the solver and inference results

See [benchmark rerun guide](guides/BENCHMARK.md) for the end-to-end run. The archived data covers all 899 outages. A full rerun generates detailed solver and comparison sidecars locally, and the outcomes and timings can vary with the solver version and platform.

The repository contains GridSFM source code under `model/`. For fresh inference, obtain the [GridSFM-Open v1.1 checkpoint](https://huggingface.co/microsoft/GridSFM_Open/blob/main/gridsfm_open_v1.1.pt) separately. No model weights are bundled.

## Serve or rebuild the companion site

```sh
python scripts/python/export_site_data.py
cp figures/classification_calibration.png docs/paper/fig/
python -m http.server 8799 --bind 127.0.0.1 --directory docs
```

Open [the local site](http://127.0.0.1:8799/). For GitHub Pages, publish from the `main` branch and the `/docs` folder. The site uses relative asset paths.

## Licenses

See [LICENSE](LICENSE) for the MIT notice carried forward from the source checkout. The [PGLib case](data/inputs/pglib_opf_case500_goc.m) carries its original CC BY 4.0 notice. The bundled IBM Plex Mono fonts use the [SIL Open Font License](docs/fonts/OFL.txt).
