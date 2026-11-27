"""Run a GridSFM N-1 comparison against PowerModels results.

Usage:
    python scripts/python/run_gridsfm_n1_compare.py \
        --grid <base_grid.json> \
        --pm-results <pm_results.csv> \
        [--output <comparison.csv>] \
        [--checkpoint <model.pt>] \
        --pm-bus-results <pm_bus_results.csv> \
        --pm-generator-results <pm_generator_results.csv> \
        --pm-branch-results <pm_branch_results.csv> \
        [--gpu <index>] \
        [--limit <n>]

See guides/BENCHMARK.md for a case500 example from this repository.

Arguments:
    --grid <base_grid.json>: Base GridSFM heterogeneous graph JSON for the network.
    --pm-results <pm_results.csv>: PowerModels N-1 CSV containing outage metadata and solver results.
    --checkpoint <model.pt>: Optional GridSFM checkpoint path to load (default: checkpoints/gridsfm_open_v1.1.pt).
    --output <comparison.csv>: Output CSV path for the matched GridSFM vs. PowerModels comparison table (default: results/benchmark/case500_n1_powermodels_vs_gridsfm.csv).
    --gpu <index>: GPU index to use when CUDA is available; defaults to CPU when omitted or unavailable.
    --limit <n>: Maximum number of contingencies to process; 0 means no limit.

Outputs:
    Writes a comparison CSV that matches each outage to GridSFM predictions and
    PowerModels reference values, including feasibility, objective, violations,
    runtime, and per-contingency detailed bus, generator, and branch accuracy
    metrics. Three long-format detail CSVs preserve individual object errors.
"""

import argparse
import json
import math
from pathlib import Path
import time

import pandas as pd
import torch

from gridsfm import load_model, load_pyg_json, predict
from gridsfm.schema import GEN_CP0_IDX, GEN_CP1_IDX, GEN_CP2_IDX


AC_LINE = ("bus", "ac_line", "bus")
TRANSFORMER = ("bus", "transformer", "bus")
GEN_TO_BUS = ("generator", "generator_link", "bus")
BUS_TO_GEN = ("bus", "generator_link", "generator")


# ------------------------------------------------------------
# Remove one branch from the raw GridSFM HeteroData
# ------------------------------------------------------------
def remove_branch(base, edge_type, row):
    d = base.clone()

    store = d[edge_type]
    n = store.edge_index.shape[1]

    keep = torch.ones(n, dtype=torch.bool)
    keep[row] = False

    store.edge_index = store.edge_index[:, keep]
    store.edge_attr = store.edge_attr[keep]

    return d


# ------------------------------------------------------------
# Remove one generator and its generator-link edges
# ------------------------------------------------------------
def remove_generator(base, row):
    d = base.clone()

    n_gen = d["generator"].x.shape[0]

    keep_gen = torch.ones(n_gen, dtype=torch.bool)
    keep_gen[row] = False

    d["generator"].x = d["generator"].x[keep_gen]

    # generator -> bus
    ei = d[GEN_TO_BUS].edge_index

    keep = ei[0] != row
    ei = ei[:, keep].clone()

    # generator indices above deleted row must shift down
    ei[0, ei[0] > row] -= 1

    d[GEN_TO_BUS].edge_index = ei

    # bus -> generator
    ei = d[BUS_TO_GEN].edge_index

    keep = ei[1] != row
    ei = ei[:, keep].clone()

    ei[1, ei[1] > row] -= 1

    d[BUS_TO_GEN].edge_index = ei

    return d


# ------------------------------------------------------------
# Calculate GridSFM-predicted generation cost
# Same calculation used by the official GridSFM OPFData example
# ------------------------------------------------------------
def calculate_objective(graph, out):
    gen_x = graph["generator"].x
    pg = out["Pg"]

    c2 = gen_x[:, GEN_CP2_IDX]
    c1 = gen_x[:, GEN_CP1_IDX]
    c0 = gen_x[:, GEN_CP0_IDX]

    cost = c2 * pg**2 + c1 * pg + c0

    return float(cost.sum().item())


def error_stats(predicted, reference, prefix):
    """Return MAE/RMSE/max absolute error for aligned numeric sequences."""
    if not predicted:
        return {f"{prefix}_mae": math.nan, f"{prefix}_rmse": math.nan,
                f"{prefix}_max_abs_error": math.nan}
    errors = [float(a) - float(b) for a, b in zip(predicted, reference)]
    return {
        f"{prefix}_mae": sum(abs(value) for value in errors) / len(errors),
        f"{prefix}_rmse": math.sqrt(sum(value * value for value in errors) / len(errors)),
        f"{prefix}_max_abs_error": max(abs(value) for value in errors),
    }


def predicted_physics_diagnostics(graph, out, bus_ids, ac_ids, transformer_ids,
                                  outage_type, outage_id, base_mva=100.0):
    """Compute limit-violation magnitudes and KCL residuals in the graph's p.u. base."""
    bus_count = int(graph["bus"].x.shape[0])
    voltage = out["V"].reshape(-1)
    vmin = graph["bus"].x[:, 2]
    vmax = graph["bus"].x[:, 3]
    voltage_violation = torch.maximum((vmin - voltage).clamp_min(0),
                                      (voltage - vmax).clamp_min(0))
    vmax_violation, vmax_row = torch.max(voltage_violation, dim=0)

    flow_out_p = torch.zeros(bus_count, dtype=voltage.dtype)
    flow_out_q = torch.zeros(bus_count, dtype=voltage.dtype)
    branches = []
    offset = 0
    for family, count in zip(out["flow_edge_types"], out["flow_edge_counts"]):
        edge_type = AC_LINE if family == "ac_line" else TRANSFORMER
        ids = ac_ids if family == "ac_line" else transformer_ids
        active_ids = [branch_id for branch_id in ids
                      if not (outage_type == "branch" and branch_id == outage_id)]
        if len(active_ids) != count:
            raise ValueError(f"GridSFM {family} flow count does not match branch IDs")
        ei = graph[edge_type].edge_index
        stop = offset + count
        pf, qf = out["Pij"][offset:stop], out["Qij"][offset:stop]
        pt, qt = out["Pji"][offset:stop], out["Qji"][offset:stop]
        flow_out_p.scatter_add_(0, ei[0], pf)
        flow_out_p.scatter_add_(0, ei[1], pt)
        flow_out_q.scatter_add_(0, ei[0], qf)
        flow_out_q.scatter_add_(0, ei[1], qt)
        rate_idx = 6 if family == "ac_line" else 4
        rates = graph[edge_type].edge_attr[:, rate_idx]
        for local, branch_id in enumerate(active_ids):
            rate = float(rates[local])
            if rate > 0:
                smax = max(float(torch.hypot(pf[local], qf[local])),
                           float(torch.hypot(pt[local], qt[local])))
                loading = 100.0 * smax / rate
                branches.append((branch_id, loading, max(0.0, loading - 100.0)))
        offset = stop

    pgen = torch.zeros(bus_count, dtype=voltage.dtype)
    qgen = torch.zeros(bus_count, dtype=voltage.dtype)
    gen_to_bus = graph[GEN_TO_BUS].edge_index[1]
    pgen.scatter_add_(0, gen_to_bus, out["Pg"].reshape(-1))
    qgen.scatter_add_(0, gen_to_bus, out["Qg"].reshape(-1))

    pload = torch.zeros_like(pgen)
    qload = torch.zeros_like(qgen)
    if "load" in graph.node_types and ("load", "load_link", "bus") in graph.edge_types:
        load_to_bus = graph["load", "load_link", "bus"].edge_index[1]
        load_x = graph["load"].x
        pload.scatter_add_(0, load_to_bus, load_x[:, 0])
        if load_x.shape[1] > 1:
            qload.scatter_add_(0, load_to_bus, load_x[:, 1])

    pshunt = torch.zeros_like(pgen)
    qshunt = torch.zeros_like(qgen)
    if "shunt" in graph.node_types and ("shunt", "shunt_link", "bus") in graph.edge_types:
        shunt_to_bus = graph["shunt", "shunt_link", "bus"].edge_index[1]
        shunt_x = graph["shunt"].x
        qshunt.scatter_add_(0, shunt_to_bus, shunt_x[:, 0] * voltage[shunt_to_bus].square())
        if shunt_x.shape[1] > 1:
            pshunt.scatter_add_(0, shunt_to_bus, shunt_x[:, 1] * voltage[shunt_to_bus].square())

    # Match GridSFM's own KCL convention: branch flow leaving a bus balances
    # generation minus load and shunt consumption (P), with shunt susceptance
    # represented as positive injection on the Q side.
    p_residual = flow_out_p - (pgen - pload - pshunt)
    q_residual = flow_out_q - (qgen - qload + qshunt)

    def residual_summary(values, prefix):
        absolute = values.abs()
        mae = float(absolute.mean()) if absolute.numel() else math.nan
        rmse = float(torch.sqrt(values.square().mean())) if values.numel() else math.nan
        maximum = float(absolute.max()) if absolute.numel() else math.nan
        unit = "mw" if prefix == "p_balance" else "mvar"
        return {
            f"{prefix}_mae": mae,
            f"{prefix}_rmse": rmse,
            f"{prefix}_max": maximum,
            f"{prefix}_mae_pu": mae,
            f"{prefix}_rmse_pu": rmse,
            f"{prefix}_max_pu": maximum,
            f"{prefix}_mae_{unit}": mae * base_mva,
            f"{prefix}_rmse_{unit}": rmse * base_mva,
            f"{prefix}_max_{unit}": maximum * base_mva,
        }

    loadings = [loading for _, loading, _ in branches]
    overloads = [(branch_id, overload) for branch_id, _, overload in branches if overload > 1e-6]
    max_loading = max(loadings, default=math.nan)
    max_overload = max((overload for _, overload in overloads), default=0.0)
    max_overload_id = next((branch_id for branch_id, overload in overloads
                            if overload == max_overload), "")
    stats = {
        "gridsfm_maximum_voltage_violation_pu": float(vmax_violation),
        "gridsfm_mean_voltage_violation_pu": float(voltage_violation.mean()),
        "gridsfm_total_voltage_violation_pu": float(voltage_violation.sum()),
        "gridsfm_max_voltage_violation_bus_id": (
            bus_ids[int(vmax_row)] if float(vmax_violation) > 1e-12 else ""
        ),
        "gridsfm_max_branch_loading_percent": max_loading,
        "gridsfm_max_branch_overload_percent": max_overload,
        "gridsfm_mean_overload_percent_among_violated_branches": (
            sum(value for _, value in overloads) / len(overloads) if overloads else 0.0
        ),
        "gridsfm_total_overload_percent": sum(value for _, value in overloads),
        "gridsfm_most_overloaded_branch_id": max_overload_id,
        "gridsfm_branch_violation_count_magnitude": len(overloads),
    }
    stats.update(residual_summary(p_residual, "p_balance"))
    stats.update(residual_summary(q_residual, "q_balance"))
    return stats


def index_sidecar(frame):
    if frame.empty:
        return {}
    frame["outage_type"] = frame["outage_type"].astype(str)
    frame["outage_id"] = pd.to_numeric(frame["outage_id"], errors="coerce").astype("Int64")
    return {(str(kind), int(outage_id)): rows for (kind, outage_id), rows
            in frame.groupby(["outage_type", "outage_id"], sort=False)}


# ------------------------------------------------------------
# Check operating-limit violations in GridSFM's predicted OPF
# ------------------------------------------------------------
def predicted_violations(graph, out):

    # Voltage violations
    V = out["V"]

    vmin = graph["bus"].x[:, 2]
    vmax = graph["bus"].x[:, 3]

    voltage_bad = (V < vmin - 1e-6) | (V > vmax + 1e-6)
    n_voltage = int(voltage_bad.sum().item())

    # Branch thermal violations
    n_overload = 0
    offset = 0

    for family, count in zip(
        out["flow_edge_types"],
        out["flow_edge_counts"]
    ):

        if family == "ac_line":
            edge_type = AC_LINE
            rate_idx = 6

        elif family == "transformer":
            edge_type = TRANSFORMER
            rate_idx = 4

        else:
            offset += count
            continue

        rate = graph[edge_type].edge_attr[:, rate_idx]

        stop = offset + count

        Pij = out["Pij"][offset:stop]
        Qij = out["Qij"][offset:stop]

        Pji = out["Pji"][offset:stop]
        Qji = out["Qji"][offset:stop]

        Sij = torch.hypot(Pij, Qij)
        Sji = torch.hypot(Pji, Qji)

        Smax = torch.maximum(Sij, Sji)

        n_overload += int((Smax > rate + 1e-6).sum().item())

        offset = stop

    return n_voltage, n_overload


def main():
    benchmark_dir = Path(__file__).resolve().parents[2] / "results/benchmark"
    parser = argparse.ArgumentParser()

    parser.add_argument("--grid", required=True)
    parser.add_argument("--pm-results", required=True)
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/gridsfm_open_v1.1.pt"
    )
    parser.add_argument(
        "--output",
        default=benchmark_dir / "case500_n1_powermodels_vs_gridsfm.csv"
    )
    parser.add_argument("--gpu", type=int, default=-1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--base-mva", type=float, default=100.0,
                        help="MVA base used to convert per-unit P/Q residuals (default: 100)")
    parser.add_argument("--pm-bus-results", default=benchmark_dir / "powermodels_n1_bus_results.csv")
    parser.add_argument("--pm-generator-results", default=benchmark_dir / "powermodels_n1_generator_results.csv")
    parser.add_argument("--pm-branch-results", default=benchmark_dir / "powermodels_n1_branch_results.csv")
    parser.add_argument("--bus-output", default=None,
                        help="Per-bus voltage comparison CSV (default: <output stem>_bus.csv)")
    parser.add_argument("--generator-output", default=None,
                        help="Per-generator dispatch comparison CSV (default: <output stem>_generator.csv)")
    parser.add_argument("--branch-output", default=None,
                        help="Per-branch flow comparison CSV (default: <output stem>_branch.csv)")

    args = parser.parse_args()
    if args.base_mva <= 0:
        parser.error("--base-mva must be positive")

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------
    if args.gpu >= 0 and torch.cuda.is_available():
        device = f"cuda:{args.gpu}"
    else:
        device = "cpu"

    print("Device:", device)

    # --------------------------------------------------------
    # Load GridSFM model
    # --------------------------------------------------------
    model = load_model(
        args.checkpoint,
        device=device
    )

    # --------------------------------------------------------
    # Load base GridSFM graph
    # --------------------------------------------------------
    base = load_pyg_json(args.grid)

    # Read original PowerModels ID mapping
    with open(args.grid, "r") as f:
        raw_json = json.load(f)

    metadata = raw_json["metadata"]
    bus_ids = [int(value) for value in metadata["bus_id_map"]]
    gen_ids = [int(value) for value in metadata["gen_id_map"]]
    ac_ids = [int(value) for value in metadata["ac_line_branch_ids"]]
    transformer_ids = [int(value) for value in metadata["transformer_branch_ids"]]
    edge_obj = raw_json["grid"]["edges"]
    branch_endpoints = {}
    for family, ids in (("ac_line", ac_ids), ("transformer", transformer_ids)):
        edge_data = edge_obj[family]
        if len(ids) != len(edge_data["senders"]):
            raise ValueError(f"{family} edge count does not match branch ID metadata")
        branch_endpoints.update({
            branch_id: (bus_ids[int(i)], bus_ids[int(j)])
            for branch_id, i, j in zip(ids, edge_data["senders"], edge_data["receivers"])
        })
    # The graph's bus type column follows MATPOWER codes; use the reference bus
    # to remove the arbitrary angle offset independently in each solution.
    bus_type_column = base["bus"].x[:, 1]
    reference_rows = torch.where(bus_type_column == 3)[0].tolist()
    angle_reference_bus = bus_ids[reference_rows[0]] if reference_rows else bus_ids[0]

    # --------------------------------------------------------
    # Build branch-ID mapping
    # PowerModels branch ID -> GridSFM edge family + row
    # --------------------------------------------------------
    branch_map = {}

    for row, branch_id in enumerate(
        ac_ids
    ):
        branch_map[int(branch_id)] = (AC_LINE, row)

    for row, branch_id in enumerate(
        transformer_ids
    ):
        branch_map[int(branch_id)] = (TRANSFORMER, row)

    # --------------------------------------------------------
    # Generator-ID mapping
    # PowerModels generator ID -> GridSFM generator row
    # --------------------------------------------------------
    gen_map = {
        int(gen_id): row
        for row, gen_id in enumerate(gen_ids)
    }

    def read_sidecar(path, required):
        try:
            frame = pd.read_csv(path)
        except FileNotFoundError:
            frame = pd.DataFrame()
        missing = set(required) - set(frame.columns)
        if not frame.empty and missing:
            raise ValueError(f"{path} missing required columns: {sorted(missing)}")
        return frame

    pm_bus = read_sidecar(args.pm_bus_results, {"outage_type", "outage_id", "bus_id", "vm", "va"})
    pm_gen = read_sidecar(args.pm_generator_results,
                          {"outage_type", "outage_id", "generator_id", "bus_id", "pg", "qg"})
    pm_branch = read_sidecar(args.pm_branch_results,
                             {"outage_type", "outage_id", "branch_id", "from_bus", "to_bus",
                              "pf", "qf", "pt", "qt", "sf", "st", "smax", "rate_a", "loading_percent"})
    for frame, id_column in ((pm_bus, "bus_id"), (pm_gen, "generator_id"), (pm_branch, "branch_id")):
        if not frame.empty:
            frame[id_column] = pd.to_numeric(frame[id_column], errors="coerce").astype("Int64")
    pm_bus_by_outage = index_sidecar(pm_bus)
    pm_gen_by_outage = index_sidecar(pm_gen)
    pm_branch_by_outage = index_sidecar(pm_branch)

    output_stem = str(Path(args.output).with_suffix(""))
    bus_output = args.bus_output or f"{output_stem}_bus.csv"
    generator_output = args.generator_output or f"{output_stem}_generator.csv"
    branch_output = args.branch_output or f"{output_stem}_branch.csv"
    bus_detail, generator_detail, branch_detail = [], [], []

    # --------------------------------------------------------
    # Load your existing PowerModels N-1 results
    # --------------------------------------------------------
    pm = pd.read_csv(args.pm_results)

    pm["outage_id"] = pd.to_numeric(
        pm["outage_id"],
        errors="coerce"
    ).astype("Int64")

    pm["pm_feasible"] = (
        pm["acopf_feasible"]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    pm["pm_objective"] = pd.to_numeric(
        pm["acopf_objective"],
        errors="coerce"
    )
    pm["pm_pf_runtime_seconds"] = pd.to_numeric(
        pm.get("pm_pf_runtime_seconds"), errors="coerce"
    )
    pm["pm_acopf_runtime_seconds"] = pd.to_numeric(
        pm.get("pm_acopf_runtime_seconds"), errors="coerce"
    )

    pm["pm_pf_voltage_violation_count"] = pd.to_numeric(
        pm["pf_voltage_violation_count"],
        errors="coerce"
    )

    pm["pm_pf_branch_overload_count"] = pd.to_numeric(
        pm["pf_branch_overload_count"],
        errors="coerce"
    )

    pm["pm_opf_voltage_violation_count"] = pd.to_numeric(
        pm.get("acopf_voltage_violation_count"),
        errors="coerce"
    )

    pm["pm_opf_branch_overload_count"] = pd.to_numeric(
        pm.get("acopf_branch_overload_count"),
        errors="coerce"
    )

    if args.limit > 0:
        pm = pm.iloc[:args.limit].copy()

    results = []

    # --------------------------------------------------------
    # Run exact same contingencies through GridSFM
    # --------------------------------------------------------
    for idx, row in pm.iterrows():

        outage_type = str(row["outage_type"])
        outage_id = int(row["outage_id"])

        print(
            f"[{len(results)+1}/{len(pm)}] "
            f"{outage_type} {outage_id}"
        )

        error = ""
        physics_diagnostics = {}
        pm_constraint_diagnostics = {}

        try:

            # ----------------------------------------------
            # Apply contingency
            # ----------------------------------------------
            if outage_type == "branch":

                if outage_id not in branch_map:
                    raise KeyError(
                        f"Branch {outage_id} not in GridSFM metadata"
                    )

                edge_type, edge_row = branch_map[outage_id]

                scenario = remove_branch(
                    base,
                    edge_type,
                    edge_row
                )

            elif outage_type == "generator":

                if outage_id not in gen_map:
                    raise KeyError(
                        f"Generator {outage_id} not in GridSFM metadata"
                    )

                scenario = remove_generator(
                    base,
                    gen_map[outage_id]
                )

            else:
                raise ValueError(
                    f"Unknown outage type: {outage_type}"
                )

            # ----------------------------------------------
            # GridSFM AC-OPF inference
            # ----------------------------------------------
            t0 = time.perf_counter()

            out = predict(
                model,
                scenario
            )

            inference_time = time.perf_counter() - t0

            # feasibility head
            feas_probability = float(out["feas"])

            # example threshold
            gridsfm_feasible = feas_probability >= 0.5

            # predicted OPF cost
            gridsfm_objective = calculate_objective(
                scenario,
                out
            )

            # predicted constraint violations
            voltage_violations, overloads = (
                predicted_violations(
                    scenario,
                    out
                )
            )
            physics_diagnostics = predicted_physics_diagnostics(
                scenario, out, bus_ids, ac_ids, transformer_ids,
                outage_type, outage_id, base_mva=args.base_mva,
            )

            # Detailed comparisons use original PowerModels IDs, never raw
            # array-position joins. The PowerModels sidecars only contain
            # feasible AC-OPF references.
            bus_ref = pm_bus_by_outage.get((outage_type, outage_id), pd.DataFrame())
            bus_ref = bus_ref.set_index("bus_id") if not bus_ref.empty else bus_ref
            vm_errors, va_errors = [], []
            pm_voltage_violations = []
            if not bus_ref.empty:
                pred_vm = out["V"].tolist()
                pred_va = out["theta"].tolist()
                pm_bus_ids = [int(x) for x in bus_ref.index]
                if len(pred_vm) != len(bus_ids):
                    raise ValueError("GridSFM bus output count differs from bus ID metadata")
                vm_pred_by_id = dict(zip(bus_ids, map(float, pred_vm)))
                va_pred_by_id = dict(zip(bus_ids, map(float, pred_va)))
                if any(bus_id not in vm_pred_by_id for bus_id in pm_bus_ids):
                    raise ValueError("PowerModels bus IDs do not match GridSFM bus metadata")
                if angle_reference_bus not in bus_ref.index:
                    raise ValueError(f"Reference bus {angle_reference_bus} missing in PowerModels bus sidecar")
                pred_ref_angle = va_pred_by_id[angle_reference_bus]
                pm_ref_angle = float(bus_ref.loc[angle_reference_bus, "va"])
                for bus_id in pm_bus_ids:
                    pm_vm = float(bus_ref.loc[bus_id, "vm"])
                    pm_va = float(bus_ref.loc[bus_id, "va"])
                    bus_row = bus_ids.index(bus_id)
                    bus_features = base["bus"].x[bus_row]
                    pm_vmin, pm_vmax = float(bus_features[2]), float(bus_features[3])
                    pm_voltage_violations.append((
                        bus_id, max(0.0, pm_vmin - pm_vm, pm_vm - pm_vmax)
                    ))
                    pred_angle = va_pred_by_id[bus_id] - pred_ref_angle
                    pm_angle = pm_va - pm_ref_angle
                    # Wrap the difference to the shortest signed angle in radians.
                    angle_error = math.atan2(math.sin(pred_angle - pm_angle),
                                             math.cos(pred_angle - pm_angle))
                    vm_error = vm_pred_by_id[bus_id] - pm_vm
                    vm_errors.append(vm_error)
                    va_errors.append(angle_error)
                    bus_detail.append({
                        "outage_type": outage_type, "outage_id": outage_id, "bus_id": bus_id,
                        "pm_vm_pu": pm_vm, "gridsfm_vm_pu": vm_pred_by_id[bus_id],
                        "vm_error_pu": vm_error, "pm_va_radians_aligned": pm_angle,
                        "gridsfm_va_radians_aligned": pred_angle, "va_error_radians": angle_error,
                    })
                pm_voltage_values = [value for _, value in pm_voltage_violations]
                pm_voltage_max = max(pm_voltage_values, default=math.nan)
                pm_constraint_diagnostics.update({
                    "pm_maximum_voltage_violation_pu": pm_voltage_max,
                    "pm_mean_voltage_violation_pu": (
                        sum(pm_voltage_values) / len(pm_voltage_values) if pm_voltage_values else math.nan
                    ),
                    "pm_total_voltage_violation_pu": sum(pm_voltage_values),
                    "pm_max_voltage_violation_bus_id": (
                        next((bus_id for bus_id, value in pm_voltage_violations
                              if value == pm_voltage_max), "")
                        if pm_voltage_max > 1e-12 else ""
                    ),
                })
            vm_stats = error_stats(vm_errors, [0.0] * len(vm_errors), "vm")
            va_stats = error_stats(va_errors, [0.0] * len(va_errors), "va")

            gen_ref = pm_gen_by_outage.get((outage_type, outage_id), pd.DataFrame())
            pg_errors, qg_errors, pg_normalized, qg_normalized = [], [], [], []
            if not gen_ref.empty:
                pg_pred, qg_pred = out["Pg"].tolist(), out["Qg"].tolist()
                for _, gen_row in gen_ref.iterrows():
                    generator_id = int(gen_row["generator_id"])
                    if outage_type == "generator" and generator_id == outage_id:
                        continue
                    if generator_id not in gen_map:
                        raise KeyError(f"Generator {generator_id} missing from GridSFM ID map")
                    pred_row = gen_map[generator_id]
                    if outage_type == "generator" and pred_row > gen_map[outage_id]:
                        pred_row -= 1
                    if pred_row < 0 or pred_row >= len(pg_pred):
                        raise ValueError(f"GridSFM generator row invalid for PowerModels ID {generator_id}")
                    pm_pg, pm_qg = float(gen_row["pg"]), float(gen_row["qg"])
                    pg_error, qg_error = float(pg_pred[pred_row]) - pm_pg, float(qg_pred[pred_row]) - pm_qg
                    pg_errors.append(pg_error)
                    qg_errors.append(qg_error)
                    gen_features = scenario["generator"].x[pred_row]
                    p_range = float(gen_features[3] - gen_features[2])
                    q_range = float(gen_features[6] - gen_features[5])
                    if p_range > 0:
                        pg_normalized.append(pg_error / p_range)
                    if q_range > 0:
                        qg_normalized.append(qg_error / q_range)
                    generator_detail.append({
                        "outage_type": outage_type, "outage_id": outage_id,
                        "generator_id": generator_id, "bus_id": int(gen_row["bus_id"]),
                        "pm_pg_pu": pm_pg, "gridsfm_pg_pu": float(pg_pred[pred_row]),
                        "pg_error_pu": pg_error, "pm_qg_pu": pm_qg,
                        "gridsfm_qg_pu": float(qg_pred[pred_row]), "qg_error_pu": qg_error,
                    })
            pg_stats = error_stats(pg_errors, [0.0] * len(pg_errors), "pg")
            qg_stats = error_stats(qg_errors, [0.0] * len(qg_errors), "qg")
            pg_stats["pg_nrmse"] = (math.sqrt(sum(x*x for x in pg_normalized) / len(pg_normalized))
                                    if pg_normalized else math.nan)
            qg_stats["qg_nrmse"] = (math.sqrt(sum(x*x for x in qg_normalized) / len(qg_normalized))
                                    if qg_normalized else math.nan)

            branch_ref = pm_branch_by_outage.get((outage_type, outage_id), pd.DataFrame())
            flow_by_id = {}
            flow_offset = 0
            for family, count in zip(out["flow_edge_types"], out["flow_edge_counts"]):
                family_ids = ac_ids if family == "ac_line" else transformer_ids
                active_ids = [value for value in family_ids
                              if not (outage_type == "branch" and value == outage_id)]
                if len(active_ids) != count:
                    raise ValueError(f"GridSFM {family} prediction count does not match branch ID mapping")
                for local_index, branch_id in enumerate(active_ids):
                    k = flow_offset + local_index
                    flow_by_id[branch_id] = tuple(float(out[key][k]) for key in ("Pij", "Qij", "Pji", "Qji"))
                flow_offset += count
            branch_p_errors, branch_q_errors, branch_s_errors, branch_loading_errors = [], [], [], []
            pm_loadings = []
            pm_overloads = []
            if not branch_ref.empty:
                for _, branch_row in branch_ref.iterrows():
                    branch_id = int(branch_row["branch_id"])
                    if outage_type == "branch" and branch_id == outage_id:
                        continue
                    if branch_id not in flow_by_id:
                        raise KeyError(f"Branch {branch_id} missing from GridSFM flow mapping")
                    gi, gj = branch_endpoints[branch_id]
                    pm_from, pm_to = int(branch_row["from_bus"]), int(branch_row["to_bus"])
                    if (gi, gj) == (pm_from, pm_to):
                        gpf, gqf, gpt, gqt = flow_by_id[branch_id]
                    elif (gi, gj) == (pm_to, pm_from):
                        gpf, gqf, gpt, gqt = flow_by_id[branch_id][2], flow_by_id[branch_id][3], flow_by_id[branch_id][0], flow_by_id[branch_id][1]
                    else:
                        raise ValueError(f"Branch {branch_id} endpoint mapping disagrees with PowerModels")
                    pm_pf, pm_qf = float(branch_row["pf"]), float(branch_row["qf"])
                    pm_pt, pm_qt = float(branch_row["pt"]), float(branch_row["qt"])
                    pm_smax, rate = float(branch_row["smax"]), float(branch_row["rate_a"])
                    pm_sf, pm_st = float(branch_row["sf"]), float(branch_row["st"])
                    gs_sf, gs_st = math.hypot(gpf, gqf), math.hypot(gpt, gqt)
                    gs_smax = max(math.hypot(gpf, gqf), math.hypot(gpt, gqt))
                    pm_loading = float(branch_row["loading_percent"]) if pd.notna(branch_row["loading_percent"]) else math.nan
                    gs_loading = 100.0 * gs_smax / rate if rate > 0 else math.nan
                    branch_p_errors.extend((gpf - pm_pf, gpt - pm_pt))
                    branch_q_errors.extend((gqf - pm_qf, gqt - pm_qt))
                    branch_s_errors.append(gs_smax - pm_smax)
                    if math.isfinite(pm_loading) and math.isfinite(gs_loading):
                        branch_loading_errors.append(gs_loading - pm_loading)
                    if math.isfinite(pm_loading):
                        pm_loadings.append((branch_id, pm_loading))
                        pm_overloads.append((branch_id, max(0.0, pm_loading - 100.0)))
                    branch_detail.append({
                        "outage_type": outage_type, "outage_id": outage_id, "branch_id": branch_id,
                        "from_bus": pm_from, "to_bus": pm_to,
                        "pm_pf_pu": pm_pf, "gridsfm_pf_pu": gpf, "pm_qf_pu": pm_qf,
                        "gridsfm_qf_pu": gqf, "pm_pt_pu": pm_pt, "gridsfm_pt_pu": gpt,
                        "pm_qt_pu": pm_qt, "gridsfm_qt_pu": gqt, "pm_smax_pu": pm_smax,
                        "pm_sf_pu": pm_sf, "gridsfm_sf_pu": gs_sf, "sf_error_pu": gs_sf - pm_sf,
                        "pm_st_pu": pm_st, "gridsfm_st_pu": gs_st, "st_error_pu": gs_st - pm_st,
                        "gridsfm_smax_pu": gs_smax, "smax_error_pu": gs_smax - pm_smax,
                        "pm_loading_percent": pm_loading, "gridsfm_loading_percent": gs_loading,
                        "loading_error_percent": gs_loading - pm_loading if math.isfinite(pm_loading) and math.isfinite(gs_loading) else math.nan,
                    })
                violated_pm = [(bid, value) for bid, value in pm_overloads if value > 1e-6]
                max_pm_overload = max((value for _, value in violated_pm), default=0.0)
                pm_constraint_diagnostics.update({
                    "pm_max_branch_loading_percent": max((value for _, value in pm_loadings), default=math.nan),
                    "pm_max_branch_overload_percent": max_pm_overload,
                    "pm_mean_overload_percent_among_violated_branches": (
                        sum(value for _, value in violated_pm) / len(violated_pm) if violated_pm else 0.0
                    ),
                    "pm_total_overload_percent": sum(value for _, value in violated_pm),
                    "pm_most_overloaded_branch_id": next(
                        (bid for bid, value in violated_pm if value == max_pm_overload), ""
                    ),
                })
            branch_p_stats = error_stats(branch_p_errors, [0.0] * len(branch_p_errors), "branch_p")
            branch_q_stats = error_stats(branch_q_errors, [0.0] * len(branch_q_errors), "branch_q")
            branch_s_stats = error_stats(branch_s_errors, [0.0] * len(branch_s_errors), "branch_s")
            branch_loading_stats = error_stats(branch_loading_errors, [0.0] * len(branch_loading_errors), "branch_loading")
            branch_loading_stats = {
                f"{key}_percent" if key.startswith("branch_loading_") else key: value
                for key, value in branch_loading_stats.items()
            }

        except Exception as exc:

            error = str(exc)

            inference_time = math.nan
            feas_probability = math.nan
            gridsfm_feasible = False
            gridsfm_objective = math.nan
            voltage_violations = math.nan
            overloads = math.nan
            vm_stats = {f"vm_{key}": math.nan for key in ("mae", "rmse", "max_abs_error")}
            va_stats = {f"va_{key}": math.nan for key in ("mae", "rmse", "max_abs_error")}
            pg_stats = {f"pg_{key}": math.nan for key in ("mae", "rmse", "max_abs_error")}
            pg_stats["pg_nrmse"] = math.nan
            qg_stats = {f"qg_{key}": math.nan for key in ("mae", "rmse", "max_abs_error")}
            qg_stats["qg_nrmse"] = math.nan
            branch_p_stats = {f"branch_p_{key}": math.nan for key in ("mae", "rmse", "max_abs_error")}
            branch_q_stats = {f"branch_q_{key}": math.nan for key in ("mae", "rmse", "max_abs_error")}
            branch_s_stats = {f"branch_s_{key}": math.nan for key in ("mae", "rmse", "max_abs_error")}
            branch_loading_stats = {f"branch_loading_{key}": math.nan for key in ("mae", "rmse", "max_abs_error")}
            branch_loading_stats = {f"{key}_percent": value for key, value in branch_loading_stats.items()}
            physics_diagnostics = {key: math.nan for key in (
                "gridsfm_maximum_voltage_violation_pu", "gridsfm_mean_voltage_violation_pu",
                "gridsfm_total_voltage_violation_pu", "gridsfm_max_voltage_violation_bus_id",
                "gridsfm_max_branch_loading_percent", "gridsfm_max_branch_overload_percent",
                "gridsfm_mean_overload_percent_among_violated_branches",
                "gridsfm_total_overload_percent", "gridsfm_most_overloaded_branch_id",
                "gridsfm_branch_violation_count_magnitude",
                "p_balance_mae", "p_balance_rmse", "p_balance_max",
                "p_balance_mae_pu", "p_balance_rmse_pu", "p_balance_max_pu",
                "p_balance_mae_mw", "p_balance_rmse_mw", "p_balance_max_mw",
                "q_balance_mae", "q_balance_rmse", "q_balance_max",
                "q_balance_mae_pu", "q_balance_rmse_pu", "q_balance_max_pu",
                "q_balance_mae_mvar", "q_balance_rmse_mvar", "q_balance_max_mvar",
            )}
            pm_constraint_diagnostics = {key: math.nan for key in (
                "pm_maximum_voltage_violation_pu", "pm_mean_voltage_violation_pu",
                "pm_total_voltage_violation_pu", "pm_max_voltage_violation_bus_id",
                "pm_max_branch_loading_percent", "pm_max_branch_overload_percent",
                "pm_mean_overload_percent_among_violated_branches", "pm_total_overload_percent",
                "pm_most_overloaded_branch_id",
            )}

        # --------------------------------------------------
        # Compare against PowerModels
        # --------------------------------------------------
        pm_feasible = bool(row["pm_feasible"])
        pm_objective = row["pm_objective"]

        feasibility_match = (
            gridsfm_feasible == pm_feasible
            if not error
            else False
        )

        # OPF objective comparison is meaningful when
        # both methods indicate feasible
        if (
            not error
            and pm_feasible
            and gridsfm_feasible
            and pd.notna(pm_objective)
        ):

            objective_abs_error = abs(
                gridsfm_objective - pm_objective
            )

            objective_pct_error = (
                100.0
                * objective_abs_error
                / abs(pm_objective)
            )

        else:

            objective_abs_error = math.nan
            objective_pct_error = math.nan

        results.append({
            "outage_type": outage_type,
            "outage_id": outage_id,

            "pm_feasible": pm_feasible,
            "pm_objective": pm_objective,
            "pm_pf_runtime_seconds": row["pm_pf_runtime_seconds"],
            "pm_acopf_runtime_seconds": row["pm_acopf_runtime_seconds"],
            "pm_pf_voltage_violation_count":
                row["pm_pf_voltage_violation_count"],
            "pm_pf_branch_overload_count":
                row["pm_pf_branch_overload_count"],
            "pm_opf_voltage_violation_count":
                row["pm_opf_voltage_violation_count"],
            "pm_opf_branch_overload_count":
                row["pm_opf_branch_overload_count"],

            "gridsfm_feas_probability":
                feas_probability,

            "gridsfm_feasible":
                gridsfm_feasible,

            "gridsfm_objective":
                gridsfm_objective,

            "gridsfm_voltage_violation_count":
                voltage_violations,

            "gridsfm_branch_overload_count":
                overloads,

            "feasibility_match":
                feasibility_match,

            "objective_abs_error":
                objective_abs_error,

            "objective_pct_error":
                objective_pct_error,

            "gridsfm_inference_seconds":
                inference_time,
            "speedup": (
                float(row["pm_acopf_runtime_seconds"]) / inference_time
                if not error and pd.notna(row["pm_acopf_runtime_seconds"]) and inference_time > 0
                else math.nan
            ),

            **physics_diagnostics,
            **pm_constraint_diagnostics,

            **vm_stats,
            **va_stats,
            **pg_stats,
            **qg_stats,
            **branch_p_stats,
            **branch_q_stats,
            **branch_s_stats,
            **branch_loading_stats,

            "gridsfm_error":
                error
        })

    # --------------------------------------------------------
    # Save result
    # --------------------------------------------------------
    comparison = pd.DataFrame(results)

    comparison.to_csv(args.output, index=False)
    pd.DataFrame(bus_detail).to_csv(bus_output, index=False)
    pd.DataFrame(generator_detail).to_csv(generator_output, index=False)
    pd.DataFrame(branch_detail).to_csv(branch_output, index=False)

    print("\nSaved:", args.output)
    print("Saved bus comparisons:", bus_output)
    print("Saved generator comparisons:", generator_output)
    print("Saved branch comparisons:", branch_output)

    # --------------------------------------------------------
    # Summary statistics
    # --------------------------------------------------------
    valid = comparison[
        comparison["gridsfm_error"] == ""
    ]

    if len(valid):

        accuracy = valid[
            "feasibility_match"
        ].mean()

        print(
            f"Feasibility agreement: "
            f"{100*accuracy:.2f}%"
        )

    obj_valid = comparison[
        comparison["objective_pct_error"].notna()
    ]

    if len(obj_valid):

        print(
            "Mean objective % error:",
            obj_valid["objective_pct_error"].mean()
        )

        print(
            "Median objective % error:",
            obj_valid["objective_pct_error"].median()
        )

    for column, label in (("vm_mae", "VM MAE (p.u.)"),
                          ("vm_max_abs_error", "Maximum bus VM absolute error (p.u.)"),
                          ("va_mae", "VA MAE (radians)"),
                          ("pg_mae", "Pg MAE (p.u.)"), ("qg_mae", "Qg MAE (p.u.)"),
                          ("branch_p_mae", "Branch P MAE (p.u.)"),
                          ("branch_q_mae", "Branch Q MAE (p.u.)"),
                          ("branch_s_mae", "Branch Smax MAE (p.u.)"),
                          ("branch_loading_mae_percent", "Branch loading MAE (percentage points)")):
        values = comparison[column].dropna() if column in comparison else pd.Series(dtype=float)
        if not values.empty:
            print(f"{label}: mean={values.mean():.6g}, median={values.median():.6g}, "
                  f"P90={values.quantile(.90):.6g}, P95={values.quantile(.95):.6g}, "
                  f"max={values.max():.6g} across {len(values)} contingencies")
    if bus_detail:
        absolute_vm_errors = [abs(row["vm_error_pu"]) for row in bus_detail]
        print("All-bus VM error (p.u.): "
              f"mean={sum(absolute_vm_errors)/len(absolute_vm_errors):.6g}, "
              f"maximum={max(absolute_vm_errors):.6g} across {len(absolute_vm_errors)} buses")


if __name__ == "__main__":
    main()
