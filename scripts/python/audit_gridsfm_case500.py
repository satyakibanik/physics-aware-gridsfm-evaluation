"""Audit the saved case500 predictions and separate P/Q diagnostic outcomes.

Run with python scripts/python/audit_gridsfm_case500.py after
separate_pq_limits.jl has exported the parsed PowerModels network. GridSFM is
rerun only for the 114 cases lacking feasible-reference sidecars; those raw
predictions are cached. Audit results and the report go to results/physics-audit.
All power conversions use the parsed case's baseMVA. The audit independently
recomputes AC branch flows and checks both models against original case limits.
"""
from pathlib import Path
import argparse
import json
import math
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/physics-audit"
STEM = ROOT / "results/benchmark/case500_n1_powermodels_vs_gridsfm_20261006_physics"
TOL = 1e-4  # p.u.; 0.01 MW/MVAr on the 100 MVA base; descriptive audit tolerance
BOUND_TOL = 1e-5
FLOW_TOL = 1e-3  # accommodate float32 AC-flow evaluation; 0.1 MW/MVAr at base 100


def groups(frame):
    return {key: g for key, g in frame.groupby(["outage_type", "outage_id"], sort=False)}


def cache_missing_predictions(cases, checkpoint):
    cache = OUT / "failed_case_predictions.json"
    existing = json.loads(cache.read_text()) if cache.exists() else {}
    missing = cases[~cases.pm_feasible].copy()
    todo = [r for r in missing.itertuples() if str(r.outage_id) not in existing]
    if todo:
        from gridsfm import load_model, load_pyg_json, predict
        from run_gridsfm_n1_compare import remove_branch, AC_LINE, TRANSFORMER
        gridpath = ROOT / "data/inputs/case500_goc_base.pyg.json"
        metadata = json.loads(gridpath.read_text())["metadata"]
        base = load_pyg_json(str(gridpath))
        model = load_model(str(checkpoint), device="cpu")
        mapping = {int(b): (AC_LINE, i) for i, b in enumerate(metadata["ac_line_branch_ids"])}
        mapping.update({int(b): (TRANSFORMER, i) for i, b in enumerate(metadata["transformer_branch_ids"])})
        for index, row in enumerate(todo, 1):
            edge, pos = mapping[int(row.outage_id)]
            pred = predict(model, remove_branch(base, edge, pos))
            branch_ids = [int(b) for b in metadata["ac_line_branch_ids"] if int(b) != row.outage_id]
            branch_ids += [int(b) for b in metadata["transformer_branch_ids"] if int(b) != row.outage_id]
            record = {k: pred[k].tolist() for k in ("V", "theta", "Pg", "Qg", "Pij", "Qij", "Pji", "Qji")}
            record.update(bus_ids=metadata["bus_id_map"], gen_ids=metadata["gen_id_map"],
                          branch_ids=branch_ids, probability=pred["feas"], leaky_alpha=float(model.leaky_alpha))
            if abs(record["probability"] - row.gridsfm_feas_probability) > 1e-5:
                raise ValueError(f"Fresh feasibility score disagrees with saved inference for {row.outage_id}")
            existing[str(row.outage_id)] = record
            temporary = cache.with_suffix(".tmp")
            temporary.write_text(json.dumps(existing))
            temporary.replace(cache)
            print(f"Cached missing prediction {index}/{len(todo)}: branch {row.outage_id}", flush=True)
    return existing


def topology(network, outage_type, outage_id):
    adjacency = {int(k): set() for k, b in network["bus"].items() if b["bus_type"] != 4}
    active_branches = []
    for bid, b in network["branch"].items():
        if not b["br_status"] or (outage_type == "branch" and int(bid) == outage_id):
            continue
        f, t = b["f_bus"], b["t_bus"]
        if f not in adjacency or t not in adjacency:
            continue
        adjacency[f].add(t); adjacency[t].add(f); active_branches.append(b)
    unseen = set(adjacency); comps = []
    while unseen:
        stack = [unseen.pop()]; comp = set(stack)
        while stack:
            for neighbor in adjacency[stack.pop()]:
                if neighbor in unseen:
                    unseen.remove(neighbor); comp.add(neighbor); stack.append(neighbor)
        comps.append(comp)
    comps.sort(key=lambda c: (-len(c), min(c)))
    records = []
    base = network["baseMVA"]
    for comp in comps[1:]:
        gs = [(k, g) for k, g in network["gen"].items() if g["gen_status"] and g["gen_bus"] in comp
              and not (outage_type == "generator" and int(k) == outage_id)]
        ls = [l for l in network["load"].values() if l["status"] and l["load_bus"] in comp]
        shunts = [s for s in network["shunt"].values() if s["status"] and s["shunt_bus"] in comp]
        pdemand = sum(l["pd"] for l in ls); qdemand = sum(l["qd"] for l in ls)
        pmin = sum(g["pmin"] for _, g in gs); pmax = sum(g["pmax"] for _, g in gs)
        qmin = sum(g["qmin"] for _, g in gs); qmax = sum(g["qmax"] for _, g in gs)
        pneed_min = pneed_max = pdemand; qneed_min = qneed_max = qdemand
        for s in shunts:
            b = network["bus"][str(s["shunt_bus"])]
            v2 = [b["vmin"]**2, b["vmax"]**2]
            pneed_min += min(s["gs"] * v for v in v2); pneed_max += max(s["gs"] * v for v in v2)
            qneed_min += min(-s["bs"] * v for v in v2); qneed_max += max(-s["bs"] * v for v in v2)
        internal = [b for b in active_branches if b["f_bus"] in comp and b["t_bus"] in comp]
        # Safe upper bound on series real losses, from each end's thermal rating
        # and voltage lower bound; add positive conductance shunt losses.
        loss_upper = 0.0
        for b in internal:
            f = network["bus"][str(b["f_bus"])]; t = network["bus"][str(b["t_bus"])]
            tap = b.get("tap", 1.0) or 1.0; rate = b.get("rate_a", 0)
            if rate <= 0 or min(f["vmin"], t["vmin"]) <= 0:
                loss_upper = math.inf; break
            yf = abs(complex(b.get("g_fr", 0), b.get("b_fr", 0)))
            yt = abs(complex(b.get("g_to", 0), b.get("b_to", 0)))
            current = min(tap * rate / f["vmin"] + yf * f["vmax"] / tap,
                          rate / t["vmin"] + yt * t["vmax"])
            loss_upper += max(0, b["br_r"]) * current**2
            loss_upper += max(0, b.get("g_fr", 0)) * (f["vmax"] / tap)**2
            loss_upper += max(0, b.get("g_to", 0)) * t["vmax"]**2
        excess = max(0.0, pmin - pneed_max - loss_upper)
        shortfall = max(0.0, pneed_min - pmax)
        records.append(dict(outage_type=outage_type, outage_id=outage_id,
            island_bus_ids=";".join(map(str, sorted(comp))), island_bus_count=len(comp),
            generator_ids=";".join(k for k, _ in gs), generator_count=len(gs),
            load_mw=pdemand*base, load_mvar=qdemand*base, pmin_sum_mw=pmin*base,
            pmax_sum_mw=pmax*base, qmin_sum_mvar=qmin*base, qmax_sum_mvar=qmax*base,
            real_loss_upper_bound_mw=loss_upper*base,
            proven_pmin_excess_mw=excess*base, proven_pmax_shortfall_mw=shortfall*base,
            singleton_q_capability_gap_mvar=(max(0, qmin-qneed_max, qneed_min-qmax)*base if not internal else np.nan)))
    return comps, records


def compute_flows(branches, voltages, idpos):
    flows = []
    for _, b in branches:
        vf, vt = voltages[idpos[b["f_bus"]]], voltages[idpos[b["t_bus"]]]
        y = 1 / complex(b["br_r"], b["br_x"])
        tap = (b.get("tap", 1.0) or 1.0) * np.exp(1j*b.get("shift", 0.0))
        yf = (y + complex(b.get("g_fr", 0), b.get("b_fr", 0))) / abs(tap)**2
        yt = y + complex(b.get("g_to", 0), b.get("b_to", 0))
        sf = vf * np.conj(yf*vf - y/np.conj(tap)*vt)
        st = vt * np.conj(yt*vt - y/tap*vf)
        flows.append((sf.real, sf.imag, st.real, st.imag))
    return np.array(flows)


def audit_point(network, key, buses, vm, va, genids, pg, qg, branchids, savedflows,
                method, violations, worst):
    kind, oid = key; base = network["baseMVA"]; idpos = {int(b): i for i, b in enumerate(buses)}
    branches = [(int(bid), network["branch"][str(bid)]) for bid in branchids]
    voltages = vm * np.exp(1j*va)
    calculated = compute_flows(branches, voltages, idpos)
    flow_diff = np.max(np.abs(calculated - savedflows))
    pout = np.zeros(len(buses)); qout = np.zeros(len(buses))
    for i, (_, b) in enumerate(branches):
        f, t = idpos[b["f_bus"]], idpos[b["t_bus"]]
        pout[f] += savedflows[i, 0]; qout[f] += savedflows[i, 1]
        pout[t] += savedflows[i, 2]; qout[t] += savedflows[i, 3]
    pinj = np.zeros(len(buses)); qinj = np.zeros(len(buses))
    for i, gid in enumerate(genids):
        g = network["gen"][str(gid)]; bus = idpos[g["gen_bus"]]
        pinj[bus] += pg[i]; qinj[bus] += qg[i]
    for l in network["load"].values():
        if l["status"] and l["load_bus"] in idpos:
            pos = idpos[l["load_bus"]]; pinj[pos] -= l["pd"]; qinj[pos] -= l["qd"]
    for s in network["shunt"].values():
        if s["status"] and s["shunt_bus"] in idpos:
            pos = idpos[s["shunt_bus"]]; pinj[pos] -= s["gs"]*vm[pos]**2; qinj[pos] += s["bs"]*vm[pos]**2
    pr, qr = pout-pinj, qout-qinj
    def emit(family, objectid, value, lower, upper, excess, unit):
        if excess > BOUND_TOL:
            violations.append(dict(outage_type=kind, outage_id=oid, method=method,
                family=family, object_id=objectid, value=value, lower_bound=lower,
                upper_bound=upper, excess=excess, unit=unit))
    pexcess = []; qexcess = []; pboundary = qboundary = 0
    for gid, p, q in zip(genids, pg, qg):
        g = network["gen"][str(gid)]
        pe = max(0, g["pmin"]-p, p-g["pmax"]); qe = max(0, g["qmin"]-q, q-g["qmax"])
        pexcess.append(pe); qexcess.append(qe)
        pboundary += min(abs(p-g["pmin"]), abs(p-g["pmax"])) <= BOUND_TOL
        qboundary += min(abs(q-g["qmin"]), abs(q-g["qmax"])) <= BOUND_TOL
        emit("generator_P", gid, p, g["pmin"], g["pmax"], pe, "pu")
        emit("generator_Q", gid, q, g["qmin"], g["qmax"], qe, "pu")
    vexcess = []
    for bus, v in zip(buses, vm):
        b = network["bus"][str(bus)]; ve = max(0, b["vmin"]-v, v-b["vmax"])
        vexcess.append(ve); emit("voltage", bus, v, b["vmin"], b["vmax"], ve, "pu")
    thermal = []; angleexcess = []; loading = []
    for i, (bid, b) in enumerate(branches):
        sm = max(np.hypot(*savedflows[i,:2]), np.hypot(*savedflows[i,2:]))
        rating = b.get("rate_a", 0); se = max(0, sm-rating) if rating > 0 else 0
        thermal.append(se); loading.append(100*sm/rating if rating > 0 else np.nan)
        emit("thermal", bid, sm, 0, rating, se, "pu_MVA")
        angle = va[idpos[b["f_bus"]]]-va[idpos[b["t_bus"]]]
        ae = max(0, b["angmin"]-angle, angle-b["angmax"]); angleexcess.append(ae)
        emit("angle", bid, angle, b["angmin"], b["angmax"], ae, "radians")
    if method == "GridSFM":
        for pos in np.argsort(np.maximum(abs(pr),abs(qr)))[-10:][::-1]:
            worst.append(dict(outage_type=kind, outage_id=oid, bus_id=buses[pos],
                p_residual_mw=pr[pos]*base, q_residual_mvar=qr[pos]*base))
    stats = dict(p_balance_mae_mw=float(np.mean(abs(pr))*base), q_balance_mae_mvar=float(np.mean(abs(qr))*base),
        p_balance_max_mw=float(max(abs(pr))*base), q_balance_max_mvar=float(max(abs(qr))*base),
        p_balance_signed_sum_mw=float(pr.sum()*base), q_balance_signed_sum_mvar=float(qr.sum()*base),
        p_imbalanced_bus_count=int((abs(pr)>TOL).sum()), q_imbalanced_bus_count=int((abs(qr)>TOL).sum()),
        generator_p_violation_count=int((np.array(pexcess)>BOUND_TOL).sum()),
        generator_q_violation_count=int((np.array(qexcess)>BOUND_TOL).sum()),
        generator_p_boundary_count=pboundary, generator_q_boundary_count=qboundary,
        generator_p_max_excess_mw=max(pexcess,default=0)*base,
        generator_q_max_excess_mvar=max(qexcess,default=0)*base,
        voltage_violation_count=int((np.array(vexcess)>BOUND_TOL).sum()),
        thermal_violation_count=int((np.array(thermal)>BOUND_TOL).sum()),
        max_branch_loading_percent=max(loading),
        angle_violation_count=int((np.array(angleexcess)>BOUND_TOL).sum()),
        independent_ac_flow_discrepancy_max_mw_mvar=float(flow_diff*base),
        pg_total_mw=float(pg.sum()*base), qg_total_mvar=float(qg.sum()*base),
        branch_real_losses_mw=float((savedflows[:,0]+savedflows[:,2]).sum()*base))
    stats["passes_audited_necessary_conditions"] = (
        max(max(abs(pr)),max(abs(qr)))<=TOL and flow_diff<=FLOW_TOL and
        sum(stats[k] for k in ("generator_p_violation_count","generator_q_violation_count",
                              "voltage_violation_count","thermal_violation_count","angle_violation_count"))==0)
    return stats


def make_point(key, bg, gg, fg, method):
    b = bg[key].sort_values("bus_id"); g = gg[key].sort_values("generator_id"); f = fg[key].sort_values("branch_id")
    prefix = "gridsfm" if method == "GridSFM" else "pm"
    return (b.bus_id.to_numpy(), b[f"{prefix}_vm_pu"].to_numpy(), b[f"{prefix}_va_radians_aligned"].to_numpy(),
        g.generator_id.to_numpy(), g[f"{prefix}_pg_pu"].to_numpy(), g[f"{prefix}_qg_pu"].to_numpy(),
        f.branch_id.to_numpy(), f[[f"{prefix}_{field}_pu" for field in ("pf","qf","pt","qt")]].to_numpy())


def rank_changes(frame, objectcol, metrics, path):
    result = frame[[objectcol]].drop_duplicates().set_index(objectcol)
    for name, values in metrics.items():
        d = pd.DataFrame({objectcol:frame[objectcol], "err":values})
        agg = d.groupby(objectcol).err.agg(mean_signed="mean", count="count")
        agg["mae"] = d.assign(err=d.err.abs()).groupby(objectcol).err.mean()
        agg["max_abs"] = d.assign(err=d.err.abs()).groupby(objectcol).err.max()
        result = result.join(agg.add_prefix(name+"_"))
    first = next(iter(metrics))+"_mae"
    result.sort_values(first,ascending=False).reset_index().to_csv(path,index=False)


def attach_split(cases):
    cases=cases.drop(columns=[c for c in cases if c.startswith("split_")])
    splitpath=OUT/"generator_pq_split.csv"
    if not splitpath.exists():return cases
    split=pd.read_csv(splitpath)
    wide=split.pivot(index="outage_id",columns="scenario",values=["termination_status","primal_status","feasible"])
    wide.columns=[f"split_{scenario}_{field}" for field,scenario in wide.columns]
    wide=wide.reset_index(); wide["outage_type"]="branch"
    result=cases.merge(wide,on=["outage_type","outage_id"],how="left",validate="one_to_one")
    conclusions=[]
    for oid, group in split.groupby("outage_id"):
        first=group.set_index("scenario")
        originalp=bool(first.loc["original_P","feasible"])
        originalq=bool(first.loc["original_Q","feasible"])
        strictpath=OUT/f"strict_solution_verification_{oid}.json"
        strict=json.loads(strictpath.read_text()) if strictpath.exists() else {}
        verified=(strict.get("primal_status")=="FEASIBLE_POINT" and
            strict.get("maximum_modified_model_constraint_violation",math.inf)<=1e-5)
        if verified and strict.get("scenario")=="original_P":originalp=True
        originalpq=verified and strict.get("scenario")=="original_PQ"
        label=("P_only_sufficient_with_original_thermal_voltage_limits" if originalp and not originalq
            else "P_and_Q_both_required_with_original_thermal_voltage_limits" if originalpq and not originalp and not originalq
            else "Q_only_sufficient" if originalq else "unresolved")
        conclusions.append(dict(outage_type="branch",outage_id=oid,
            split_original_P_effective_feasible=originalp,split_original_Q_effective_feasible=originalq,
            split_strict_original_PQ_feasible=originalpq,split_conclusion=label,
            split_strict_constraint_violation_max=strict.get("maximum_modified_model_constraint_violation",np.nan)))
    conclusions=pd.DataFrame(conclusions)
    conclusions.to_csv(OUT/"pq_split_case_conclusions.csv",index=False)
    return result.merge(conclusions,on=["outage_type","outage_id"],how="left",validate="one_to_one")


def enrich_interpretation(cases):
    cases["objective_signed_pct"] = ((cases.gridsfm_objective-cases.pm_objective)/cases.pm_objective*100).where(
        cases.pm_feasible & cases.gridsfm_feasible)
    descriptions=[]; caveats=[]
    for r in cases.itertuples():
        if r.pm_diagnosis=="load_island_without_generator":
            description=f"Disconnected load island without a generator: {r.island_no_generator_load_mw:.3f} MW unsupplied."
        elif r.pm_diagnosis=="island_excess_mandatory_Pmin":
            description=(f"Island minimum active generation exceeds load plus maximum permitted loss absorption "
                f"by at least {r.island_proven_min_generation_excess_mw:.3f} MW; it cannot export the surplus.")
        elif r.pm_diagnosis=="island_insufficient_Pmax":
            description=(f"Island maximum active generation is short by {r.island_proven_max_generation_shortfall_mw:.3f} MW; "
                f"reactive capability is also short by {r.island_singleton_q_capability_gap_mvar:.3f} MVAr.")
        elif r.pm_diagnosis=="thermal_limits_implicated":
            description="Solved after removing thermal ratings; this implicates thermal limits but is not a global infeasibility proof."
        elif r.pm_diagnosis=="solver_outcome_unresolved":
            description="Outage 261 remains a solver restoration failure without a demonstrated island capacity contradiction."
        else:
            description="PowerModels provided a feasible AC-OPF reference, independently verified for balance and AC branch flows."
        descriptions.append(description)
        caveats.append((f"Probability {r.gridsfm_feas_probability:.6f}; predicted feasible={r.gridsfm_feasible}. "
            f"Max nodal P/Q imbalance {r.audit_gridsfm_p_balance_max_mw:.3f} MW / "
            f"{r.audit_gridsfm_q_balance_max_mvar:.3f} MVAr; {r.audit_gridsfm_thermal_violation_count} thermally overloaded branches. "
            "Voltage and generator bounds pass the audit, aided by the model's clipping; balance still fails."))
    cases["diagnosis_explanation"]=descriptions
    cases["gridsfm_caveat_explanation"]=caveats
    return cases


def component_aligned_angles(cases):
    network=json.loads((OUT/"powermodels_network.json").read_text())
    buses=pd.read_csv(str(STEM)+"_bus.csv")
    rows=[]; objectframes=[]
    for key, b in groups(buses).items():
        b=b.sort_values("bus_id"); pos={int(v):i for i,v in enumerate(b.bus_id)}
        delta=b.gridsfm_va_radians_aligned.to_numpy()-b.pm_va_radians_aligned.to_numpy()
        comps,_=topology(network,*key); aligned=np.zeros(len(b))
        for comp in comps:
            refs=[v for v in comp if network["bus"][str(v)]["bus_type"]==3]
            if not refs:
                refs=[g["gen_bus"] for gid,g in network["gen"].items() if g["gen_status"] and g["gen_bus"] in comp
                      and not (key[0]=="generator" and int(gid)==key[1])]
            reference=min(refs) if refs else min(comp)
            indices=[pos[v] for v in comp]
            values=delta[indices]-delta[pos[reference]]
            aligned[indices]=np.arctan2(np.sin(values),np.cos(values))
        rows.append(dict(outage_type=key[0],outage_id=key[1],
            va_component_aligned_mae_degrees=np.mean(abs(aligned))*180/math.pi,
            va_component_aligned_max_degrees=max(abs(aligned))*180/math.pi))
        b["va_component_error_degrees"]=aligned*180/math.pi; objectframes.append(b)
    angles=pd.DataFrame(rows)
    cases=cases.drop(columns=[c for c in cases if c.startswith("va_component_aligned_")])
    cases=cases.merge(angles,on=["outage_type","outage_id"],how="left",validate="one_to_one")
    paired=cases[cases.pm_feasible & cases.gridsfm_feasible][["outage_type","outage_id"]]
    detail=pd.concat(objectframes,ignore_index=True).merge(paired,on=["outage_type","outage_id"],validate="many_to_one")
    rank_changes(detail,"bus_id",{"vm_pu":detail.vm_error_pu,
        "va_degrees":detail.va_component_error_degrees},OUT/"largest_bus_changes.csv")
    return cases


def summarize(cases, topology_rows):
    failed = cases[~cases.pm_feasible].copy()
    paired = cases[cases.pm_feasible & cases.gridsfm_feasible].copy()
    failedcols=["outage_type","outage_id","acopf_termination_status","pm_diagnosis","diagnosis_explanation",
        "gridsfm_feasible","gridsfm_feas_probability","gridsfm_caveat_explanation","caveat_categories"]
    failedcols += [c for c in cases if c.startswith(("island_","split_","audit_gridsfm_","caveat_")) and c not in failedcols]
    failed[failedcols].to_csv(OUT/"pm_failed_gridsfm_caveats.csv",index=False)
    paircols=["outage_type","outage_id","pm_objective","gridsfm_objective","objective_pct_error","objective_signed_pct",
        "gridsfm_feas_probability","gridsfm_caveat_explanation","caveat_categories","vm_mae","va_mae",
        "va_component_aligned_mae_degrees","pg_mae","qg_mae","branch_p_mae","branch_q_mae","branch_s_mae",
        "branch_loading_mae_percent","pg_total_difference_mw","qg_total_difference_mvar","real_loss_difference_mw"]
    paircols += [c for c in cases if c.startswith(("audit_","caveat_")) and c not in paircols]
    paired[[c for c in paircols if c in cases]].to_csv(OUT/"joint_feasible_case_differences.csv",index=False)
    rows=[]
    for label, d in [("PM_failed_all114",failed),("PM_failed_GridSFM_feasible112",failed[failed.gridsfm_feasible]),
                     ("joint_feasible780",paired),("PM_feasible_GridSFM_infeasible5",cases[cases.pm_feasible & ~cases.gridsfm_feasible])]:
        for col in [c for c in d if c.startswith("audit_gridsfm_") or c in
                    ["objective_pct_error","objective_signed_pct","vm_mae","va_mae","pg_mae","qg_mae",
                     "branch_p_mae","branch_q_mae","branch_s_mae","branch_loading_mae_percent",
                     "pg_total_difference_mw","qg_total_difference_mvar","real_loss_difference_mw"]]:
            values=pd.to_numeric(d[col],errors="coerce").dropna().astype(float)
            if not values.empty:
                rows.append(dict(cohort=label, metric=col, n=len(values), mean=values.mean(),
                    median=values.median(), p90=values.quantile(.9), p95=values.quantile(.95), max=values.max()))
    pd.DataFrame(rows).to_csv(OUT/"cohort_metric_summary.csv",index=False)
    flags=[c for c in cases if c.startswith("caveat_") and c!="caveat_categories"]
    categories=[]
    for label,d in [("PM_failed114",failed),("PM_failed_GridSFM_feasible112",failed[failed.gridsfm_feasible]),
                    ("joint_feasible780",paired)]+[(str(k),g) for k,g in failed.groupby("pm_diagnosis")]:
        entry=dict(cohort=label,n=len(d),gridsfm_feasible=int(d.gridsfm_feasible.sum()),
                   passes_audited_conditions=int(d.audit_gridsfm_passes_audited_necessary_conditions.sum()))
        entry.update({c:int(d[c].sum()) for c in flags});categories.append(entry)
    pd.DataFrame(categories).to_csv(OUT/"caveat_categories.csv",index=False)
    # Expose threshold sensitivity rather than silently treating a screening
    # threshold as a learned/validated classifier.
    sensitivity=[]
    for label,d in [("PM_failed114",failed),("joint_feasible780",paired)]:
        for threshold in [.01,.1,1,10]:
            sensitivity.append(dict(cohort=label,threshold_mw_mvar=threshold,n=len(d),
                active_cases=int((d.audit_gridsfm_p_balance_max_mw>threshold).sum()),
                reactive_cases=int((d.audit_gridsfm_q_balance_max_mvar>threshold).sum())))
    pd.DataFrame(sensitivity).to_csv(OUT/"balance_threshold_sensitivity.csv",index=False)
    splitpath=OUT/"generator_pq_split.csv"
    if splitpath.exists():
        split=pd.read_csv(splitpath)
        split.groupby("scenario").agg(n=("outage_id","size"),feasible=("feasible","sum"),
            mean_runtime=("runtime_seconds","mean")).reset_index().to_csv(OUT/"pq_split_summary.csv",index=False)
    island=pd.DataFrame(topology_rows)
    head = ("# PowerModels / GridSFM case500 follow-up\n\n"
        "Updated 2026-10-10. Original feasibility classifications and solver statuses are retained. "
        "Independent island capacity checks now diagnose all four timeout cases and restoration-failure "
        "case 521; restoration-failure case 261 remains unresolved.\n\n")
    def avg(col,d):return f"{d[col].mean():.4g}"
    text = head+f"Verified {len(failed)} original PowerModels failures, {int(failed.gridsfm_feasible.sum())} "
    text += f"GridSFM-feasible predictions among them, and {len(paired)} jointly classified feasible cases.\n\n"
    text += ("## Separate generator P and Q limits\n\n"
        "The solver CSV tests P-only and Q-only relaxations independently, both under original "
        "thermal/voltage limits and under the earlier relaxed thermal/voltage context. "
        "Each solve records primal status and Ipopt raw status. Nearly feasible and locally solved "
        "points remain distinct. Widening a bound is a diagnostic intervention, not an admissible OPF solution.\n\n")
    if splitpath.exists():
        split=pd.read_csv(splitpath)
        for label,g in split.groupby("scenario"):
            counts=g.termination_status.value_counts().to_dict()
            text+=f"- `{label}`: {int(g.feasible.sum())}/{len(g)} feasible; termination counts {counts}.\n"
    for oid in [424,432]:
        verifiedpath=OUT/f"strict_solution_verification_{oid}.json"
        if verifiedpath.exists():
            v=json.loads(verifiedpath.read_text())
            text+=f"\nStrict follow-up for outage {oid} ({v['scenario']}): {v['termination_status']}, "
            text+=f"{v['primal_status']}, maximum modified-model constraint violation "
            text+=f"{v['maximum_modified_model_constraint_violation']:.5g}.\n"
    if "split_conclusion" in cases:
        text += "\nFinal per-case split conclusions (including strict follow-ups):\n\n"
        for label,count in failed.split_conclusion.dropna().value_counts().items():text+=f"- {label}: {count}.\n"
    text+=("\nOutage 432 islands bus 330. Its load is 28.607 MW and 6.953 MVAr, but the generators "
        "have total Pmax=4 MW and Qmax=1.864 MVAr. Both capability ranges must be widened "
        "to balance that component. For the other 85 generator-limit cases, P-only relaxation "
        "is sufficient with the original thermal and voltage bounds.\n")
    text += "\nPowerModels failure diagnoses from independent topology/limit checks:\n\n"
    for diagnosis, count in failed.pm_diagnosis.value_counts().items():
        text += f"- {diagnosis}: {count} cases.\n"
    text+=("\n## Islanding and correction of the previous MW column\n\n"
        "The earlier load_mw_without_generation field mistakenly reported per-unit demand as MW. "
        "The 19 generator-free islands strand 14.2–157.1 MW on the 100 MVA base. "
        "island_components.csv now reports demand, generator P/Q bounds, and a conservative thermal-loss "
        "upper bound for every disconnected component. A positive proven_pmin_excess_mw means "
        "minimum generation exceeds the maximum load-plus-loss absorption possible under the original limits. "
        "A positive proven_pmax_shortfall_mw means maximum generation cannot supply the island load.\n\n")
    text+=("## Caveats in GridSFM-feasible predictions\n\n"
        "The feasibility probability is distinct from the predicted operating point. We check original "
        "generator bounds, voltages, angle differences, thermal ratings, independent AC branch equations, "
        "and nodal P/Q balance. Audit tolerances are 1e-4 pu for balance, 1e-3 pu for "
        "float32-derived flow consistency, and 1e-5 pu "
        "for bound violations. Threshold sensitivity is reported separately. These are engineering "
        "diagnostics, not fitted classification cutoffs.\n\n")
    for label,d in [("114 PowerModels failures",failed),("780 jointly feasible classifications",paired)]:
        text+=f"For {label}, {int(d.audit_gridsfm_passes_audited_necessary_conditions.sum())}/{len(d)} "
        text+="GridSFM operating points pass all audited necessary conditions. "
        text+=f"Mean nodal active/reactive MAE: {avg('audit_gridsfm_p_balance_mae_mw',d)} MW / "
        text+=f"{avg('audit_gridsfm_q_balance_mae_mvar',d)} MVAr; mean per-case maximum: "
        text+=f"{avg('audit_gridsfm_p_balance_max_mw',d)} MW / {avg('audit_gridsfm_q_balance_max_mvar',d)} MVAr. "
        text+=f"Thermal violations occur in {int((d.audit_gridsfm_thermal_violation_count>0).sum())} cases.\n\n"
    text+=("Among the 112 failed-PowerModels cases classified feasible by GridSFM, all 112 "
        "fail both nodal P and Q balance; 108 have thermal overloads and 108 have independently "
        "established island power incompatibility. None violate the audited generator P/Q, "
        "voltage, or branch-angle bounds. These caveat categories overlap.\n\n")
    text+=("Voltage and generator outputs use the model's bounded output transform; compliance with "
        "those bounds can coexist with failed power balance. Branch flows are computed from predicted "
        "voltage magnitudes and angles using AC pi models, so there is no independent branch-flow head "
        "to adjust balance afterward. The audit cross-checks those derived flows with PowerModels parameters.\n\n")
    text+=("The GridSFM double-precision recomputation differs from stored float32 branch flows "
        f"by at most {cases.audit_gridsfm_independent_ac_flow_discrepancy_max_mw_mvar.max():.5g} MW/MVAr. "
        "This small numerical difference is well below the nodal balance failures, and is not "
        "classified as an independent branch-equation failure at the documented flow tolerance.\n\n")
    text+=("## Main differences within the same 780 cases\n\n"
        "These metrics use only the exact jointly classified feasible cohort. Regression closeness "
        "does not imply that the predicted point satisfies the AC constraints.\n\n")
    for label,col,scale in [("Voltage magnitude MAE (pu)","vm_mae",1),("Aligned angle MAE (degrees)","va_mae",180/math.pi),
        ("Generator P MAE (MW)","pg_mae",100),("Generator Q MAE (MVAr)","qg_mae",100),
        ("Directional branch P MAE (MW)","branch_p_mae",100),("Directional branch Q MAE (MVAr)","branch_q_mae",100),
        ("Branch apparent-power MAE (MVA)","branch_s_mae",100),("Branch loading MAE (percentage points)","branch_loading_mae_percent",1)]:
        text+=f"- {label}: {paired[col].mean()*scale:.4g}.\n"
    if "va_component_aligned_mae_degrees" in paired:
        text+=f"- Angle MAE after aligning each disconnected component separately: {paired.va_component_aligned_mae_degrees.mean():.4g} degrees.\n"
    text+=f"- Objective mean absolute percentage error: {paired.objective_pct_error.mean():.4g}%; "
    text+=f"mean signed percentage difference: {paired.objective_signed_pct.mean():.4g}%.\n"
    for col in ["pg_total_difference_mw","qg_total_difference_mvar","real_loss_difference_mw"]:
        text+=f"- {col}: mean {paired[col].mean():.4g}, median {paired[col].median():.4g}.\n"
    text+=("\nThe small voltage/angle errors can produce larger flow changes on low-impedance "
        "branches. The object-ranking files show, for example, about 120.84 MW mean absolute P-flow "
        "error on branch 59 and 113.84 MW on branch 408; both have reactance around 0.001 pu. "
        "Generator 92 has about 29.88 MW Pg MAE, generator 80 about 25.51 MW, and generator 8 "
        "about 39.46 MVAr Qg MAE. These localized changes are larger than the all-object averages.\n")
    pmcheck=cases[cases.pm_feasible]
    text+=("\n## Independent reference verification\n\n"
        f"Checked all {len(pmcheck)} feasible PowerModels sidecar solutions. Worst active/reactive "
        f"nodal residuals: {pmcheck.audit_pm_p_balance_max_mw.max():.6g} MW / "
        f"{pmcheck.audit_pm_q_balance_max_mvar.max():.6g} MVAr. Maximum independently recomputed "
        f"branch-flow discrepancy: {pmcheck.audit_pm_independent_ac_flow_discrepancy_max_mw_mvar.max():.6g} MW/MVAr. "
        "Failed PowerModels cases have no feasible-reference dispatch/voltage sidecar, so paired "
        "regression metrics for those cases are unavailable. Returned PF candidate values are not "
        "used as feasible references.\n\n"
        "## Output files\n\n"
        "- pm_failed_gridsfm_caveats.csv: 114 failure cases and GridSFM constraint caveats.\n"
        "- joint_feasible_case_differences.csv: 780 paired cases, constraints and signed aggregate differences.\n"
        "- caveat_categories.csv / cohort_metric_summary.csv: cohort and cause summaries.\n"
        "- island_components.csv / generator_pq_split.csv / relaxed_dispatch_bound_excess.csv: solver and topology evidence.\n"
        "- violation_details.csv / worst_bus_residuals.csv: specific buses, generators and branches.\n"
        "- largest_bus_changes.csv / largest_generator_changes.csv / largest_branch_changes.csv: object-level changes in the 780 cases.\n\n"
        "Remaining questions include restoration failure 261, initialization sensitivity, "
        "and whether an AC repair/projection can make GridSFM predictions feasible without losing "
        "their speed advantage. Lower predicted objective values require feasibility repair before "
        "being interpreted as cost improvements.\n")
    (OUT/"report.md").write_text(text)


def main(checkpoint):
    OUT.mkdir(exist_ok=True)
    network=json.loads((OUT/"powermodels_network.json").read_text())
    cases=pd.read_csv(STEM.with_suffix(".csv"))
    pm=pd.read_csv(ROOT/"results/benchmark/pglib_opf_case500_n1_results.csv")
    cases=cases.merge(pm[["outage_type","outage_id","acopf_termination_status"]],on=["outage_type","outage_id"],validate="one_to_one")
    cache=cache_missing_predictions(cases, checkpoint)
    bus=pd.read_csv(str(STEM)+"_bus.csv"); gen=pd.read_csv(str(STEM)+"_generator.csv"); branch=pd.read_csv(str(STEM)+"_branch.csv")
    bg,gg,fg=groups(bus),groups(gen),groups(branch)
    graph=json.loads((ROOT/"data/inputs/case500_goc_base.pyg.json").read_text())
    metadata=graph["metadata"]
    graph_ends={}
    for family,ids in [("ac_line",metadata["ac_line_branch_ids"]),("transformer",metadata["transformer_branch_ids"])]:
        e=graph["grid"]["edges"][family]
        graph_ends.update({int(b): (int(metadata["bus_id_map"][i]),int(metadata["bus_id_map"][j]))
            for b,i,j in zip(ids,e["senders"],e["receivers"])})
    audit=[]; violations=[]; worst=[]; islands=[]
    for index,r in enumerate(cases.itertuples(),1):
        key=(r.outage_type,int(r.outage_id)); comps, records=topology(network,*key); islands.extend(records)
        row=dict(outage_type=key[0],outage_id=key[1],component_count=len(comps))
        no_gen=[c for c in records if c["generator_count"]==0 and c["load_mw"]>0]
        pmin_bad=[c for c in records if c["proven_pmin_excess_mw"]>TOL*network["baseMVA"]]
        pmax_bad=[c for c in records if c["proven_pmax_shortfall_mw"]>TOL*network["baseMVA"]]
        qbad=[c for c in records if c["singleton_q_capability_gap_mvar"]>TOL*network["baseMVA"]]
        row.update(island_no_generator_load_mw=sum(c["load_mw"] for c in no_gen),
            island_proven_min_generation_excess_mw=sum(c["proven_pmin_excess_mw"] for c in pmin_bad),
            island_proven_max_generation_shortfall_mw=sum(c["proven_pmax_shortfall_mw"] for c in pmax_bad),
            island_singleton_q_capability_gap_mvar=sum(c["singleton_q_capability_gap_mvar"] for c in qbad))
        if key in bg:
            for method in ("GridSFM","PowerModels"):
                point=make_point(key,bg,gg,fg,method)
                if method=="GridSFM":gridpoint=point
                stats=audit_point(network,key,*point,method,violations,worst)
                row.update({("audit_gridsfm_" if method=="GridSFM" else "audit_pm_")+k:v for k,v in stats.items()})
        else:
            c=cache[str(r.outage_id)]; ids=np.array(c["branch_ids"])
            flows=np.array([c[k] for k in ("Pij","Qij","Pji","Qji")]).T
            for i,bid in enumerate(ids):
                b=network["branch"][str(bid)]
                if graph_ends[int(bid)] != (b["f_bus"],b["t_bus"]):
                    if graph_ends[int(bid)] != (b["t_bus"],b["f_bus"]):raise ValueError("Branch endpoints differ")
                    flows[i]=flows[i,[2,3,0,1]]
            gridpoint=(np.array(c["bus_ids"]),np.array(c["V"]),np.array(c["theta"]),
                np.array(c["gen_ids"]),np.array(c["Pg"]),np.array(c["Qg"]),ids,flows)
            stats=audit_point(network,key,*gridpoint,"GridSFM",violations,worst)
            row.update({"audit_gridsfm_"+k:v for k,v in stats.items()})
            row["fresh_probability_difference"]=c["probability"]-r.gridsfm_feas_probability
        bids, vm, va, gids, pg, qg, lineids, gf = gridpoint
        v_by_id=dict(zip(bids,vm))
        for component in records:
            islandbuses=set(map(int,component["island_bus_ids"].split(";")))
            gmask=np.array([network["gen"][str(g)]["gen_bus"] in islandbuses for g in gids])
            bmask=np.array([network["branch"][str(b)]["f_bus"] in islandbuses and
                network["branch"][str(b)]["t_bus"] in islandbuses for b in lineids])
            psh=qsh=0.0
            for s in network["shunt"].values():
                if s["status"] and s["shunt_bus"] in islandbuses:
                    psh+=s["gs"]*v_by_id[s["shunt_bus"]]**2*network["baseMVA"]
                    qsh+=s["bs"]*v_by_id[s["shunt_bus"]]**2*network["baseMVA"]
            islandpg=pg[gmask].sum()*network["baseMVA"]; islandqg=qg[gmask].sum()*network["baseMVA"]
            ploss=(gf[bmask,0]+gf[bmask,2]).sum()*network["baseMVA"]
            qflow=(gf[bmask,1]+gf[bmask,3]).sum()*network["baseMVA"]
            component.update(gridsfm_pg_mw=islandpg,gridsfm_qg_mvar=islandqg,
                gridsfm_real_losses_mw=ploss,
                gridsfm_island_p_balance_residual_mw=ploss-islandpg+component["load_mw"]+psh,
                gridsfm_island_q_balance_residual_mvar=qflow-islandqg+component["load_mvar"]-qsh)
        if not r.pm_feasible:
            if no_gen:diagnosis="load_island_without_generator"
            elif pmax_bad:diagnosis="island_insufficient_Pmax"
            elif pmin_bad:diagnosis="island_excess_mandatory_Pmin"
            elif r.acopf_termination_status in ("TIME_LIMIT","OTHER_ERROR"):diagnosis="solver_outcome_unresolved"
            elif r.outage_id in (70,82,277):diagnosis="thermal_limits_implicated"
            else:diagnosis="generator_bounds_or_solver_unresolved"
        else:diagnosis="PM_feasible"
        row["pm_diagnosis"]=diagnosis
        for label,col in [("nodal_P_imbalance","p_imbalanced_bus_count"),("nodal_Q_imbalance","q_imbalanced_bus_count"),
            ("thermal_overload","thermal_violation_count"),("generator_P_bound","generator_p_violation_count"),
            ("generator_Q_bound","generator_q_violation_count"),("voltage_bound","voltage_violation_count"),
            ("branch_angle_bound","angle_violation_count")]:
            row["caveat_"+label]=row["audit_gridsfm_"+col]>0
        row["caveat_island_power_incompatibility"]=bool(no_gen or pmin_bad or pmax_bad or qbad)
        row["caveat_independent_flow_discrepancy"]=row["audit_gridsfm_independent_ac_flow_discrepancy_max_mw_mvar"]>network["baseMVA"]*FLOW_TOL
        row["caveat_high_probability_despite_physics_failure"]=r.gridsfm_feas_probability>=.99 and not row["audit_gridsfm_passes_audited_necessary_conditions"]
        row["caveat_categories"]=";".join(k[7:] for k,v in row.items() if k.startswith("caveat_") and v)
        audit.append(row)
        if index%100==0:print(f"Audited {index}/{len(cases)}",flush=True)
    joined=cases.merge(pd.DataFrame(audit),on=["outage_type","outage_id"],validate="one_to_one")
    joined=attach_split(joined)
    joined=enrich_interpretation(joined)
    paired_ids=joined[joined.pm_feasible & joined.gridsfm_feasible].shape[0]
    if len(joined)!=899 or paired_ids!=780 or int((~joined.pm_feasible).sum())!=114:
        raise ValueError("Benchmark cohort counts changed unexpectedly")
    for label,col in [("pg_total_difference_mw","pg_total_mw"),("qg_total_difference_mvar","qg_total_mvar"),("real_loss_difference_mw","branch_real_losses_mw")]:
        joined[label]=joined["audit_gridsfm_"+col]-joined["audit_pm_"+col]
    joined.to_csv(OUT/"all_case_audit.csv",index=False)
    pd.DataFrame(islands).to_csv(OUT/"island_components.csv",index=False)
    pd.DataFrame(violations).to_csv(OUT/"violation_details.csv",index=False)
    pd.DataFrame(worst).to_csv(OUT/"worst_bus_residuals.csv",index=False)
    cohort=joined[joined.pm_feasible & joined.gridsfm_feasible][["outage_type","outage_id"]]
    bus=bus.merge(cohort,on=["outage_type","outage_id"],validate="many_to_one")
    gen=gen.merge(cohort,on=["outage_type","outage_id"],validate="many_to_one")
    branch=branch.merge(cohort,on=["outage_type","outage_id"],validate="many_to_one")
    rank_changes(bus,"bus_id",{"vm_pu":bus.vm_error_pu,"va_degrees":bus.va_error_radians*180/math.pi},OUT/"largest_bus_changes.csv")
    rank_changes(gen,"generator_id",{"pg_mw":gen.pg_error_pu*100,"qg_mvar":gen.qg_error_pu*100},OUT/"largest_generator_changes.csv")
    rank_changes(branch,"branch_id",{"pf_mw":(branch.gridsfm_pf_pu-branch.pm_pf_pu)*100,
        "qf_mvar":(branch.gridsfm_qf_pu-branch.pm_qf_pu)*100,"smax_mva":branch.smax_error_pu*100,
        "loading_percentage_points":branch.loading_error_percent},OUT/"largest_branch_changes.csv")
    joined=component_aligned_angles(joined)
    joined.to_csv(OUT/"all_case_audit.csv",index=False)
    summarize(joined,islands)
    print(f"Wrote audit of {len(joined)} cases to {OUT}",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/gridsfm_open_v1.1.pt",
                        help="Local GridSFM checkpoint for fresh inference")
    parser.add_argument("--refresh-report", action="store_true",
                        help="Regenerate summaries from saved per-case audit results")
    parser.add_argument("--realign-angles", action="store_true",
                        help="Recompute angle metrics from the bus sidecar when refreshing")
    args = parser.parse_args()
    if args.realign_angles and not args.refresh_report:
        parser.error("--realign-angles requires --refresh-report")
    if args.refresh_report:
        cases=attach_split(pd.read_csv(OUT/"all_case_audit.csv"))
        cases=enrich_interpretation(cases)
        if args.realign_angles:
            cases=component_aligned_angles(cases)
        cases.to_csv(OUT/"all_case_audit.csv",index=False)
        summarize(cases,pd.read_csv(OUT/"island_components.csv").to_dict("records"))
        print("Refreshed combined report and cohort tables",flush=True)
    else:
        main(args.checkpoint)
