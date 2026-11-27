#=
Separate generator P and Q bounds for the 86 cases previously solved only after
joint generator-bound relaxation. Four independent OPFs per case: P-only/Q-only,
each with original operating limits and with thermal/voltage limits relaxed.
Run: julia --project=scripts/julia scripts/julia/separate_pq_limits.jl
PGLIB_SPLIT_LIMIT controls the per-solve CPU cap (default 45 seconds).
Outputs are resumable CSVs plus parsed PowerModels network JSON for the audit.
=#
using PowerModels, Ipopt, JuMP, JSON

const ROOT = dirname(dirname(@__DIR__))
const OUT = joinpath(ROOT, "results", "physics-audit")
mkpath(OUT)
const LIMIT = parse(Float64, get(ENV, "PGLIB_SPLIT_LIMIT", "45"))

function csvparse(line)
    fields=String[]; field=IOBuffer(); quoted=false; chars=collect(line); i=1
    while i<=length(chars)
        c=chars[i]
        if c=='"'
            if quoted && i<length(chars) && chars[i+1]=='"'
                print(field,'"'); i+=1
            else
                quoted=!quoted
            end
        elseif c==',' && !quoted
            push!(fields,String(take!(field)))
        else
            print(field,c)
        end
        i+=1
    end
    push!(fields,String(take!(field))); fields
end
function readrows(path)
    lines=readlines(path); header=csvparse(lines[1])
    [Dict(zip(header,csvparse(line))) for line in lines[2:end] if !isempty(line)]
end
esc(x)="\""*replace(string(x),'"'=>"\"\"")*"\""
network=PowerModels.parse_file(joinpath(ROOT,"data", "inputs", "pglib_opf_case500_goc.m"))
open(joinpath(OUT,"powermodels_network.json"),"w") do io
    JSON.print(io,network)
end
ids=sort([r["outage_id"] for r in readrows(joinpath(ROOT, "results", "failure-diagnostics", "pglib_case500_gen_relax_reruns_20261008.csv"))
    if lowercase(r["relaxed_generator_feasible"])=="true"];by=x->parse(Int,x))
path=joinpath(OUT,"generator_pq_split.csv")
header=["outage_id","scenario","relax_p","relax_q","relax_thermal_voltage","cpu_limit_seconds",
    "termination_status","primal_status","raw_status","feasible","runtime_seconds","objective",
    "original_p_bound_violation_count","original_q_bound_violation_count",
    "original_p_bound_excess_max_mw","original_q_bound_excess_max_mvar",
    "original_p_bound_excess_total_mw","original_q_bound_excess_total_mvar","error"]
done=isfile(path) ? Set((r["outage_id"],r["scenario"]) for r in readrows(path)) : Set()
dispatchpath=joinpath(OUT,"relaxed_dispatch_bound_excess.csv")
fresh=!isfile(path)
open(path,fresh ? "w" : "a") do io
    fresh && println(io,join(esc.(header),",")); flush(io)
    open(dispatchpath,isfile(dispatchpath) ? "a" : "w") do dio
        filesize(dispatchpath)==0 && println(dio,"outage_id,scenario,generator_id,bus_id,pg_pu,qg_pu,pmin_pu,pmax_pu,qmin_pu,qmax_pu,p_excess_mw,q_excess_mvar")
        for (idx,id) in enumerate(ids)
            for (scenario,relaxp,relaxq,tv) in [("tv_P",true,false,true),("tv_Q",false,true,true),
                    ("original_P",true,false,false),("original_Q",false,true,false)]
                (id,scenario) in done && continue
                n=deepcopy(network); n["branch"][id]["br_status"]=0
                if tv
                    for b in values(n["branch"]); b["rate_a"]=1e5; end
                    for b in values(n["bus"]); b["vmin"]=0.5; b["vmax"]=1.5; end
                end
                for g in values(n["gen"])
                    relaxp && (g["pmin"]=-1e5; g["pmax"]=1e5)
                    relaxq && (g["qmin"]=-1e5; g["qmax"]=1e5)
                end
                started=time(); status="EXCEPTION"; primal=""; raw=""; feasible=false
                objective=NaN; error=""; pc=0; qc=0; pmax=0.0; qmax=0.0; psum=0.0; qsum=0.0
                try
                    model=PowerModels.instantiate_model(n,PowerModels.ACPPowerModel,PowerModels.build_opf)
                    result=PowerModels.optimize_model!(model;optimizer=PowerModels.optimizer_with_attributes(
                        Ipopt.Optimizer,"print_level"=>0,"max_cpu_time"=>LIMIT))
                    status=string(result["termination_status"]); primal=string(result["primal_status"])
                    raw=JuMP.raw_status(model.model); objective=get(result,"objective",NaN)
                    feasible=primal=="FEASIBLE_POINT" && status in ("LOCALLY_SOLVED","OPTIMAL","ALMOST_LOCALLY_SOLVED")
                    if feasible
                        for (gid,g) in get(result["solution"],"gen",Dict())
                            original=network["gen"][gid]; original["gen_status"]==0 && continue
                            pg=g["pg"]; qg=g["qg"]
                            pe=max(0.0,original["pmin"]-pg,pg-original["pmax"])
                            qe=max(0.0,original["qmin"]-qg,qg-original["qmax"])
                            pc+=pe>1e-6; qc+=qe>1e-6
                            pmax=max(pmax,pe); qmax=max(qmax,qe); psum+=pe; qsum+=qe
                            if pe>1e-6 || qe>1e-6
                                println(dio,join((id,scenario,gid,original["gen_bus"],pg,qg,
                                    original["pmin"],original["pmax"],original["qmin"],original["qmax"],
                                    pe*network["baseMVA"],qe*network["baseMVA"]),","))
                            end
                        end
                    end
                catch ex
                    ex isa InterruptException && rethrow()
                    error=sprint(showerror,ex)
                end
                runtime=time()-started; base=network["baseMVA"]
                row=(id,scenario,relaxp,relaxq,tv,LIMIT,status,primal,raw,feasible,runtime,objective,
                    pc,qc,pmax*base,qmax*base,psum*base,qsum*base,error)
                println(io,join(esc.(row),",")); flush(io); flush(dio)
                println("[$idx/$(length(ids))] $id $scenario $status feasible=$feasible runtime=$(round(runtime;digits=2))")
                flush(stdout)
            end
        end
    end
end
