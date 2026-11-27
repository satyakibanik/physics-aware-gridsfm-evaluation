# Verify the one original-P-only solve whose solver status was nearly feasible.
# Preserve its status while independently measuring violations of the modified OPF.
using PowerModels, Ipopt, JuMP, JSON

const ROOT = dirname(dirname(@__DIR__))
outage_id=get(ENV,"PGLIB_VERIFY_OUTAGE","424")
relax_q=get(ENV,"PGLIB_VERIFY_Q","false")=="true"
strict=get(ENV,"PGLIB_VERIFY_STRICT","false")=="true"
network=PowerModels.parse_file(joinpath(ROOT, "data", "inputs", "pglib_opf_case500_goc.m"))
network["branch"][outage_id]["br_status"]=0
for gen in values(network["gen"])
    gen["pmin"]=-1e5; gen["pmax"]=1e5
    relax_q && (gen["qmin"]=-1e5; gen["qmax"]=1e5)
end
model=PowerModels.instantiate_model(network,PowerModels.ACPPowerModel,PowerModels.build_opf)
options=Pair{String,Any}["print_level"=>0,"max_cpu_time"=>45.0]
if strict
    append!(options,["tol"=>1e-8,"constr_viol_tol"=>1e-8,
        "acceptable_tol"=>1e-8,"acceptable_constr_viol_tol"=>1e-8,"bound_relax_factor"=>0.0])
end
result=PowerModels.optimize_model!(model;optimizer=PowerModels.optimizer_with_attributes(Ipopt.Optimizer,options...))
violations=JuMP.primal_feasibility_report(model.model)
report=Dict("outage_id"=>parse(Int,outage_id),"scenario"=>(relax_q ? "original_PQ" : "original_P"),
    "termination_status"=>string(result["termination_status"]),
    "primal_status"=>string(result["primal_status"]),"raw_status"=>JuMP.raw_status(model.model),
    "maximum_modified_model_constraint_violation"=>maximum(values(violations);init=0.0),
    "constraint_violation_count_above_1e_5"=>count(x->x>1e-5,values(violations)),
    "audit_tolerance"=>1e-5,"strict_solver_tolerances"=>strict,
    "worst_violations"=>[Dict("constraint"=>string(c),"violation"=>v)
        for (c,v) in sort(collect(violations);by=x->-x.second)[1:min(8,length(violations))]])
out=joinpath(ROOT, "results", "physics-audit",
    strict ? "strict_solution_verification_$(outage_id).json" :
    relax_q ? "combined_solution_verification.json" : "near_solution_verification.json")
open(out,"w") do io;JSON.print(io,report,2);end
println(report)
