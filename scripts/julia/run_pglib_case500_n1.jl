"""
Run N-1 AC power-flow and AC-OPF evaluations for the PGLib case500 benchmark.

Usage:
    julia --project=scripts/julia scripts/julia/run_pglib_case500_n1.jl

Prerequisites:
    Run from the repository root with Julia available on PATH. The project
    environment above provides PowerModels and Ipopt.

Environment variables:
    PGLIB_N1_LOG: Output CSV path (default: results/benchmark/pglib_opf_case500_n1_results.csv)
    PGLIB_OPF_MAX_CPU_SECONDS: Per-solve CPU time limit in seconds (default: 60)
    PGLIB_N1_MAX_OUTAGES: Maximum number of outages to evaluate (default: 0 meaning all)
    PGLIB_N1_MAX_BRANCHES: Legacy alias for PGLIB_N1_MAX_OUTAGES
    PGLIB_N1_OUTAGE_TYPE: Outage filter: all, branch, or generator (default: all)
    PGLIB_N1_BUS_LOG: AC-OPF bus results CSV path (default: powermodels_n1_bus_results.csv)
    PGLIB_N1_GENERATOR_LOG: AC-OPF generator results CSV path (default: powermodels_n1_generator_results.csv)
    PGLIB_N1_BRANCH_LOG: AC-OPF branch results CSV path (default: powermodels_n1_branch_results.csv)

Input:
    Reads the case500 benchmark model from data/inputs/pglib_opf_case500_goc.m.

Outputs:
    Writes a CSV with one row per outage, including outage metadata, PF
    termination and violation counts/details, AC-OPF feasibility/objective,
    and any solver errors for downstream comparison and benchmarking. Feasible
    AC-OPF bus voltages, in-service generator dispatch, and surviving branch
    flows are written to separate long-format CSV files.
"""

using Ipopt
using PowerModels

const ROOT = dirname(dirname(@__DIR__))
const BENCHMARK_DIR = joinpath(ROOT, "results", "benchmark")

case_file = joinpath(ROOT, "data", "inputs", "pglib_opf_case500_goc.m")
output_path = get(ENV, "PGLIB_N1_LOG", joinpath(BENCHMARK_DIR, "pglib_opf_case500_n1_results.csv"))
bus_output_path = get(ENV, "PGLIB_N1_BUS_LOG", joinpath(BENCHMARK_DIR, "powermodels_n1_bus_results.csv"))
generator_output_path = get(ENV, "PGLIB_N1_GENERATOR_LOG", joinpath(BENCHMARK_DIR, "powermodels_n1_generator_results.csv"))
branch_output_path = get(ENV, "PGLIB_N1_BRANCH_LOG", joinpath(BENCHMARK_DIR, "powermodels_n1_branch_results.csv"))
max_cpu_seconds = parse(Float64, get(ENV, "PGLIB_OPF_MAX_CPU_SECONDS", "60"))
max_cpu_seconds > 0 || error("PGLIB_OPF_MAX_CPU_SECONDS must be positive")
max_outages = parse(Int, get(ENV, "PGLIB_N1_MAX_OUTAGES", get(ENV, "PGLIB_N1_MAX_BRANCHES", "0")))
max_outages >= 0 || error("PGLIB_N1_MAX_OUTAGES cannot be negative")
outage_type_filter = lowercase(get(ENV, "PGLIB_N1_OUTAGE_TYPE", "all"))
outage_type_filter in ("all", "branch", "generator") ||
    error("PGLIB_N1_OUTAGE_TYPE must be all, branch, or generator")

if isdefined(PowerModels, :Memento)
    memento = getproperty(PowerModels, :Memento)
    memento.setlevel!(memento.getlogger(PowerModels), "error")
end

csv_escape(value) = "\"" * replace(string(value), "\"" => "\"\"") * "\""

function make_optimizer(max_cpu_seconds)
    PowerModels.optimizer_with_attributes(
        Ipopt.Optimizer,
        "print_level" => 0,
        "max_cpu_time" => max_cpu_seconds,
    )
end

function solve_captured(solver)
    started_at = time_ns()
    try
        result = solver()
        runtime_seconds = (time_ns() - started_at) / 1e9
        return result, "", runtime_seconds
    catch exception
        exception isa InterruptException && rethrow()
        runtime_seconds = (time_ns() - started_at) / 1e9
        return nothing, sprint(showerror, exception), runtime_seconds
    end
end

function solution_violations!(network, result)
    solution = get(result, "solution", nothing)
    solution === nothing && error("PowerModels returned no power-flow solution")
    bus_solution = get(solution, "bus", nothing)
    bus_solution === nothing && error("PowerModels returned no bus voltages")

    voltage_violations = String[]
    for bus_id in sort(collect(keys(network["bus"])); by=id -> parse(Int, id))
        bus = network["bus"][bus_id]
        bus["bus_type"] == 4 && continue
        voltage = bus_solution[bus_id]["vm"]
        if voltage < bus["vmin"] - 1e-6 || voltage > bus["vmax"] + 1e-6
            push!(voltage_violations, "$(bus_id):vm=$(round(voltage; digits=6))[$(bus["vmin"]),$(bus["vmax"])]")
        end
    end

    PowerModels.update_data!(network, solution)
    branch_flows = PowerModels.calc_branch_flow_ac(network)["branch"]
    branch_overloads = String[]
    for branch_id in sort(collect(keys(network["branch"])); by=id -> parse(Int, id))
        branch = network["branch"][branch_id]
        branch["br_status"] == 0 && continue
        rating = branch["rate_a"]
        rating > 0 || continue

        flow = branch_flows[branch_id]
        apparent_power = max(
            hypot(flow["pf"], flow["qf"]),
            hypot(flow["pt"], flow["qt"]),
        )
        if apparent_power > rating + 1e-6
            push!(branch_overloads, "$(branch_id):flow=$(round(apparent_power; digits=6)),rate_a=$(rating)")
        end
    end

    return length(voltage_violations), join(voltage_violations, ";"),
        length(branch_overloads), join(branch_overloads, ";")
end

function acopf_bus_results(result, network)
    solution = get(result, "solution", nothing)
    bus_solution = solution === nothing ? nothing : get(solution, "bus", nothing)
    bus_solution === nothing && return nothing

    results = NamedTuple{(:bus_id, :vm, :va),Tuple{String,Float64,Float64}}[]
    for bus_id in sort(collect(keys(network["bus"])); by=id -> parse(Int, id))
        values = get(bus_solution, bus_id, nothing)
        values === nothing && return nothing
        haskey(values, "vm") && haskey(values, "va") || return nothing
        vm = values["vm"]
        va = values["va"]
        vm isa Real && va isa Real && isfinite(vm) && isfinite(va) || return nothing
        push!(results, (bus_id=bus_id, vm=Float64(vm), va=Float64(va)))
    end

    return results
end

function acopf_generator_results(result, network)
    solution = get(result, "solution", nothing)
    generator_solution = solution === nothing ? nothing : get(solution, "gen", nothing)
    generator_solution === nothing && return nothing

    results = NamedTuple{(:generator_id, :bus_id, :pg, :qg),Tuple{String,String,Float64,Float64}}[]
    generator_ids = [
        generator_id for (generator_id, generator) in network["gen"]
        if generator["gen_status"] != 0
    ]
    sort!(generator_ids; by=id -> parse(Int, id))

    for generator_id in generator_ids
        values = get(generator_solution, generator_id, nothing)
        values === nothing && return nothing
        haskey(values, "pg") && haskey(values, "qg") || return nothing
        pg = values["pg"]
        qg = values["qg"]
        pg isa Real && qg isa Real && isfinite(pg) && isfinite(qg) || return nothing
        bus_id = string(network["gen"][generator_id]["gen_bus"])
        push!(results, (generator_id=generator_id, bus_id=bus_id, pg=Float64(pg), qg=Float64(qg)))
    end

    return results
end

function acopf_branch_results(result, network)
    solution = get(result, "solution", nothing)
    solution === nothing && return nothing

    PowerModels.update_data!(network, solution)
    branch_flows = PowerModels.calc_branch_flow_ac(network)["branch"]
    results = NamedTuple[]
    branch_ids = [
        branch_id for (branch_id, branch) in network["branch"]
        if branch["br_status"] != 0
    ]
    sort!(branch_ids; by=id -> parse(Int, id))

    for branch_id in branch_ids
        branch = network["branch"][branch_id]
        flow = get(branch_flows, branch_id, nothing)
        flow === nothing && return nothing
        all(haskey(flow, key) for key in ("pf", "qf", "pt", "qt")) || return nothing
        pf, qf, pt, qt = (flow[key] for key in ("pf", "qf", "pt", "qt"))
        all(value isa Real && isfinite(value) for value in (pf, qf, pt, qt)) || return nothing

        sf = hypot(pf, qf)
        st = hypot(pt, qt)
        smax = max(sf, st)
        rate_a = branch["rate_a"]
        rate_a isa Real && isfinite(rate_a) || return nothing
        loading_percent = rate_a > 0 ? 100 * smax / rate_a : ""
        push!(results, (
            branch_id=branch_id,
            from_bus=string(branch["f_bus"]),
            to_bus=string(branch["t_bus"]),
            pf=Float64(pf),
            qf=Float64(qf),
            pt=Float64(pt),
            qt=Float64(qt),
            sf=Float64(sf),
            st=Float64(st),
            smax=Float64(smax),
            rate_a=Float64(rate_a),
            loading_percent=loading_percent,
        ))
    end

    return results
end

function append_bus_results(path, append_output, header, outage_type, outage_id, results)
    open(path, append_output ? "a" : "w") do bus_io
        append_output || println(bus_io, join(csv_escape.(header), ","))
        for result in results
            row = (outage_type, outage_id, result.bus_id, result.vm, result.va)
            println(bus_io, join(csv_escape.(row), ","))
        end
        flush(bus_io)
    end
    return true
end

function append_generator_results(path, append_output, header, outage_type, outage_id, results)
    open(path, append_output ? "a" : "w") do generator_io
        append_output || println(generator_io, join(csv_escape.(header), ","))
        for result in results
            row = (outage_type, outage_id, result.generator_id, result.bus_id, result.pg, result.qg)
            println(generator_io, join(csv_escape.(row), ","))
        end
        flush(generator_io)
    end
    return true
end

function append_branch_results(path, append_output, header, outage_type, outage_id, results)
    open(path, append_output ? "a" : "w") do branch_io
        append_output || println(branch_io, join(csv_escape.(header), ","))
        for result in results
            row = (
                outage_type, outage_id, result.branch_id, result.from_bus, result.to_bus,
                result.pf, result.qf, result.pt, result.qt, result.sf, result.st,
                result.smax, result.rate_a, result.loading_percent,
            )
            println(branch_io, join(csv_escape.(row), ","))
        end
        flush(branch_io)
    end
    return true
end

network = PowerModels.parse_file(case_file)
outages = NamedTuple{(:type, :id),Tuple{String,String}}[]
if outage_type_filter in ("all", "branch")
    for (id, branch) in network["branch"]
        branch["br_status"] != 0 && push!(outages, (type="branch", id=id))
    end
end
if outage_type_filter in ("all", "generator")
    for (id, generator) in network["gen"]
        generator["gen_status"] != 0 && push!(outages, (type="generator", id=id))
    end
end
sort!(outages; by=outage -> (outage.type == "branch" ? 1 : 2, parse(Int, outage.id)))
if max_outages > 0
    resize!(outages, min(max_outages, length(outages)))
end
isempty(outages) && error("No in-service outages found for type $(outage_type_filter)")

header = (
    "outage_type",
    "outage_id",
    "pm_pf_runtime_seconds",
    "pm_acopf_runtime_seconds",
    "branch_id",
    "from_bus",
    "to_bus",
    "pf_termination_status",
    "pf_voltage_violation_count",
    "pf_voltage_violations",
    "pf_branch_overload_count",
    "pf_branch_overloads",
    "pf_error",
    "acopf_termination_status",
    "acopf_primal_status",
    "acopf_feasible",
    "acopf_objective",
    "acopf_voltage_violation_count",
    "acopf_branch_overload_count",
    "acopf_error",
)

expected_header = join(csv_escape.(header), ",")
bus_header = ("outage_type", "outage_id", "bus_id", "vm", "va")
expected_bus_header = join(csv_escape.(bus_header), ",")
generator_header = ("outage_type", "outage_id", "generator_id", "bus_id", "pg", "qg")
expected_generator_header = join(csv_escape.(generator_header), ",")
branch_header = (
    "outage_type", "outage_id", "branch_id", "from_bus", "to_bus",
    "pf", "qf", "pt", "qt", "sf", "st", "smax", "rate_a", "loading_percent",
)
expected_branch_header = join(csv_escape.(branch_header), ",")
append_output = isfile(output_path) && filesize(output_path) > 0
if append_output
    existing_header = open(output_path, "r") do log_io
        readline(log_io)
    end
    existing_header == expected_header || error("CSV header does not match expected N-1 result schema")
end
append_bus_output = Ref(isfile(bus_output_path) && filesize(bus_output_path) > 0)
if append_bus_output[]
    existing_bus_header = open(bus_output_path, "r") do bus_io
        readline(bus_io)
    end
    existing_bus_header == expected_bus_header || error("CSV header does not match expected AC-OPF bus result schema")
end
append_generator_output = Ref(isfile(generator_output_path) && filesize(generator_output_path) > 0)
if append_generator_output[]
    existing_generator_header = open(generator_output_path, "r") do generator_io
        readline(generator_io)
    end
    existing_generator_header == expected_generator_header ||
        error("CSV header does not match expected AC-OPF generator result schema")
end
append_branch_output = Ref(isfile(branch_output_path) && filesize(branch_output_path) > 0)
if append_branch_output[]
    existing_branch_header = open(branch_output_path, "r") do branch_io
        readline(branch_io)
    end
    existing_branch_header == expected_branch_header ||
        error("CSV header does not match expected AC-OPF branch result schema")
end

open(output_path, append_output ? "a" : "w") do log_io
    append_output || println(log_io, expected_header)
    println("Running N-1 AC PF and AC-OPF for ", length(outages), " ", outage_type_filter, " outages")
    println("CSV output: ", output_path)

    for (index, outage) in enumerate(outages)
        outage_id = outage.id
        component = outage.type == "branch" ? network["branch"][outage_id] : network["gen"][outage_id]
        contingency = deepcopy(network)
        if outage.type == "branch"
            contingency["branch"][outage_id]["br_status"] = 0
        else
            contingency["gen"][outage_id]["gen_status"] = 0
        end

        pf_network = deepcopy(contingency)
        pf_optimizer = make_optimizer(max_cpu_seconds)
        pf_result, pf_error, pf_runtime_seconds = solve_captured() do
            PowerModels.solve_ac_pf(pf_network, pf_optimizer)
        end

        pf_status = ""
        voltage_count = ""
        voltage_details = ""
        overload_count = ""
        overload_details = ""
        if pf_result !== nothing
            pf_status = string(get(pf_result, "termination_status", "UNKNOWN"))
            try
                voltage_count, voltage_details, overload_count, overload_details =
                    solution_violations!(pf_network, pf_result)
            catch exception
                exception isa InterruptException && rethrow()
                pf_error = sprint(showerror, exception)
            end
        end

        acopf_network = deepcopy(contingency)
        acopf_optimizer = make_optimizer(max_cpu_seconds)
        acopf_result, acopf_error, acopf_runtime_seconds = solve_captured() do
            PowerModels.solve_ac_opf(acopf_network, acopf_optimizer)
        end

        acopf_status = ""
        acopf_primal_status = ""
        acopf_feasible = false
        acopf_objective = ""
        acopf_voltage_count = ""
        acopf_overload_count = ""
        acopf_bus_values = nothing
        acopf_generator_values = nothing
        acopf_branch_values = nothing
        if acopf_result !== nothing
            acopf_status = string(get(acopf_result, "termination_status", "UNKNOWN"))
            acopf_primal_status = string(get(acopf_result, "primal_status", ""))
            acopf_objective = get(acopf_result, "objective", "")
            has_solution = haskey(acopf_result, "solution") && !isempty(acopf_result["solution"])
            acopf_feasible = has_solution && (
                acopf_primal_status == "FEASIBLE_POINT" ||
                acopf_status in ("OPTIMAL", "LOCALLY_SOLVED", "ALMOST_LOCALLY_SOLVED")
            )
            if acopf_feasible
                acopf_bus_values = acopf_bus_results(acopf_result, acopf_network)
                acopf_bus_values === nothing &&
                    (acopf_error = "Feasible AC-OPF result has incomplete or non-finite bus voltage values")
                acopf_generator_values = acopf_generator_results(acopf_result, acopf_network)
                if acopf_generator_values === nothing
                    generator_error = "Feasible AC-OPF result has incomplete or non-finite in-service generator values"
                    acopf_error = isempty(acopf_error) ? generator_error : acopf_error * "; " * generator_error
                end
                acopf_branch_values = acopf_branch_results(acopf_result, acopf_network)
                if acopf_branch_values === nothing
                    branch_error = "Feasible AC-OPF result has incomplete or non-finite surviving branch flow values"
                    acopf_error = isempty(acopf_error) ? branch_error : acopf_error * "; " * branch_error
                end
            end
            try
                acopf_voltage_count, _, acopf_overload_count, _ =
                    solution_violations!(acopf_network, acopf_result)
            catch exception
                exception isa InterruptException && rethrow()
                acopf_error = sprint(showerror, exception)
            end
        end

        if acopf_feasible && acopf_bus_values !== nothing
            append_bus_output[] = append_bus_results(
                bus_output_path,
                append_bus_output[],
                bus_header,
                outage.type,
                outage_id,
                acopf_bus_values,
            )
        end
        if acopf_feasible && acopf_generator_values !== nothing
            append_generator_output[] = append_generator_results(
                generator_output_path,
                append_generator_output[],
                generator_header,
                outage.type,
                outage_id,
                acopf_generator_values,
            )
        end
        if acopf_feasible && acopf_branch_values !== nothing
            append_branch_output[] = append_branch_results(
                branch_output_path,
                append_branch_output[],
                branch_header,
                outage.type,
                outage_id,
                acopf_branch_values,
            )
        end

        row = (
            outage.type,
            outage_id,
            pf_runtime_seconds,
            acopf_runtime_seconds,
            outage.type == "branch" ? outage_id : "",
            outage.type == "branch" ? component["f_bus"] : component["gen_bus"],
            outage.type == "branch" ? component["t_bus"] : "",
            pf_status,
            voltage_count,
            voltage_details,
            overload_count,
            overload_details,
            pf_error,
            acopf_status,
            acopf_primal_status,
            acopf_feasible,
            acopf_objective,
            acopf_voltage_count,
            acopf_overload_count,
            acopf_error,
        )
        println(log_io, join(csv_escape.(row), ","))
        flush(log_io)

        println("[", index, "/", length(outages), "] outage ", outage.type, " ", outage_id,
            ": PF=", isempty(pf_status) ? "ERROR" : pf_status,
            ", voltage violations=", isempty(string(voltage_count)) ? "n/a" : voltage_count,
            ", overloads=", isempty(string(overload_count)) ? "n/a" : overload_count,
            ", AC-OPF feasible=", acopf_feasible ? "yes" : "no",
            " (", isempty(acopf_status) ? "ERROR" : acopf_status, ")")
    end
end