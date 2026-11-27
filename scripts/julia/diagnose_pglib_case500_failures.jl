"""
Follow up on PowerModels N-1 AC-OPF failures in pglib_opf_case500_n1_results.csv.

For locally infeasible outages, retry AC-OPF after removing thermal limits, then
also relaxing voltage bounds if necessary. For the four original timeouts, retry
with a longer CPU limit. For OTHER_ERROR cases, rerun with a longer limit and
capture the returned solver diagnostics / Julia exception. Results are written
to a compact CSV for merging with the baseline diagnostics.

Run from the repository root:
  julia --project=scripts/julia scripts/julia/diagnose_pglib_case500_failures.jl

Environment variables:
  PGLIB_FAILURE_INPUT (baseline CSV; defaults to pglib_opf_case500_n1_results.csv)
  PGLIB_FAILURE_OUTPUT (diagnostic CSV; defaults to pglib_case500_failure_reruns.csv)
  PGLIB_FAILURE_LONG_LIMIT (timeout/error retry CPU seconds; default 300)
  PGLIB_FAILURE_RELAX_LIMIT (relaxed-limit diagnostic CPU seconds; default 45)
  PGLIB_FAILURE_IDS (optional comma-separated outage IDs, or LOCALLY_INFEASIBLE/TIME_LIMIT/OTHER_ERROR)
  PGLIB_FAILURE_IPOPT_PRINT_LEVEL (Ipopt diagnostic verbosity; default 0)
"""

using Ipopt
using PowerModels

const ROOT = dirname(dirname(@__DIR__))
const CASE_FILE = joinpath(ROOT, "data", "inputs", "pglib_opf_case500_goc.m")
const INPUT_FILE = get(ENV, "PGLIB_FAILURE_INPUT", joinpath(ROOT, "results", "benchmark", "pglib_opf_case500_n1_results.csv"))
const OUTPUT_FILE = get(ENV, "PGLIB_FAILURE_OUTPUT", joinpath(ROOT, "results", "failure-diagnostics", "pglib_case500_failure_reruns.csv"))
const LONG_LIMIT = parse(Float64, get(ENV, "PGLIB_FAILURE_LONG_LIMIT", "300"))
const RELAX_LIMIT = parse(Float64, get(ENV, "PGLIB_FAILURE_RELAX_LIMIT", "45"))
const IPOPT_PRINT_LEVEL = parse(Int, get(ENV, "PGLIB_FAILURE_IPOPT_PRINT_LEVEL", "0"))

if isdefined(PowerModels, :Memento)
    memento = getproperty(PowerModels, :Memento)
    memento.setlevel!(memento.getlogger(PowerModels), "error")
end

csv_escape(value) = "\"" * replace(string(value), "\"" => "\"\"") * "\""

function make_optimizer(limit)
    PowerModels.optimizer_with_attributes(Ipopt.Optimizer,
        "print_level" => IPOPT_PRINT_LEVEL, "max_cpu_time" => limit)
end

function solve_captured(network, limit)
    started = time_ns()
    try
        result = PowerModels.solve_ac_opf(network, make_optimizer(limit))
        return result, "", (time_ns() - started) / 1e9
    catch exception
        exception isa InterruptException && rethrow()
        msg = sprint(showerror, exception)
        trace = sprint(show, catch_backtrace())
        return nothing, msg * " | stack=" * trace, (time_ns() - started) / 1e9
    end
end

function status_fields(result, exception_text)
    result === nothing && return ("EXCEPTION", "", false, "", exception_text)
    termination = string(get(result, "termination_status", "UNKNOWN"))
    primal = string(get(result, "primal_status", ""))
    feasible = (primal == "FEASIBLE_POINT" || termination in
        ("OPTIMAL", "LOCALLY_SOLVED", "ALMOST_LOCALLY_SOLVED")) &&
        haskey(result, "solution") && !isempty(result["solution"])
    raw_text = replace(sprint(show, result), r"\s+" => " ")
    length(raw_text) > 1500 && (raw_text = raw_text[1:1500])
    return termination, primal, feasible, raw_text, exception_text
end

function connected_component_diagnostics(network)
    buses = Set(keys(network["bus"]))
    adjacency = Dict(bus => String[] for bus in buses)
    for branch in values(network["branch"])
        branch["br_status"] == 0 && continue
        f, t = string(branch["f_bus"]), string(branch["t_bus"])
        push!(adjacency[f], t); push!(adjacency[t], f)
    end
    gen_buses = Set(string(gen["gen_bus"]) for gen in values(network["gen"]) if gen["gen_status"] != 0)
    load_by_bus = Dict(bus => 0.0 for bus in buses)
    for load in values(network["load"])
        load["status"] == 0 && continue
        bus = string(load["load_bus"])
        load_by_bus[bus] = get(load_by_bus, bus, 0.0) + max(0.0, Float64(get(load, "pd", 0.0)))
    end
    unseen = Set(buses)
    components = 0
    load_without_gen_mw = 0.0
    disconnected_load_components = 0
    while !isempty(unseen)
        components += 1
        root = pop!(unseen)
        stack = [root]
        comp = Set([root])
        while !isempty(stack)
            current = pop!(stack)
            for neighbor in adjacency[current]
                if neighbor in unseen
                    delete!(unseen, neighbor)
                    push!(comp, neighbor)
                    push!(stack, neighbor)
                end
            end
        end
        comp_load = sum(get(load_by_bus, bus, 0.0) for bus in comp)
        has_gen = any(bus in gen_buses for bus in comp)
        if comp_load > 1e-6 && !has_gen
            disconnected_load_components += 1
            load_without_gen_mw += comp_load
        end
    end
    # Parsed PowerModels demand is per unit; convert to actual MW here.
    return components, disconnected_load_components, load_without_gen_mw * network["baseMVA"]
end

function parse_csv_line(line)
    fields = String[]
    field = IOBuffer()
    quoted = false
    chars = collect(line)
    i = 1
    while i <= length(chars)
        c = chars[i]
        if c == '"'
            if quoted && i < length(chars) && chars[i + 1] == '"'
                print(field, '"'); i += 1
            else
                quoted = !quoted
            end
        elseif c == ',' && !quoted
            push!(fields, String(take!(field)))
        else
            print(field, c)
        end
        i += 1
    end
    push!(fields, String(take!(field)))
    return fields
end

function read_failed_rows(path)
    lines = readlines(path)
    header = parse_csv_line(lines[1])
    col(name) = findfirst(==(name), header)
    id_col, status_col, type_col = col("outage_id"), col("acopf_termination_status"), col("outage_type")
    (id_col === nothing || status_col === nothing || type_col === nothing) && error("Unexpected baseline CSV header")
    selected = Dict{String,String}()
    for line in lines[2:end]
        fields = parse_csv_line(line)
        length(fields) < max(id_col, status_col, type_col) && continue
        fields[type_col] == "branch" || continue
        id, status = fields[id_col], fields[status_col]
        status in ("LOCALLY_INFEASIBLE", "TIME_LIMIT", "OTHER_ERROR") && (selected[id] = status)
    end
    return selected
end

function completed_ids(path)
    isfile(path) || return Set{String}()
    lines = readlines(path)
    length(lines) <= 1 && return Set{String}()
    return Set(parse_csv_line(line)[1] for line in lines[2:end] if !isempty(line))
end

failed = read_failed_rows(INPUT_FILE)
    requested_ids = Set(filter(!isempty, split(get(ENV, "PGLIB_FAILURE_IDS", ""), ',')))
if !isempty(requested_ids)
    if length(requested_ids) == 1 && first(requested_ids) in ("LOCALLY_INFEASIBLE", "TIME_LIMIT", "OTHER_ERROR")
        selected_status = first(requested_ids)
        filter!(pair -> pair.second == selected_status, failed)
    else
        filter!(pair -> pair.first in requested_ids, failed)
    end
end
network = PowerModels.parse_file(CASE_FILE)
header = ("outage_id", "original_status", "components_after_outage",
    "load_islands_without_generation", "load_mw_without_generation",
    "retry_kind", "retry_limit_seconds", "retry_termination_status",
    "retry_primal_status", "retry_feasible", "retry_runtime_seconds",
    "retry_solver_summary", "retry_exception", "relaxed_thermal_status",
    "relaxed_thermal_feasible", "relaxed_thermal_runtime_seconds",
    "relaxed_thermal_voltage_status", "relaxed_thermal_voltage_feasible",
    "relaxed_thermal_voltage_runtime_seconds", "relaxed_generator_status",
    "relaxed_generator_feasible", "relaxed_generator_runtime_seconds")

done = completed_ids(OUTPUT_FILE)
append = !isempty(done)
open(OUTPUT_FILE, append ? "a" : "w") do io
    append || println(io, join(csv_escape.(header), ","))
    ids = sort(collect(keys(failed)); by=id -> parse(Int, id))
    println("Investigating ", length(ids), " branch outages; already complete: ", length(done), "; output: ", OUTPUT_FILE)
    for (index, id) in enumerate(ids)
        id in done && continue
        original_status = failed[id]
        outage_network = deepcopy(network)
        haskey(outage_network["branch"], id) || error("Unknown branch id $id")
        outage_network["branch"][id]["br_status"] = 0
        components, load_islands, stranded_mw = connected_component_diagnostics(outage_network)

        retry_kind = original_status == "LOCALLY_INFEASIBLE" ? "relaxed_limits" : "longer_retry"
        retry_limit = original_status == "LOCALLY_INFEASIBLE" ? RELAX_LIMIT : LONG_LIMIT
        retry_network = deepcopy(outage_network)
        if original_status == "LOCALLY_INFEASIBLE"
            # First test whether the outage becomes feasible when thermal ratings
            # are removed. Preserve bus-voltage bounds for this controlled check.
            for branch in values(retry_network["branch"])
                branch["br_status"] == 0 || (branch["rate_a"] = max(Float64(branch["rate_a"]), 1.0e5))
            end
        end
        result, exception_text, runtime = solve_captured(retry_network, retry_limit)
        status, primal, feasible, raw, exception_text = status_fields(result, exception_text)

        thermal_status, thermal_feasible, thermal_runtime = status, feasible, runtime
        voltage_status, voltage_feasible, voltage_runtime = "NOT_RUN", false, 0.0
        generator_status, generator_feasible, generator_runtime = "NOT_RUN", false, 0.0
        if original_status == "LOCALLY_INFEASIBLE" && !feasible
            # If thermal relaxation alone is insufficient, widen voltage bounds
            # too. Feasibility here means the two classes of operating bounds
            # together explain the failed constrained solve; it is a diagnostic,
            # not a proof of global infeasibility.
            relaxed = deepcopy(outage_network)
            for branch in values(relaxed["branch"])
                branch["br_status"] == 0 || (branch["rate_a"] = max(Float64(branch["rate_a"]), 1.0e5))
            end
            for bus in values(relaxed["bus"])
                bus["bus_type"] == 4 && continue
                bus["vmin"] = min(Float64(bus["vmin"]), 0.5)
                bus["vmax"] = max(Float64(bus["vmax"]), 1.5)
            end
            relaxed_result, relaxed_error, voltage_runtime = solve_captured(relaxed, RELAX_LIMIT)
            voltage_status, voltage_primal, voltage_feasible, voltage_raw, voltage_error =
                status_fields(relaxed_result, relaxed_error)
        end
        if original_status == "LOCALLY_INFEASIBLE" && !thermal_feasible && !voltage_feasible
            # A final diagnostic tier widens generator active/reactive bounds as
            # well, while keeping the already-relaxed branch and voltage limits.
            # A feasible result here implicates generation capability bounds.
            gen_relaxed = deepcopy(outage_network)
            for branch in values(gen_relaxed["branch"])
                branch["br_status"] == 0 || (branch["rate_a"] = max(Float64(branch["rate_a"]), 1.0e5))
            end
            for bus in values(gen_relaxed["bus"])
                bus["bus_type"] == 4 && continue
                bus["vmin"] = min(Float64(bus["vmin"]), 0.5)
                bus["vmax"] = max(Float64(bus["vmax"]), 1.5)
            end
            for gen in values(gen_relaxed["gen"])
                gen["gen_status"] == 0 && continue
                gen["pmin"] = -1.0e5; gen["pmax"] = 1.0e5
                gen["qmin"] = -1.0e5; gen["qmax"] = 1.0e5
            end
            gen_result, gen_error, generator_runtime = solve_captured(gen_relaxed, RELAX_LIMIT)
            generator_status, generator_primal, generator_feasible, generator_raw, generator_error =
                status_fields(gen_result, gen_error)
        end

        retry_summary = original_status == "LOCALLY_INFEASIBLE" ?
            "Thermal-limit relaxation: $(thermal_status), feasible=$(thermal_feasible); $(raw)" :
            "Longer retry: $(status), primal=$(primal); $(raw)"
        retry_error = exception_text
        original_status == "LOCALLY_INFEASIBLE" && !thermal_feasible &&
            (retry_error = "Thermal relaxed result: " * exception_text)
        row = (id, original_status, components, load_islands, round(stranded_mw; digits=3),
            retry_kind, retry_limit, status, primal, feasible, round(runtime; digits=3),
            retry_summary, retry_error, thermal_status, thermal_feasible,
            round(thermal_runtime; digits=3), voltage_status, voltage_feasible,
            round(voltage_runtime; digits=3), generator_status, generator_feasible,
            round(generator_runtime; digits=3))
        println(io, join(csv_escape.(row), ",")); flush(io)
        println("[", index, "/", length(ids), "] branch ", id, " original=", original_status,
            " components=", components, " stranded_load_mw=", round(stranded_mw; digits=1),
            " retry=", status, " feasible=", feasible,
            original_status == "LOCALLY_INFEASIBLE" && !feasible ? " relaxed_voltage=" * voltage_status : "")
    end
end
