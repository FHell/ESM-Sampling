# Where a device run's compile time goes (docs/system/roadmap.md §5, "Compile caching").
# Runs the device driver twice in one process on short copies of configurations (14 steps, a host
# checkpoint every 2, no initial operation sweeps: none of these changes a program) and splits every
# device program's compile (each `ftcompile`) into tracing (the Julia side: inference and native
# code of the traced methods, and the trace itself), MLIR passes and XLA
# (`Reactant.Profiler.profile_compile_timings`). The first run pays the Julia compile of the tracing
# code; the second has it warm, so (tracing₁ − tracing₂) is the most a package-image workload can
# save per program and MLIR + XLA is what it cannot. With a second configuration of other shapes
# (other chains or replicas: other C in `Val((C, B, 3))`), run 2 shows how much of the Julia
# compile a workload at one shape serves for another. The host side (data, model, start, CPU
# library) is the run's wall time minus its compiles, first against second run.
#   nice -n 19 julia --project=device -t 4 device/scripts/compile_split.jl campaigns/H5/rep40_c4_m8.toml [cpu|gpu [second.toml]]
# FLOAT=32: the Float32 build. Output: a table per run on stdout; nothing else is written except the
# two short runs' outputs under results/compile_split/ (removed before each run).
const T0 = time()
using ESMSampling, ESMDevice, Reactant
const TUSING = time() - T0
stamp(s) = (println("[$(round(Int, time() - T0)) s] ", s); flush(stdout))
stamp("using ESMSampling, ESMDevice, Reactant: $(round(TUSING; digits=1)) s")

const REC = NamedTuple[]
"The outermost `compile <fn>` trace event's name (the compiled function), or \"?\"."
function compile_name(tm)
    find(n) = startswith(n.name, "compile ") ? n.name[9:end] : foldl((a, c) -> a === nothing ? find(c) : a, n.children; init=nothing)
    for lines in values(tm.traces), roots in values(lines), r in roots
        s = find(r)
        s === nothing || return s
    end
    return "?"
end
function timed(f)
    local c, tm
    w = @elapsed (c, tm) = Reactant.Profiler.profile_compile_timings(f)
    push!(REC, (; name=compile_name(tm), wall=w, total=tm.total_compile_time_μs / 1e6, trace=tm.tracing_time_μs / 1e6,
                mlir=tm.mlir_time_μs / 1e6, xla=tm.xla_time_μs / 1e6))
    x = REC[end]
    stamp("compiled $(x.name): wall $(round(w; digits=1)) s, total $(round(x.total; digits=1)), trace $(round(x.trace; digits=1)), " *
          "mlir $(round(x.mlir; digits=1)), xla $(round(x.xla; digits=1)) s")
    return c
end
@eval ESMDevice ftcompile(f) = Main.timed(f)
@eval ESMDevice.F32 ftcompile(f) = Main.timed(() -> Reactant.with_config(f; dot_general_precision=Reactant.PrecisionConfig.HIGHEST))

D = get(ENV, "FLOAT", "64") == "32" ? ESMDevice.F32 : ESMDevice
backend = length(ARGS) >= 2 ? ARGS[2] : "cpu"
paths = (ARGS[1], length(ARGS) >= 3 ? ARGS[3] : ARGS[1])
names = map(p -> splitext(basename(p))[1], paths)
mkpath("results/compile_split")

function short_run(k)
    cfg = ESMSampling.load_config(paths[k])
    cfg.device_backend = backend
    cfg.device_sweeps = 2                 # host checkpoints every 2 steps
    cfg.mlda_warmup = 2
    cfg.nsamples = 12                     # 6 production checkpoints: enough for the chains report
    cfg.replica_init_sweeps = 0
    cfg.checkpoint = ""
    cfg.out = "results/compile_split/$(names[k])_$(backend)_run$k.h5"
    rm(cfg.out; force=true)
    n0 = length(REC)
    t = time()
    ok = try
        D.run_device(cfg).exitcode == 0
    catch e
        stamp(first("run $k failed after its compiles: $(sprint(showerror, e))", 400))
        false
    end
    return (; wall=time() - t, recs=REC[n0+1:end], ok)
end

function report(k, r)
    f(x) = lpad(string(round(x; digits=1)), 8)
    println("\nrun $k ($(names[k]), backend $backend, FLOAT=$(get(ENV, "FLOAT", "64"))): wall $(round(r.wall; digits=1)) s, ",
            "$(length(r.recs)) compiles", r.ok ? "" : " (the run failed)")
    println(rpad("program", 40), "    wall   total   trace    mlir     xla")
    for x in r.recs
        println(rpad(first(x.name, 40), 40), f(x.wall), f(x.total), f(x.trace), f(x.mlir), f(x.xla))
    end
    s(sym) = sum(getfield(x, sym) for x in r.recs; init=0.0)
    println(rpad("sum", 40), f(s(:wall)), f(s(:total)), f(s(:trace)), f(s(:mlir)), f(s(:xla)))
    println(rpad("host (run wall − compile walls)", 40), f(r.wall - s(:wall)))
    flush(stdout)
end

stamp("$(names[1]) on $backend: run 1")
r1 = short_run(1)
report(1, r1)
stamp("$(names[2]) on $backend: run 2")
r2 = short_run(2)
report(2, r2)
s(r, sym) = sum(getfield(x, sym) for x in r.recs; init=0.0)
println("\nsummary ($(join(unique(names), " then ")), $backend): using $(round(TUSING; digits=1)) s; ",
        "tracing run 1 $(round(s(r1, :trace); digits=1)) s, run 2 $(round(s(r2, :trace); digits=1)) s; ",
        "MLIR + XLA run 1 $(round(s(r1, :mlir) + s(r1, :xla); digits=1)) s, run 2 $(round(s(r2, :mlir) + s(r2, :xla); digits=1)) s; ",
        "host run 1 $(round(r1.wall - s(r1, :wall); digits=1)) s, run 2 $(round(r2.wall - s(r2, :wall); digits=1)) s")
