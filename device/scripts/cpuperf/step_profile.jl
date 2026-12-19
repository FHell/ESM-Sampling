# CPU-path profile of the replica device driver (results/cpuperf; not committed).
# Usage: nice -n 19 taskset -c <cores> julia --project=device -t 4 results/cpuperf/step_profile.jl <config> [modes]
#   modes: comma list of "arrays" (device/src on plain Julia arrays) and "cpu" (Reactant CPU backend); default "cpu".
#   NSTEPS (default 8): replica steps (replica_device_step!), with the driver's host checkpoint (rebuild, download,
#   redraw, guards) every NSPC (default 4) steps; no reports, outputs or snapshots.
#   NSW (default 10): operation sweeps per timed call of the operation program afterwards (timed twice).
#   NCHAINS: override nchains.
using ESMSampling, ESMDevice, Reactant, Printf
const ML = ESMSampling
const D = ESMDevice
cfgpath = ARGS[1]
modes = split(length(ARGS) > 1 ? ARGS[2] : "cpu", ",")
nsw = parse(Int, get(ENV, "NSW", "10"))
nsteps = parse(Int, get(ENV, "NSTEPS", "8"))
spc = parse(Int, get(ENV, "NSPC", "4"))
println("host $(gethostname()), julia threads $(Threads.nthreads()), XLA_FLAGS=$(get(ENV, "XLA_FLAGS", ""))")
for mode in modes
    cfg = ML.load_config(cfgpath)
    cfg.device_backend = "cpu"
    cfg.checkpoint = ""
    haskey(ENV, "NCHAINS") && (cfg.nchains = parse(Int, ENV["NCHAINS"]))
    compile = mode != "arrays"
    t0 = time()
    RD = D.replica_device_setup(cfg; families=:all, compile=compile)
    @printf("[%s] setup %.1f s (with compile and %d init sweeps); compile: %s\n", mode, time() - t0, cfg.replica_init_sweeps,
            join((@sprintf("%s %.0f s", k, v) for (k, v) in RD.tc), ", "))
    flush(stdout)
    for k in keys(RD.tim); RD.tim[k] = 0.0; end
    tst = Float64[]
    for it in 1:nsteps
        ts = time()
        D.replica_device_step!(RD, it)
        if it % spc == 0                                   # the driver's host checkpoint
            th = time()
            RD.tim["rebuild"] += @elapsed D.replica_rebuild!(RD)
            RD.tim["download"] += @elapsed D.replica_download!(RD)
            tr, twr = D.replica_redraw!(RD)
            RD.tim["redraw"] += tr; RD.tim["redraw_wait"] += twr
            D.replica_take_npclip!(RD); D.replica_guards!(RD)
            RD.tim["host"] += time() - th
        end
        push!(tst, time() - ts)
        @printf("[%s] step %d: %.1f s, inner %s\n", mode, it, tst[end], join((R.inner for R in RD.sets), ","))
        flush(stdout)
    end
    @printf("[%s] per step (mean of %d; steps 2..: %.1f s): %s\n", mode, nsteps, sum(tst[2:end]) / max(1, nsteps - 1),
            join((@sprintf("%s %.3f", k, v / nsteps) for (k, v) in sort(collect(RD.tim)) if v > 0), ", "))
    dev = RD.dev
    for rep in 1:2                                         # the operation program alone: nsw sweeps per call
        t = @elapsed begin
            dev[:st], dev[:gc] = dev[:sw](dev[:st], dev[:gc], dev[:cp], dev[:sp], dev[:kk], dev[:tabs], dev[:num](nsw), dev[:drng])
            compile && (x = Array(dev[:gc]))
        end
        @printf("[%s] operation program: %d sweeps in %.2f s = %.3f s per sweep (%d rows, %s)\n", mode, nsw, t, t / nsw,
                size(dev[:gc], 1), dev[:sw] isa D.SweepPrograms ? "$(length(dev[:sw].groups)) programs" : "one program")
    end
    flush(stdout)
end
