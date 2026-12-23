# Campaign H32: the start state of one size, the last snapshot of H31's finished FG run (campaigns/H32/campaign.toml). Copies it to
# $ESM_PROJ/campaigns/H32/data/start_n<N>.h5 and writes start_n<N>.txt beside it: source, sweep, run status, SHA-256, and
# whether op, gas and dump (and the contrasts) are level over the last quarter of the run or still cooling.
#
#   nice -n 19 julia --project=device -t 1 device/scripts/h32_start.jl N [RUNDIR] [--unfinished] [--dir=DIR]
#
# RUNDIR: default the FG run of H31 of that size. A run that has not finished is refused without --unfinished (smoke tests).
# An existing start file is not overwritten (the runs of a size must share one state).
using ESMSampling, Statistics, Printf, TOML
const ML = ESMSampling

const H31 = joinpath(get(ENV, "ESM_SCRATCH", "/p/tmp/hellmann/esm"), "runs", "H31")
const FGRUN = Dict(40 => "H31-n40_t24-4134014_2", 76 => "H31-n76_t24-4134016_6", 256 => "H31-n256_t24-4134018_10")
const COST = ("op", "gas_TWh", "dump_TWh")              # "level" or "still cooling"
const OBS = (COST..., "exph", "Khyd", "Kphs")

"""
Trend of the 4-chain mean and of each chain over the last quarter: the change from the fitted line over that quarter, and
the difference of the means of its second and first half, both in units of the standard deviation about the line.
"""
function settle(lines)
    cols = split(lines[1], ",")
    rows = [parse.(Float64, split(l, ",")) for l in lines[2:end]]
    C = Int(maximum(r[2] for r in rows)); S = Int(maximum(r[1] for r in rows)) + 1
    out = Tuple{String,Float64,Float64,Float64,Float64}[]
    for o in OBS
        j = findfirst(==(o), cols); X = zeros(C, S)
        foreach(r -> X[Int(r[2]), Int(r[1])+1] = r[j], rows)
        q = max(1, S - S ÷ 4):S
        t = collect(q) .- mean(q)
        stat(y) = (b = sum(t .* (y .- mean(y))) / sum(abs2, t); sd = std(y .- mean(y) .- b .* t);
                   (b * length(q) / sd, (mean(y[end÷2+1:end]) - mean(y[1:end÷2])) / sd, sd))
        m = stat(vec(mean(X[:, q]; dims=1)))
        worst = maximum(abs(stat(X[c, q])[1]) for c in 1:C)
        push!(out, (o, mean(@view X[:, q]), m[1], m[2], worst))
    end
    return out, S - 1
end

function main(args)
    unfinished = "--unfinished" in args
    dir = joinpath(get(ENV, "ESM_PROJ", "/p/projects/coen/esm"), "campaigns", "H32", "data")
    for a in args
        startswith(a, "--dir=") && (dir = a[7:end])
    end
    args = filter(a -> !startswith(a, "--"), args)
    1 <= length(args) <= 2 || error("usage: h32_start.jl N [RUNDIR] [--unfinished] [--dir=DIR]")
    N = parse(Int, args[1])
    run = length(args) == 2 ? args[2] : joinpath(H31, FGRUN[N])
    meta = TOML.parsefile(joinpath(run, "ladder.txt"))
    meta["N"] == N && meta["arm"] == "FG" || error("$run is arm $(meta["arm"]) at N = $(meta["N"])")
    # the status of the last attempt
    status = "running"
    for l in eachline(joinpath(run, "run.toml"))
        l == "[[attempt]]" && (status = "running")
        m = match(r"^status = \"(.*)\"", l); m === nothing || (status = m[1])
    end
    status == "finished" || unfinished || error("$run: status $status, not finished (--unfinished only for smoke tests)")
    mkpath(dir)
    target = joinpath(dir, "start_n$N.h5")
    isfile(target) && error("$target exists; remove it by hand if no run has used it")
    tmp = target * ".tmp"
    cp(joinpath(run, "snapshot.h5"), tmp; force=true)        # the snapshot is written atomically
    sweep = ML.HDF5.h5open(f -> read(f["counters/sweeps"]), tmp, "r")
    lines = readlines(joinpath(run, "history.csv"))
    tab, last = settle(lines[[1; findall(l -> l != lines[1] && parse(Int, l[1:findfirst(',', l)-1]) <= sweep, lines)]])
    mv(tmp, target)
    io = IOBuffer()
    println(io, "start state of H32, N = $N\nsource = $run\nstatus = $status\nsweep = $sweep\nsha256 = ", first(split(read(`sha256sum $target`, String))))
    println(io, "\nsettling over the last quarter (sweeps $(last - last ÷ 4)…$last): trend = change along the fitted line, halves = second minus")
    println(io, "first half, both of the 4-chain mean in units of its sd about the line; worst chain: |trend| of the worst chain")
    @printf(io, "%-9s %14s %8s %8s %12s\n", "obs", "mean", "trend", "halves", "worst chain")
    for (o, m, tr, hv, w) in tab
        @printf(io, "%-9s %14.6g %8.2f %8.2f %12.2f\n", o, m, tr, hv, w)
    end
    println(io)
    for (o, _, tr, _, _) in tab
        verdict = abs(tr) <= 1 ? "level" : o in COST ? "still cooling" : "drifting"
        @printf(io, "%s: %s (drift over the last quarter %.2f sd)\n", o, verdict, tr)
    end
    text = String(take!(io))
    write(joinpath(dir, "start_n$N.txt"), text)
    print(text)
end

main(ARGS)
