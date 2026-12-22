# The memory of the planted start on replica runs with planted starts (`replica_start_from`; campaigns H28,
# H30): the pooled estimator of start_memory_lib.jl (its header: definitions; docs/system/data.md §8).
#
#   julia --project=. scripts/replicas/start_memory.jl [--key <contrast>] [--horizon <steps>] [--ref <steps>]
#         [--base <baseline out dir> --ratio <F_log>,<F_prop>] <out dir> <run dir> [<run dir> ...]
#
# All run dirs (out.h5 and config.toml; run from the repository root, ESM_PROJ set) are pooled: one rung. A
# chain's source is its `replica_start_from` entry in the run's config.toml (snapshot path and chain index; the
# group names are not used), its planted value the node capacities of that snapshot chain
# (`read_snapshot_capacities`, which checks them against this run's basis). Sets of coefficients (net and
# country-level Haar coefficients of the k fields, criterion_lib.jl `field_bases`): `solar` (primary),
# `solar-key` (solar without `--key`), `onwind`, `all` (every carrier). `--horizon` (default: the last record
# common to the runs) truncates, `--ref` (default 100; 0: from the planted state) sets the reference window.
# With `--base` (the out dir of this script for the baseline, same reference) and `--ratio` (the logarithmic
# and the proportional ratio of the relaxation times), the verdict per set, in steps and in per-chain sweeps
# (`stretch_test`; in sweeps the step ratio is F times the baseline's sweeps per step over the rung's).
# Outputs in <out dir>: start_memory.toml (per set: coefficients, Ā, se, df, τ with its 95 % interval in steps,
# per-chain and program sweeps, the reference memory A0, the late memory, alternative estimators (among them
# τ from the planted state, `ref` = 0), verdicts), start_memory.csv (A(t)
# and se per set and record) and start_memory_terms.csv (per set and chain its source and the terms z_c(t):
# what `--base` reads).
using Statistics, Printf, Random
import ESMSampling
const ML = ESMSampling
const H5 = ML.HDF5
include(joinpath(@__DIR__, "criterion_lib.jl"))       # field_bases
include(joinpath(@__DIR__, "start_memory_lib.jl"))

function read_memory_run(dir)
    cfg = ML.load_config(joinpath(dir, "config.toml"))
    isempty(cfg.replica_start_from) && error("start_memory: $dir has no planted starts (replica_start_from)")
    H5.h5open(joinpath(dir, "out.h5"), "r") do f
        spc = haskey(f, "replicas/record_every") ? Int(read(f["replicas/record_every"])) : 1
        nch = length(filter(k -> tryparse(Int, k) !== nothing, keys(f["replicas"])))
        ch = map(1:nch) do c
            sp = ML.parse_start_spec(cfg.replica_start_from[mod1(c, length(cfg.replica_start_from))])
            (; source=(sp.path, sp.chain), knodes=read(f["replicas/$c/knodes"]), inner=vec(read(f["replicas/$c/inner"])),
             rsw=haskey(f, "replicas/$c/row_sweeps") ? vec(read(f["replicas/$c/row_sweeps"])) : nothing)
        end
        (; cfg, spc, ch, carriers=String.(read(f["replicas/carriers"])), name=basename(normpath(dir)))
    end
end

"""
The pooled data of the runs: per chain the source index, per source the planted node capacities, the
contrasts (names, projection rows) of the problem.
"""
function assemble(runs)
    cfg = runs[1].cfg
    P = first(ML.setup(cfg; rng=MersenneTwister(cfg.seed)))
    L = ML.nlevels(P) - 1
    all(r -> r.spc == runs[1].spc && r.cfg.data == cfg.data && r.cfg.levels == cfg.levels, runs) ||
        error("start_memory: the runs differ in data, levels or record spacing (one rung per call)")
    chs = reduce(vcat, [r.ch for r in runs])
    sources = unique(c.source for c in chs)
    cache = Dict{String,Any}()
    k0 = map(sources) do (path, chain)
        src = get!(() -> ML.read_snapshot_capacities(path, cfg, P), cache, path)
        reduce(vcat, ML.knodes(P, L, src.k[chain]))
    end
    E = P.E
    sups = [collect(sp.B.support) for sp in E.kspecs]
    off = vcat(0, cumsum(length.(sups)))
    bases = field_bases(E.parts, sups, ML.transfer_edges(E.sys))
    carriers = runs[1].carriers
    names, carrier, rows = String[], String[], Vector{Vector{Float64}}()
    for (f, B) in enumerate(bases), j in eachindex(B.labels)
        (B.labels[j] == "net" || startswith(B.labels[j], "c")) || continue
        u = zeros(off[end]); u[off[f]+1:off[f+1]] .= B.U[:, j]
        push!(names, "$(carriers[f]) $(B.labels[j])#$j"); push!(carrier, carriers[f]); push!(rows, u)
    end
    U = permutedims(reduce(hcat, rows))
    src = [findfirst(==(c.source), sources) for c in chs]
    return (; X=[U * c.knodes for c in chs], a0=U * reduce(hcat, k0), src, sources, names, carrier, chs)
end

"The coefficient sets: name => indices (`solar-key` only with a key contrast)."
function coefficient_sets(names, carrier, key)
    sets = ["solar" => findall(==("solar"), carrier)]
    if !isempty(key)
        i = findfirst(==(key), names)
        i === nothing && error("start_memory: --key \"$key\" is not a coefficient; e.g. $(join(names[1:min(5, end)], ", "))")
        push!(sets, "solar-key" => filter(!=(i), sets[1][2]))
    end
    return vcat(sets, "onwind" => findall(==("onwind"), carrier), "all" => collect(eachindex(names)))
end

"""
Sweeps per step over the records up to `n`: per chain (the mean of the chains' `inner`) and as the program ran
them (`row_sweeps`, the mean over runs; `inner`'s where not recorded).
"""
function sweeps(runs, n)
    chain = mean(mean(c.inner[1:n]) for r in runs for c in r.ch)
    program = mean(begin
                       c = r.ch[1]
                       c.rsw !== nothing && length(c.rsw) >= n ? sum(c.rsw[1:n]) / (n * r.spc) : mean(mean(x.inner[1:n]) for x in r.ch)
                   end for r in runs)
    return chain, program
end

toml_num(v) = v isa AbstractString ? "\"$v\"" : v isa AbstractVector ? "[" * join((toml_num(x) for x in v), ", ") * "]" :
              v isa AbstractFloat ? (isnan(v) ? "nan" : isinf(v) ? (v > 0 ? "inf" : "-inf") : @sprintf("%.10g", v)) : string(v)

"The chains' terms of a set as `start_memory_terms.csv` holds them: (; z, src, t)."
function read_terms(dir, set)
    lines = readlines(joinpath(dir, "start_memory_terms.csv"))
    t = parse.(Float64, split(lines[1], ",")[4:end])
    rows = [split(l, ",") for l in lines[2:end] if startswith(l, set * ",")]
    isempty(rows) && return nothing
    src = [parse(Int, r[3]) for r in rows]
    z = permutedims(reduce(hcat, [parse.(Float64, r[4:end]) for r in rows]))
    return (; z, src, t)
end

function main(args)
    key = ""; horizon = nothing; base = ""; ratio = nothing; ref = 100
    rest = String[]
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--key"; key = args[i+1]; i += 1
        elseif a == "--horizon"; horizon = parse(Int, args[i+1]); i += 1
        elseif a == "--ref"; ref = parse(Int, args[i+1]); i += 1
        elseif a == "--base"; base = args[i+1]; i += 1
        elseif a == "--ratio"; ratio = parse.(Float64, split(args[i+1], ",")); i += 1
        elseif startswith(a, "--"); error("start_memory: unknown option $a")
        else push!(rest, a)
        end
        i += 1
    end
    length(rest) >= 2 || error("usage: start_memory.jl [--key <contrast>] [--horizon <steps>] [--ref <steps>] [--base <out dir> --ratio F_log,F_prop] <out dir> <run dir> ...")
    (base == "") == (ratio === nothing) || error("start_memory: --base and --ratio go together")
    outdir = rest[1]; runs = [read_memory_run(d) for d in rest[2:end]]
    D = assemble(runs)
    spc = runs[1].spc
    nrec = minimum(size(x, 2) for x in D.X)
    T = horizon === nothing ? spc * nrec : horizon
    n = T ÷ spc
    (n * spc == T && n <= nrec) || error("start_memory: --horizon $T is not a record of every run (up to $(spc * nrec))")
    t = collect(Float64, spc .* (1:n))
    sc, sp = sweeps(runs, n)
    X = [x[:, 1:n] for x in D.X]
    scale = late_scale(X)
    Bm = base == "" ? nothing : ML.TOML.parsefile(joinpath(base, "start_memory.toml"))
    terms = IOBuffer()
    println(terms, "set,chain,source,", join(Int.(t), ","))
    nw = runs[1].cfg.mlda_warmup
    mkpath(outdir)
    io = IOBuffer()
    println(io, "runs = ", toml_num([r.name for r in runs]))
    println(io, "chains = $(length(X))\nsources = $(length(D.sources))\nchains_per_source = ", toml_num([count(==(s), D.src) for s in eachindex(D.sources)]))
    println(io, "horizon_steps = $T\nref_steps = $ref\nrecord_every = $spc\nkey = \"$key\"")
    println(io, "chain_sweeps_per_step = ", toml_num(sc), "\nprogram_sweeps_per_step = ", toml_num(sp))
    cols, series = ["step"], Vector{Vector{Float64}}()
    @printf("#### start memory: %d chains, %d sources, horizon %d steps, sweeps/step %.3f per chain, %.3f program\n",
            length(X), length(D.sources), T, sc, sp)
    for (set, idx) in coefficient_sets(D.names, D.carrier, key)
        z = chain_terms([x[idx, :] for x in X], D.src, D.a0[idx, :], scale[idx])
        for c in axes(z, 1)
            println(terms, set, ",", c, ",", D.src[c], ",", join((@sprintf("%.10g", v) for v in z[c, :]), ","))
        end
        s = memory_stats(z, D.src, t; T, ref)
        p0 = memory_stats(z, D.src, t; T, ref=0)                     # from the planted state
        A = s.A
        r = referenced(A, t, T; ref)
        prod = findall(>(nw), t)
        e1 = tau_exp1(r.B, r.tt)
        ef = length(prod) >= 6 ? tau_expfree(A[prod], t[prod]) : NaN
        println(io, "\n[\"$set\"]")
        for (k, v) in ("coefficients" => length(idx), "mean_memory" => s.Ā, "se" => s.se, "df" => s.df, "horizon" => s.T,
                       "reference_memory" => s.A0, "tau_steps" => s.τ, "tau_steps_95" => [s.τlo, s.τhi],
                       "tau_chain_sweeps" => s.τ * sc, "tau_chain_sweeps_95" => [s.τlo * sc, s.τhi * sc],
                       "tau_program_sweeps" => s.τ * sp, "tau_program_sweeps_95" => [s.τlo * sp, s.τhi * sp],
                       "late_memory" => s.late, "late_se" => s.late_se,
                       "alt_tau_planted" => p0.τ, "alt_tau_planted_95" => [p0.τlo, p0.τhi],
                       "alt_tau_exp" => e1, "alt_tau_exp_production_free_amplitude" => ef,
                       "alt_tau_late" => -mean(r.tt[end-length(r.tt)÷3+1:end]) / log(clamp(s.late, 1e-9, 1 - 1e-9)),
                       "chain_sweeps_per_step" => sc, "ref_steps" => ref)
            println(io, k, " = ", toml_num(v))
        end
        line = @sprintf("  %-10s n=%3d  A0 %.2f Ā %.3f ± %.3f (df %d)  τ %.0f [%.0f, %.0f] steps = %.0f chain / %.0f program sweeps; late memory %.2f ± %.2f; alt: planted %.0f, exp %.0f, production %.0f",
                        set, length(idx), s.A0, s.Ā, s.se, s.df, s.τ, s.τlo, s.τhi, s.τ * sc, s.τ * sp, s.late, s.late_se, p0.τ, e1, ef)
        println(line)
        b = base == "" ? nothing : read_terms(base, set)
        if b !== nothing
            meta = Bm[set]
            meta["ref_steps"] == ref || error("start_memory: the baseline's reference is $(meta["ref_steps"]) steps, not $ref")
            r_ = (; z, src=D.src, t, T=float(T), ref)
            b_ = (; z=b.z, src=b.src, t=b.t, T=b.t[end], ref)
            F_log, F_prop = ratio
            v = verdict(r_, b_, F_log, F_prop)
            f = meta["chain_sweeps_per_step"] / sc              # a ratio of sweeps F is a ratio of steps F f
            w = verdict(r_, b_, F_log * f, F_prop * f)
            println(io, "tau_over_base_steps = ", toml_num(s.τ / meta["tau_steps"]))
            println(io, "tau_over_base_chain_sweeps = ", toml_num(s.τ * sc / meta["tau_chain_sweeps"]))
            println(io, "ratio = ", toml_num(ratio))
            println(io, "t_log_steps = ", toml_num(v.t_log), "\nt_prop_steps = ", toml_num(v.t_prop))
            println(io, "verdict_steps = \"$(v.word)\"\nproportional_rejected_steps = $(v.below_prop)")
            println(io, "verdict_chain_sweeps = \"$(w.word)\"\nproportional_rejected_chain_sweeps = $(w.below_prop)")
            @printf("             against the baseline (τ %.0f): τ/τ_base %.2f steps, %.2f chain sweeps; verdict (log %.3g, proportional %.3g): steps %s (proportional %srejected), sweeps %s (proportional %srejected)\n",
                    meta["tau_steps"], s.τ / meta["tau_steps"], s.τ * sc / meta["tau_chain_sweeps"], F_log, F_prop,
                    v.word, v.below_prop ? "" : "not ", w.word, w.below_prop ? "" : "not ")
        end
        append!(cols, ["\"A $set\"", "\"se $set\""]); push!(series, A, s.Ase)
    end
    write(joinpath(outdir, "start_memory.toml"), take!(io))
    write(joinpath(outdir, "start_memory_terms.csv"), take!(terms))
    open(joinpath(outdir, "start_memory.csv"), "w") do f
        println(f, join(cols, ","))
        for i in 1:n
            println(f, Int(t[i]), ",", join((@sprintf("%.6g", s[i]) for s in series), ","))
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
