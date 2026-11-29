# The operation sweep as several compiled programs (docs/system/device.md §4.1).
#
# Reactant 0.2.304 names every function of an MLIR module by a lookup that tries the name and its
# 10 000 numbered variants; a program that traces more than that many functions of one name
# (`+_broadcast_scalar`, …) fails to compile, and the trace time grows quadratically with the count.
# The count grows with the number of families of the plan (every family's round body is traced
# once), so the plan's families are split into contiguous groups, one compiled program each, called
# one after another for every sweep. The schedule's order, the guard counter (indexed by the family's
# place in the whole plan) and the random stream (the RNG state passed from program to program) are
# those of the single program: the arrays run is bitwise equal (test_groups.jl).

"""
    run_group_g(st, g, cp, sp, k, tabs, rng, Val(fams), Val(idx), Val(nf)) -> (st, g)

One sweep over the families `fams` (a contiguous part of the plan's families, whose places in the
plan are `idx`; `nf` is the plan's family count, the guard counter's width): the body of
`run_rounds_g` for `nsweeps = 1`, the draws and the guard counts those of the whole sweep.
"""
run_group_g(st::FlatState, gcnt, cp, sp, k::Consts, tabs, rng, fv::Val, iv::Val, nv::Val) =
    run_group_g(st, gcnt, cp, sp, k, tabs, rng, nothing, fv, iv, nv)

"`run_group_g` with given uniforms: `U` a NamedTuple of (C, B, 3, R) arrays per family (tests: compiled against arrays on the same draws)."
function run_group_g(st::FlatState, gcnt, cp, sp, k::Consts, tabs, rng, U, ::Val{fams}, ::Val{idx}, ::Val{nf}) where {fams,idx,nf}
    θ, ω, uc, e, u, r = st.θ, st.ω, st.uc, st.e, st.u, st.r
    g = gcnt
    C = size(θ, 1)
    vn = Val(nf)
    for (i, f) in zip(idx, fams)
        tab = tabs[f]
        B, R = size(tab.on)
        vf = Val(f)
        dims = udims(vf, C, B, tab)
        vi = Val(i)
        Uf = U === nothing ? nothing : U[f]
        @trace for j in 1:R
            uj = Uf === nothing ? draw_u(rng, dims) : Uf[:, :, :, j]
            st2, _, gd = do_round(vf, FlatState(θ, ω, uc, e, u, r), cp, sp, k, tab, j, uj)
            θ, ω, uc, e, u, r = st2.θ, st2.ω, st2.uc, st2.e, st2.u, st2.r
            g = add_guards(g, gd, vi, vn)
        end
    end
    return FlatState(θ, ω, uc, e, u, r), g
end

"""
    sweep_groups(fams, maxfam; weights=nothing, maxweight=Inf) -> Vector{UnitRange{Int}}

Contiguous groups of the families `fams` (in the schedule's order), each of at most `maxfam`
families (`maxfam <= 0`: one group) and, when `weights` (one per family, e.g. `family_names`) is
given, of total weight at most `maxweight` (a family heavier than that is a group of its own). The
groups are made greedily from the front.
"""
function sweep_groups(fams, maxfam::Integer; weights=nothing, maxweight::Real=Inf)
    n = length(fams)
    n == 0 && return UnitRange{Int}[]
    (maxfam <= 0 && !(weights !== nothing && isfinite(maxweight))) && return [1:n]
    out = UnitRange{Int}[]
    a, w = 1, 0.0
    for i in 1:n
        wi = weights === nothing ? 0.0 : float(weights[i])
        full = (maxfam > 0 && i - a >= maxfam) || (weights !== nothing && i > a && w + wi > maxweight)
        if full
            push!(out, a:i-1); a, w = i, 0.0
        end
        w += wi
    end
    push!(out, a:n)
    return out
end

"""
The operation sweep as programs: `fns[j]` runs one sweep over the families of `groups[j]`
(`(st, g, cp, sp, k, tabs, rng) -> (st, g)`, compiled or on arrays); `single`, when there is one
group, is the whole-sweep program with a traced sweep count (`run_sweeps_g`). Calling the object
with the arguments of `run_sweeps_g` runs `ns` sweeps: the single program once, else `ns` times
every group's program in order. Counters: `calls`, `sweeps`, `launch_s` (host seconds spent in the
calls; on a GPU a call blocks until its device work is done, the while loops being driven from the host),
`first_s` (the first call alone: every program pays a one-time first-execution cost, about 50 s per
program at 40 x 24 h and 95 s at 256 x 24 h on an H100, which a run of a few hundred sweeps must not
count into its seconds per sweep), `compile_s` per program.
"""
mutable struct SweepPrograms
    groups::Vector{Vector{Symbol}}
    fns::Vector{Any}
    single::Any
    compile_s::Vector{Float64}
    calls::Int
    sweeps::Int
    launch_s::Float64
    first_s::Float64                 # the first call alone: the one-time first-execution cost of every program (59 s single, 210 s for 4 programs at 40 x 24 h on an H100)
end

nsweeps_host(ns::Integer) = Int(ns)
nsweeps_host(ns) = Int(round(Reactant.to_number(ns)))

function (sp::SweepPrograms)(st, g, cp, sps, k, tabs, ns, rng)
    t = time()
    if sp.single !== nothing
        st, g = sp.single(st, g, cp, sps, k, tabs, ns, rng)
        n = 0
    else
        n = nsweeps_host(ns)
        for _ in 1:n, f in sp.fns
            st, g = f(st, g, cp, sps, k, tabs, rng)
        end
    end
    sp.calls += 1; sp.sweeps += n
    el = time() - t
    sp.launch_s += el
    sp.calls == 1 && (sp.first_s = el)
    return st, g
end

"Seconds per call spent launching the programs, and the number of programs (`SweepPrograms`)."
launch_stats(sp::SweepPrograms) = (; programs=length(sp.groups), calls=sp.calls, launch_s=sp.launch_s, first_call_s=sp.first_s,
                                   launch_s_per_call=sp.calls > 0 ? sp.launch_s / sp.calls : 0.0,
                                   launch_s_per_call_steady=sp.calls > 1 ? (sp.launch_s - sp.first_s) / (sp.calls - 1) : 0.0)

"""
    sweep_programs(fams, groups, args; compile) -> SweepPrograms

The programs of the operation sweep over the plan's families `fams` (a tuple), split in `groups`
(`sweep_groups`). `args = (st, g, cp, sp, k, tabs, ns, rng)` are the arguments to compile with (device
arrays); with `compile = false` the programs are plain functions. One group is the single program of
the drivers (`run_sweeps_g` with a traced count, unchanged).
"""
function sweep_programs(fams::Tuple, groups::AbstractVector{<:UnitRange}, args; compile::Bool)
    nf = length(fams)
    gnames = [collect(fams[r]) for r in groups]
    if length(groups) <= 1
        fv = Val(fams)
        sw(st, g, cp, sp, k, tabs, ns, rng) = run_sweeps_g(st, g, cp, sp, k, tabs, ns, rng, fv)
        t0 = time()
        f = compile ? ftcompile(() -> @compile sw(args...)) : sw
        tc = compile ? time() - t0 : 0.0
        return SweepPrograms(gnames, Any[], f, [tc], 0, 0, 0.0, 0.0)
    end
    fns, tcs = Any[], Float64[]
    a = args === nothing ? nothing : (args[1:6]..., args[8])                      # no sweep count: one sweep per program
    for r in groups
        gv, iv, nv = Val(Tuple(fams[r])), Val(Tuple(r)), Val(nf)
        gp(st, g, cp, sp, k, tabs, rng) = run_group_g(st, g, cp, sp, k, tabs, rng, gv, iv, nv)
        if compile
            t0 = time()
            c = ftcompile(() -> @compile gp(a...))
            push!(fns, c); push!(tcs, time() - t0)
        else
            push!(fns, gp); push!(tcs, 0.0)
        end
    end
    return SweepPrograms(gnames, fns, nothing, tcs, 0, 0, 0.0, 0.0)
end

"Total compile seconds of the programs of `sp`."
compile_seconds(sp::SweepPrograms) = sum(sp.compile_s)

"""
Functions of the most frequent name (`+_broadcast_scalar` or `ifelse_broadcast_scalar`, per family
the larger of the two) that one family's round body adds to an MLIR module, measured by tracing the
family alone (`count_names`; 40 nodes × 24 h, all model terms; the count does not depend on the
number of nodes or steps, which enter the shapes only; the cell, block and long-storage families'
counts equal for every bucket width and length). A family not in the table counts `NAME_DEFAULT`
(an upper bound of the measured ones). The compiler stops at 10 000 of one name per module.
"""
const NAME_COUNTS = Dict{Symbol,Int}(
    :gen0 => 43, :pair0 => 53, :soc => 77, :link => 43, :theta3 => 95, :theta5 => 103, :theta => 112, :spair0 => 113,
    :tsoc => 144, :tpot => 202, :cell1 => 89, :cell2 => 89, :cell3 => 44, :cellpair1 => 94, :cellpair2 => 94,
    :cellpair3 => 48, :xloc => 170, :xlocc => 205, :xpair => 170, :slong => 180, :slevel => 36,
    :sxpair => 273, :sxpairn => 273, :sxlong => 278, :sxlongn => 278, :traj => 30)   # :traj: 28 measured (K = 64)
const NAME_DEFAULT = 300
"Name budget per compiled program of the automatic grouping: a quarter of the compiler's limit of 10 000."
const NAME_BUDGET = Ref(2500)

"Estimated count of the most frequent function name that family `f` adds to a module (`NAME_COUNTS`)."
function family_names(f::Symbol)
    haskey(NAME_COUNTS, f) && return NAME_COUNTS[f]
    s = String(f)
    startswith(s, "sblk") && return 175                    # :sblk{L}, :sblkg{L}u{U} (168-175 at every L, U)
    return NAME_DEFAULT
end

"""
    count_names(fams, args; fams_all=fams) -> Dict{String,Int}

Functions per name (numeric suffixes dropped) of the traced, unoptimised MLIR module of the group
`fams` of the plan's families `fams_all`: traces, does not compile (`args = (st, g, cp, sp, k, tabs, rng)`,
device arrays). The compiler's limit is on `maximum(values(...))`.
"""
function count_names(fams::Tuple, args; fams_all=fams, idx=nothing)
    nf = length(fams_all)
    iv = idx === nothing ? Tuple(findfirst(==(f), fams_all) for f in fams) : idx
    gv, ivv, nv = Val(fams), Val(iv), Val(nf)
    gp(st, g, cp, sp, k, tabs, rng) = run_group_g(st, g, cp, sp, k, tabs, rng, gv, ivv, nv)
    txt = string(Reactant.@code_hlo optimize = false gp(args...))
    d = Dict{String,Int}()
    for m in eachmatch(r"func\.func (?:private )?@\"?([^\"\s(]+)", txt)
        n = replace(m.captures[1], r"_\d+$" => "")
        d[n] = get(d, n, 0) + 1
    end
    return d
end

"""
    plan_groups(fams, setting, pl, M) -> Vector{UnitRange{Int}}

The groups of the plan's families for `setting = cfg.device_group_families`: `0` one group, `k > 0`
at most `k` families per group, `< 0` (automatic) the fewest greedy groups whose summed
`family_names` stay within `NAME_BUDGET`.
"""
function plan_groups(fams, setting::Integer, pl=nothing, M=nothing)
    setting < 0 || return sweep_groups(fams, setting)
    return sweep_groups(fams, 0; weights=[family_names(f) for f in fams], maxweight=NAME_BUDGET[])
end
