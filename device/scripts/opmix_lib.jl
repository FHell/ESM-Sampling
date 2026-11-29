# Operation mixing at fixed (k, x) on the device (ledger E34, docs/mixing_ladder.md): the problem
# and its capacity configuration, the two far-apart dispatch starts, the observables ordered by
# scale and their record, the snapshot. Included by device/scripts/opmix_device.jl (the driver),
# device/scripts/plan_counts.jl and device/test/test_opmix.jl. Nothing here is a kernel: the moves
# are the plan's families as built by ESMDevice (`plan`, `run_sweeps_g`), unchanged.
using ESMSampling, ESMDevice, Random, Statistics, LinearAlgebra, Printf
const ML = ESMSampling
const DV = ESMDevice
include(joinpath(@__DIR__, "..", "..", "scripts", "mixing", "scale_lib.jl"))

# ---------------------------------------------------------------------------------------------
# problem, capacities, base dispatch
# ---------------------------------------------------------------------------------------------

# opmix_problem, opmix_reference: scripts/mixing/opmix_problem.jl (one historical year at every
# resolution, the capacities of that year at the daily reference level)
include(joinpath(@__DIR__, "..", "..", "scripts", "mixing", "opmix_problem.jl"))

# ---------------------------------------------------------------------------------------------
# the two starts
# ---------------------------------------------------------------------------------------------

"Columns (and their order) of the node basis of `support`: `ML.haar_basis` of the model's partition and edges."
field_basis(P::ML.Problem, support::Vector{Int}) = ML.haar_basis(P.E.parts, support; edges=ML.transfer_edges(P.E.sys))

"""
Level labels of the columns of a Haar basis (U, counts) of `haar_basis`: "net" (the top cell),
"c<d>" (contrasts between countries, d the bisection depth), "n<d>" (between nodes inside a
country), and the number of support nodes of every column. The depth of a column is the number of
columns of the same partition level whose support strictly contains its own.
"""
function basis_labels(U, counts::Vector{Int})
    S, n = size(U)
    sup = [Set(findall(!iszero, U[:, j])) for j in 1:n]
    lev = [findfirst(>=(j), counts) for j in 1:n]
    lab = String[]
    for j in 1:n
        q = lev[j]
        if q == 1
            push!(lab, "net")
        else
            d = count(i -> i != j && lev[i] == q && length(sup[i]) > length(sup[j]) && issubset(sup[j], sup[i]), 1:n)
            push!(lab, (q == 2 ? "c" : q == 3 ? "n" : "l$(q)_") * string(d))
        end
    end
    return lab, length.(sup)
end

"""
    tilt_sign(P) -> Vector{Float64}

The coarsest spatial contrast of the model's partition: the sign (+1, −1; 0 off its support) of the
first contrast between countries of the node basis (`haar_basis(E.parts; edges)`: the bisection of
the network's countries along the Fiedler order of their quotient graph).
"""
function tilt_sign(P::ML.Problem)
    N = P.E.sys.N
    U, counts, _ = field_basis(P, collect(1:N))
    j = counts[1] + 1
    return sign.(Vector(U[:, j]))
end

"""
    make_starts!(S, P, M, ix; hmin, amp, tilt, linefrac) -> Dict

Turn the C identical base chains of the device state S (host arrays) into two far-apart starts:
chains 1…C/2 start A, the rest start B. Deterministic (no random numbers).

* **Seasonal storage** (units with at least `hmin` hours, the long storage of `:slong`): the state
  of charge e(τ) = ½ ± a cos(2π(τ − ½)/T − π/4) (A: +, full in mid-February and empty in mid-August;
  B: −; the phase π/4 gives the halves and the quarters of the year nonzero contrasts, which a
  plain cosine would not at the first bisection), with
  a = min(0.45, amp · T Δt / (2π h)): the largest seasonal swing whose charging power stays within
  `amp` of the rating (`amp` × the inflow for units that cannot charge, ηin ≤ 0: reservoir hydro,
  whose rise is its inflow); hydro reservoirs of 10³–10⁵ h get a few per mille to a few per cent,
  H₂ and long PHS 0.45.
  Short storage (battery) keeps the base.
* **Regional dispatch and long-range flows**: the dispatchable units (every unit with a
  utilization field) of the two halves of the first country contrast of the partition
  (`tilt_sign`) are redispatched against each other in every step and AC component: A raises the
  "+" half by a fraction of its headroom and lowers the "−" half by the same power (B the reverse),
  X = tilt · min(up headroom of the raised half, output of the lowered half); the angles take the
  flows that carry the change, Δθ = L⁺ Δp per component (L the susceptance Laplacian), so the
  nodal residuals and the system balance stay those of the base. Per step the change is scaled
  down so that no line exceeds max(linefrac × rating, its base loading).
* Commitment of committable units raised to cover the new output; links unchanged.

Returns per start the cost parts of its chains (`cost_parts`): operation cost, shed, dump, box
penalty; and the steps whose redispatch the line limits scaled down, the mean redispatched power per
step and chain (MW) and the mean scale.
"""
function make_starts!(S, P::ML.Problem, M, ix; hmin::Real=24.0, amp::Real=0.5, tilt::Real=0.8, linefrac::Real=0.9)
    C, T, N = size(S.θ)
    iseven(C) && C >= 2 || error("make_starts!: an even number of chains (two starts), got $C")
    hA = C ÷ 2
    sgn(c) = c <= hA ? 1.0 : -1.0
    # seasonal storage
    for q in axes(S.e, 3)
        h = M.sh[q]
        h >= hmin || continue
        # the rising half needs charging power ≤ amp (in units of the rating); a unit that cannot
        # charge (ηin ≤ 0: reservoir hydro) rises only with its inflow, so ≤ amp × inflow
        up = M.sηin[q] > 0 ? amp : amp * max(M.sqt[q], 0.0)
        a = min(0.45, up * T * M.Δt / (2π * h))
        for c in 1:C, τ in 1:T
            S.e[c, τ, q] = 0.5 + sgn(c) * a * cos(2π * (τ - 0.5) / T - π / 4)
        end
    end
    # regional redispatch with the flows that carry it
    φ = tilt_sign(P)
    gnode = [findfirst(!=(0.0), M.G[q, :]) for q in 1:size(M.G, 1)]
    kc, _ = DV.capacities(M, Array(S.kg), M.glo, M.ghi, M.gkfix, M.ginv, M.gcap)
    sys = P.E.sys
    Zc = ML.component_indicators(N, sys.line_bus0, sys.line_bus1)
    comp = [argmax(abs.(Zc[i, :])) for i in 1:N]
    nl = size(M.Dl, 2)
    lcomp = [comp[findfirst(==(1.0), M.Dl[:, e])] for e in 1:nl]
    scaled = 0
    moved, tsum, nst = 0.0, 0.0, 0
    for κ in unique(comp)
        nodes = findall(==(κ), comp)
        lines = findall(==(κ), lcomp)
        isempty(lines) && continue
        Lk = M.Dl[nodes, lines] * Diagonal(M.lb[lines]) * M.Dl[nodes, lines]'
        Lp = pinv(Lk)
        units = [q for q in eachindex(gnode) if comp[gnode[q]] == κ && φ[gnode[q]] != 0]
        up = [q for q in units if φ[gnode[q]] > 0]
        dn = [q for q in units if φ[gnode[q]] < 0]
        (isempty(up) || isempty(dn)) && continue
        for c in 1:C
            raise, lower = c <= hA ? (up, dn) : (dn, up)
            for τ in 1:T
                y(q) = clamp(S.ω[c, τ, q], 0.0, 1.0)
                cap(q) = M.gav[q] * kc[c, q]
                Uh = sum(cap(q) * (1 - y(q)) for q in raise; init=0.0)
                Dh = sum(cap(q) * y(q) for q in lower; init=0.0)
                X = tilt * min(Uh, Dh)
                X > 0 || continue
                Δp = zeros(N)
                for q in raise; Δp[gnode[q]] += X / Uh * cap(q) * (1 - y(q)); end
                for q in lower; Δp[gnode[q]] -= X / Dh * cap(q) * y(q); end
                Δθ = Lp * Δp[nodes]
                Δθ .-= mean(Δθ)
                f0 = M.lb[lines] .* (M.Dl[nodes, lines]' * S.θ[c, τ, nodes])
                g = M.lb[lines] .* (M.Dl[nodes, lines]' * Δθ)
                t = 1.0
                for (i, e) in enumerate(lines)          # |f0 + t g| ≤ max(linefrac s, |f0|)
                    lim = max(linefrac * M.ls[e], abs(f0[i]))
                    g[i] == 0 && continue
                    tb = (sign(g[i]) * lim - f0[i]) / g[i]
                    t = min(t, max(tb, 0.0))
                end
                t < 1 && (scaled += 1)
                moved += t * X; tsum += t; nst += 1
                for q in raise; S.ω[c, τ, q] = y(q) + t * X / Uh * (1 - y(q)); end
                for q in lower; S.ω[c, τ, q] = y(q) - t * X / Dh * y(q); end
                S.θ[c, τ, nodes] .+= t .* Δθ
                for q in vcat(raise, lower)
                    M.guc[q] > 0 && (S.uc[c, τ, q] = max(S.uc[c, τ, q], S.ω[c, τ, q]))
                end
            end
        end
    end
    _, parts = DV.cost_parts(M, S)
    rep(sel) = Dict("op" => mean(parts.op[sel]), "shed_MWh" => mean(parts.shed[sel]), "dump_MWh" => mean(parts.dump[sel]),
                    "penalty" => mean(parts.penalty[sel]), "gen" => mean(parts.gen[sel]), "storage" => mean(parts.storage[sel]))
    return Dict{String,Any}("A" => rep(1:hA), "B" => rep(hA+1:C), "steps_scaled_by_line_limits" => scaled,
                            "redispatch_MW_mean" => nst > 0 ? moved / nst : 0.0, "line_scale_mean" => nst > 0 ? tsum / nst : 0.0,
                            "hmin" => hmin, "amp" => amp, "tilt" => tilt, "linefrac" => linefrac)
end

# ---------------------------------------------------------------------------------------------
# observables
# ---------------------------------------------------------------------------------------------

"One observed field: node values (T × support) of a storage class, a dispatchable class, or a nodal quantity."
struct OField
    name::String
    kind::Symbol                 # :stor, :gen, :export, :shed, :dump
    q::Vector{Int}               # device unit columns (stor, gen)
    pos::Vector{Int}             # position of each unit's node in `support`
    support::Vector{Int}
    U::Any                       # spatial basis (S × S, sparse; `haar_basis` of the support)
    slevel::Vector{String}       # level label of each spatial column
    snodes::Vector{Int}          # support size of each spatial column
end

"The observed fields of model M: every storage class, every dispatchable class, the line export, shed, dump."
function obs_fields(P::ML.Problem, M, ix)
    E = P.E
    N = M.N
    out = OField[]
    function mk(name, kind, q, nodes)
        support = sort(unique(nodes))
        pos = [findfirst(==(n), support) for n in nodes]
        U, counts, _ = field_basis(P, support)
        lab, sz = basis_labels(U, counts)
        push!(out, OField(name, kind, q, pos, support, U, lab, sz))
    end
    snode = [findfirst(!=(0.0), M.S[q, :]) for q in 1:size(M.S, 1)]
    gnode = [findfirst(!=(0.0), M.G[q, :]) for q in 1:size(M.G, 1)]
    for (si, st) in enumerate(E.stors)
        q = [j for j in eachindex(ix.sidx) if ix.sidx[j][1] == si]
        isempty(q) || mk("stored_" * st.carrier, :stor, q, snode[q])
    end
    for (gi, g) in enumerate(E.gens)
        q = [j for j in eachindex(ix.gidx) if ix.gidx[j][1] == gi]
        isempty(q) || mk("gen_" * g.carrier, :gen, q, gnode[q])
    end
    mk("export", :export, Int[], collect(1:N))
    mk("shed", :shed, Int[], collect(1:N))
    mk("dump", :dump, Int[], collect(1:N))
    return out
end

"""
Scale classes of the observables: per field, time depth (−1 the mean, 0 … the bisection depths of
`PathHaar(T)`) and space level (`basis_labels`), the coefficients of the class (time index, space
index), a seeded subsample of at most `kb` of them (tier B; all when the class has at most `kb`),
of which the first `ka` are tier A. The subsample of a class is drawn with
MersenneTwister(seed · 1 000 003 + 7919 field + 97 (depth + 2) + level index): fixed by the
configuration and its seed.
"""
function obs_classes(F::Vector{OField}, H::PathHaar, Δt::Real; seed::Int=1, ka::Int=1, kb::Int=16)
    tdepths = sort(unique(H.depth))
    tidx = Dict(d => findall(==(d), H.depth) for d in tdepths)
    thours = Dict(d => (d < 0 ? H.T * Δt : mean((H.b[j] - H.a[j] + 1) / 2 for j in tidx[d]) * Δt) for d in tdepths)
    cls = NamedTuple[]
    offA, offB = 0, 0
    for (fi, f) in enumerate(F)
        levs = unique(f.slevel)
        for d in tdepths, (li, l) in enumerate(levs)
            sidx = findall(==(l), f.slevel)
            n = length(tidx[d]) * length(sidx)
            pick = n <= kb ? collect(1:n) : randperm(MersenneTwister(seed * 1_000_003 + 7919fi + 97 * (d + 2) + li), n)[1:kb]
            pairs = [(tidx[d][(p-1)÷length(sidx)+1], sidx[(p-1)%length(sidx)+1]) for p in pick]
            nA = min(ka, length(pairs))
            push!(cls, (; field=fi, tdepth=d, slevel=l, count=n, hours=thours[d], nodes=median(f.snodes[sidx]),
                        tset=tidx[d], sset=sidx, pairs, offA, nA, offB, nB=length(pairs)))
            offA += nA; offB += length(pairs)
        end
    end
    return cls, offA, offB
end

"""
Node values of field f for chain c of the host device state S (cost parts' residual r (C, T, N),
clamped capacities kgc, ksc): T × support. Stored energy in MWh, generation, export (net flow out
of the node over the AC lines, b (θ_a − θ_b) summed with the incidence), shed and dump in MW.
"""
function field_values(f::OField, S, M, c::Int, r, kgc, ksc, fx)
    T = size(S.θ, 2)
    X = zeros(T, length(f.support))
    if f.kind == :stor
        for (i, q) in enumerate(f.q), τ in 1:T
            X[τ, f.pos[i]] += clamp(S.e[c, τ, q], 0.0, 1.0) * ksc[c, q] * M.sh[q]
        end
    elseif f.kind == :gen
        for (i, q) in enumerate(f.q), τ in 1:T
            X[τ, f.pos[i]] += M.gav[q] * kgc[c, q] * clamp(S.ω[c, τ, q], 0.0, 1.0)
        end
    elseif f.kind == :export
        X .= fx[c, :, f.support]
    elseif f.kind == :shed
        X .= max.(r[c, :, f.support], 0.0)
    else
        X .= max.(.-r[c, :, f.support], 0.0)
    end
    return X
end

"Everything the record of a run needs besides the state: fields, time basis, classes, scalar names, score maps."
struct ObsSpec
    F::Vector{OField}
    H::PathHaar
    cls::Vector{NamedTuple}
    nA::Int
    nB::Int
    scalar_names::Vector{String}
    KP::Any
    RP::Any
    RS::Any
    um::Any
    physical::Bool
    βv::Float64
    βk::Float64
    SB::Vector{NamedTuple}       # per k field: the per-unit score basis (`score_bases`)
    nS::Int                      # score coefficients (all k fields)
end

"""
Per k field the Haar basis of the partition on the nodes that hold a unit of the field (`field_basis`, the support of
`unit_map`): `nodes`, the orthonormal `U` (S × S), the level labels and sizes of its columns, and the offset of the
field's coefficients among all the score coefficients (`off`).
"""
function score_bases(P::ML.Problem, um)
    out = NamedTuple[]
    off = 0
    for (fi, sp) in enumerate(P.E.kspecs)
        nodes = [n for n in eachindex(um[fi]) if um[fi][n][1] > 0]
        isempty(nodes) && continue
        U, counts, _ = field_basis(P, nodes)
        lab, sz = basis_labels(U, counts)
        push!(out, (; field=fi, name=string(sp.name), nodes, U=Matrix(U), labels=lab, sizes=sz, off))
        off += length(nodes)
    end
    return out, off
end

function ObsSpec(P::ML.Problem, M, ix, chains::Vector{ML.State}; seed::Int=1, ka::Int=1, kb::Int=16)
    F = obs_fields(P, M, ix)
    H = PathHaar(M.T)
    cls, nA, nB = obs_classes(F, H, M.Δt; seed, ka, kb)
    knames = [string(sp.name) for sp in P.E.kspecs]
    names = vcat(["op", "gen", "storage", "shed", "dump", "penalty", "co2"], ["score_" * k for k in knames], ["drift"])
    RP, RS = DV.pack_ren(P, M, chains)
    um = DV.unit_map(P, ix)
    SB, nS = score_bases(P, um)
    return ObsSpec(F, H, cls, nA, nB, names, DV.KParams(M), RP, RS, um, P.E.measure == :physical, P.βv, P.βk, SB, nS)
end

"""
    observe(O, S, M, drift) -> (scalars (nscal, C), power (ncls, C), coefA (nA, C), coefB (nB, C), scores (nS, C))

The observables of the host device state S (all chains): the cost parts (`cost_parts`, the ground
truth on arrays), the capacity scores summed per k field (`cap_score` at the state, the score the
capacity step consumes), the residual drift of the device cache (given), and per field the
two-way Haar coefficients C = U_tᵀ X U_s: per class the mean square over all its coefficients
(`power`) and the subsample (tiers A and B). `scores`: per k field the per-unit sampled capacity scores in drift units,
x_u = r s_u / f_u with s_u the unit's score (`cap_score`: the sampled quantity the Langevin drift averages), f_u = β_k ∂K/∂k_u
its capex force and r = β_k/β_v (so x_u is the difference of the Langevin drift between two states in units of the capex
force, the units of the probe gap of docs/system/sampler.md §11.4; 0 for a unit without force), over the nodes that hold a
unit of the field, projected on the field's Haar basis of the partition (`score_bases`: net, country levels c*, node levels
n*; all coefficients, the fields stacked: `O.SB[i].off`). Callers that take four values ignore it.
"""
function observe(O::ObsSpec, S, M, drift::AbstractVector)
    C = size(S.θ, 1)
    r, parts = DV.cost_parts(M, S)
    kgc, _ = DV.capacities(M, S.kg, M.glo, M.ghi, M.gkfix, M.ginv, M.gcap)
    ksc, _ = DV.capacities(M, S.ks, M.slo, M.shi, M.skfix, M.sinv, M.scap)
    fl = DV.tmul(S.θ, M.Dl) .* reshape(M.lb, 1, 1, :)
    fx = DV.tmulT(fl, M.Dl)
    sc = DV.cap_score(O.KP, O.RP, S.ω, S.uc, S.e, S.kg, S.ks, O.RS.kr, O.RS.A, r, Val(O.physical); βv=O.βv, βk=O.βk)
    nk = length(O.um)
    scal = zeros(length(O.scalar_names), C)
    for c in 1:C
        scal[1:7, c] .= (parts.op[c], parts.gen[c], parts.storage[c], parts.shed[c], parts.dump[c], parts.penalty[c], parts.co2[c])
        for f in 1:nk
            scal[7+f, c] = sum((b == 1 ? sc.sg[c, q] : b == 2 ? sc.ss[c, q] : sc.sr[c, q]) for (b, q) in O.um[f] if b > 0; init=0.0)
        end
        scal[8+nk, c] = drift[c]
    end
    cS = zeros(Float32, O.nS, C)
    rk = O.βk / O.βv
    for sb in O.SB, c in 1:C
        x = zeros(length(sb.nodes))
        for (i, n) in enumerate(sb.nodes)
            b, q = O.um[sb.field][n]
            s_, f_ = b == 1 ? (sc.sg[c, q], sc.fg[c, q]) : b == 2 ? (sc.ss[c, q], sc.fs[c, q]) : (sc.sr[c, q], sc.fr[c, q])
            x[i] = f_ != 0 ? rk * s_ / f_ : 0.0
        end
        cS[sb.off+1:sb.off+length(sb.nodes), c] .= Float32.(sb.U' * x)
    end
    pw = zeros(Float32, length(O.cls), C)
    cA, cB = zeros(Float32, O.nA, C), zeros(Float32, O.nB, C)
    js = [findall(k -> k.field == fi, O.cls) for fi in eachindex(O.F)]
    work = [(fi, c) for fi in eachindex(O.F) for c in 1:C]
    Threads.@threads for w in work                       # distinct (class, chain) entries per task
        fi, c = w
        f = O.F[fi]
        X = field_values(f, S, M, c, r, kgc, ksc, fx)
        Cf = time_coefs(O.H, X) * f.U
        for j in js[fi]
            k = O.cls[j]
            pw[j, c] = Float32(mean(abs2, view(Cf, k.tset, k.sset)))
            for (i, (it, is)) in enumerate(k.pairs)
                v = Float32(Cf[it, is])
                cB[k.offB+i, c] = v
                i <= k.nA && (cA[k.offA+i, c] = v)
            end
        end
    end
    return scal, pw, cA, cB, cS
end

"The meta data of the record (meta.h5): fields, classes, scalar names, shapes; `extra` adds attributes."
function write_meta(path::AbstractString, O::ObsSpec, M, extra::AbstractDict)
    ML.atomic_write(path) do tmp
        ML.HDF5.h5open(tmp, "w") do f
            f["fields"] = [x.name for x in O.F]
            f["field_support"] = [length(x.support) for x in O.F]
            f["scalar_names"] = O.scalar_names
            f["class_field"] = [k.field for k in O.cls]
            f["class_tdepth"] = [k.tdepth for k in O.cls]
            f["class_slevel"] = [k.slevel for k in O.cls]
            f["class_count"] = [k.count for k in O.cls]
            f["class_hours"] = [Float64(k.hours) for k in O.cls]
            f["class_nodes"] = [Float64(k.nodes) for k in O.cls]
            f["class_offA"] = [k.offA for k in O.cls]; f["class_nA"] = [k.nA for k in O.cls]
            f["class_offB"] = [k.offB for k in O.cls]; f["class_nB"] = [k.nB for k in O.cls]
            f["coef_time"] = [p[1] for k in O.cls for p in k.pairs]
            f["coef_space"] = [p[2] for k in O.cls for p in k.pairs]
            if O.nS > 0                                       # the per-unit score coefficients (tier A, `score` of the segments)
                f["score_knames"] = [sb.name for sb in O.SB]
                f["score_field"] = [i for (i, sb) in enumerate(O.SB) for _ in sb.nodes]
                f["score_level"] = [l for sb in O.SB for l in sb.labels]
                f["score_nodes"] = [z for sb in O.SB for z in sb.sizes]
                f["score_support"] = [length(sb.nodes) for sb in O.SB]
            end
            a = ML.HDF5.attrs(f)
            a["T"] = M.T; a["N"] = M.N; a["dt_hours"] = Float64(M.Δt)
            for (k, v) in extra
                a[k] = v
            end
        end
    end
end

"Buffer of records between two segment writes."
mutable struct RecBuf
    sweep::Vector{Int}
    scal::Vector{Matrix{Float64}}
    pw::Vector{Matrix{Float32}}
    cA::Vector{Matrix{Float32}}
    bsweep::Vector{Int}
    cB::Vector{Matrix{Float32}}
    dt::Vector{Float64}
    ns::Vector{Int}
    sc::Vector{Matrix{Float32}}      # per-unit score coefficients, every tier-A record
end
RecBuf() = RecBuf(Int[], Matrix{Float64}[], Matrix{Float32}[], Matrix{Float32}[], Int[], Matrix{Float32}[], Float64[], Int[], Matrix{Float32}[])

"Write the buffer as segment `k` of the record directory (atomic) and empty it; nothing when it is empty."
function flush_segment!(dir::AbstractString, k::Int, B::RecBuf)
    isempty(B.sweep) && isempty(B.bsweep) && return false
    st3(v) = cat(v...; dims=3)
    ML.atomic_write(joinpath(dir, @sprintf("seg_%05d.h5", k))) do tmp
        ML.HDF5.h5open(tmp, "w") do f
            f["sweep"] = B.sweep; f["dt"] = B.dt; f["ns"] = B.ns
            isempty(B.sweep) || (f["scalars"] = st3(B.scal); f["power"] = st3(B.pw); f["coefA"] = st3(B.cA))
            isempty(B.sc) || (f["score"] = st3(B.sc))
            f["bsweep"] = B.bsweep
            isempty(B.bsweep) || (f["coefB"] = st3(B.cB))
        end
    end
    for v in (B.sweep, B.scal, B.pw, B.cA, B.bsweep, B.cB, B.dt, B.ns, B.sc)
        empty!(v)
    end
    return true
end

# ---------------------------------------------------------------------------------------------
# snapshot of the run (its own layout: the device state of every chain and the counters)
# ---------------------------------------------------------------------------------------------

"Write the snapshot (atomic): the node arrays of every chain (host device state S) and the counters in `cnt`."
function write_opmix_snapshot(path::AbstractString, S, cnt::AbstractDict)
    ML.atomic_write(path; sync=true) do tmp
        ML.HDF5.h5open(tmp, "w") do f
            f["theta"] = Array(S.θ); f["omega"] = Array(S.ω); f["uc"] = Array(S.uc); f["e"] = Array(S.e); f["u"] = Array(S.u)
            for (k, v) in cnt
                f["counters/$k"] = v
            end
        end
    end
end

"Read a snapshot into the host device state S (shapes checked); returns the counters, or nothing without a snapshot."
function read_opmix_snapshot!(path::AbstractString, S)
    isfile(path) || return nothing
    cnt = Dict{String,Any}()
    ML.HDF5.h5open(path, "r") do f
        for (nm, X) in (("theta", S.θ), ("omega", S.ω), ("uc", S.uc), ("e", S.e), ("u", S.u))
            A = read(f[nm])
            size(A) == size(X) || error("snapshot $path: $nm has shape $(size(A)), the run $(size(X))")
            X .= A
        end
        for k in keys(f["counters"])
            cnt[k] = read(f["counters/$k"])
        end
    end
    return cnt
end
