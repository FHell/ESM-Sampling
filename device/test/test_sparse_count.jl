# The sites per step of the sparse families and `:sxpair` as a setting (device/src/sparse.jl, storagepair.jl
# `sparse_pack`; Config.sparse_pack, env SPARSE_PACK of opmix_device.jl; device.md §3): deterministic checks on arrays.
#   1. `resolve_sparse_pack`: a count (≥ 1) or a fraction of N.
#   2. The default (8) is the original packer: a plan with `sparse_pack` omitted, 8 and `resolve_sparse_pack(8.0, N)` has
#      identical host and device tables and schedules (and, with `HASH=1`, prints their checksum, for a comparison with
#      the commit before the setting).
#   3. A larger count (24, and a fraction of N): more sites and rounds, no draw dropped for a conflict (every step draws
#      `sparse_pack` candidates: the sites per step grow, up to the node slots), every round conflict-free
#      (`check_conflicts`: the state-independent draws of disjoint rounds keep every kernel π-invariant), the redraws in the
#      plan's fixed shapes (an upload, no recompilation), reproducible, conflict-free, few dropped.
#   4. A round on the larger count's tables: the incremental residual cache equals the rebuilt (global) one after two sweeps
#      on arrays (the kernels are unchanged; the families' own exactness checks are test_comp.jl H, I, O).
#   5. (COMPILE=1) one family with the larger count compiled by Reactant (CPU backend) = arrays on the same uniforms.
# Run: cd device && nice -n 19 julia --project=. -t 4 test/test_sparse_count.jl
include("setup40.jl")
using Test, Random, Printf

P, M, ix, S, ss = setup40(; C=2, losses=false, link_losses=false)
LM = ML.LocalModel(P, ss[1].ℓ)
ci = D.cell_info(P, LM, ix)
D.set_sources!(P, LM, ix)
C = 2
cls = zeros(C, M.T * M.N)
fams = (:xloc, :xlocc, :xpair, :sxpair, :sxpairn)
mkplan(; kw...) = D.plan(M, S, P.βv; families=fams, cls=cls, cells=ci, rng=MersenneTwister(11), kw...)
tabsig(pl) = [(f, k, hash(getfield(pl.dev[f], k))) for f in pl.fams for k in keys(pl.dev[f]) if getfield(pl.dev[f], k) isa AbstractArray]
nsites(pl, f) = Int(sum(pl.host[f].on))
nrounds(pl, f) = size(pl.host[f].on, 2)

@testset "resolve_sparse_pack" begin
    @test D.resolve_sparse_pack(8.0, 256) == 8 && D.resolve_sparse_pack(1.0, 256) == 1 && D.resolve_sparse_pack(24, 40) == 24
    @test D.resolve_sparse_pack(0.25, 256) == 64 && D.resolve_sparse_pack(0.001, 256) == 1 && D.resolve_sparse_pack(0.5, 40) == 20
    @test_throws ErrorException D.resolve_sparse_pack(0.0, 40)
end

pl0 = mkplan()
@testset "the default is the original packer" begin
    pl8 = mkplan(sparse_pack=8)
    pl8b = mkplan(sparse_pack=D.resolve_sparse_pack(8.0, M.N))
    @test pl0.fams == pl8.fams == pl8b.fams && pl0.tp.ctx.sparse_pack == 8
    @test tabsig(pl0) == tabsig(pl8) == tabsig(pl8b)
    @test all(pl0.sched[f] == pl8.sched[f] for f in pl0.fams)
    get(ENV, "HASH", "0") == "1" && println("TABLE CHECKSUM ", hash(tabsig(pl0)))
end

@testset "a larger count" begin
    for K in (24, 0.5)
        k = D.resolve_sparse_pack(K, M.N)
        plK = mkplan(sparse_pack=k)
        @test plK.tp.ctx.sparse_pack == k
        for f in plK.fams
            @printf("  K=%-3d %-8s rounds %3d (K=8: %3d)  sites %6d (K=8: %6d)\n", k, f, nrounds(plK, f), nrounds(pl0, f), nsites(plK, f), nsites(pl0, f))
            @test D.check_conflicts(f, plK.host[f])[1]
            f in (:xpair,) || @test nsites(plK, f) > nsites(pl0, f)                  # the wide family keeps one site per step and round
            f in (:xpair,) && @test isapprox(nsites(plK, f), nsites(pl0, f); rtol=0.05)
        end
        rd1, drop1, h1 = D.redraw_tables(plK, M, MersenneTwister(1))
        rd1b, _, _ = D.redraw_tables(plK, M, MersenneTwister(1))
        rd2, _, h2 = D.redraw_tables(plK, M, MersenneTwister(2))
        tot = sum(nsites(plK, f) for f in plK.fams)
        @printf("  K=%d: redraw dropped %d of %d sites\n", k, drop1, tot)
        @test drop1 <= 0.05 * tot
        for f in keys(rd1)
            @test keys(rd1[f]) == keys(plK.dev[f])
            @test all(size(getfield(rd1[f], x)) == size(getfield(plK.dev[f], x)) for x in keys(rd1[f]) if getfield(rd1[f], x) isa AbstractArray)
            @test D.check_conflicts(f, h1[f])[1] && D.check_conflicts(f, h2[f])[1]
            @test all(getfield(rd1[f], x) == getfield(rd1b[f], x) for x in keys(rd1[f]))
        end
    end
end

@testset "incremental = global after a sweep on the larger count (arrays)" begin
    plK = D.plan(M, S, P.βv; families=(:xloc, :sxpair), cls=cls, cells=ci, rng=MersenneTwister(11), sparse_pack=24)
    st, g = deepcopy(plK.st), D.guard_zeros(C, length(plK.fams))
    st, g = D.run_sweeps_g(st, g, plK.cp, plK.sp, plK.k, plK.dev, 1, MersenneTwister(5), Val(plK.fams))
    moved = count(st.ω .!= plK.st.ω) + count(st.θ .!= plK.st.θ)
    Sh = deepcopy(S)
    rc = D.unflat!(Sh, st)
    rb, parts = D.cost_parts(M, Sh)
    d = maximum(abs.(rb .- rc))
    @printf("  %d entries moved (%s); r cache against rebuild: %.2e MW; guard sites %s\n", moved, join(plK.fams, ", "), d, string(Int.(vec(sum(g; dims=(1, 3))))))
    @test moved > 0 && d < 1e-6 * max(1.0, maximum(abs.(rb)))
end

if get(ENV, "COMPILE", "0") == "1"
    using Reactant
    Reactant.set_default_backend("cpu")
    @testset "compiled = arrays on the larger count (one family)" begin
        f = :xloc
        plK = D.plan(M, S, P.βv; families=(f,), cls=cls, cells=ci, rng=MersenneTwister(11), sparse_pack=24, bmax=Dict(f => 60))
        rounds = NamedTuple{(f,)}((plK.sched[f][1:min(2, end)],))                 # two rounds of the larger count's schedule
        tabs = NamedTuple{(f,)}((D.device_table(plK, f, D.host_table(f, plK.tp, rounds[f])),))
        B, R = size(tabs[f].on)
        weyl(n, off) = [mod(0.5 + (off + k) * 0.6180339887498949, 1.0) for k in 1:n]
        U = NamedTuple{(f,)}((reshape(weyl(C * B * 3 * R, 0), C, B, 3, R),))
        fv = Val((f,))
        stJ = D.run_rounds(plK.st, plK.cp, plK.sp, plK.k, tabs, 1, nothing, U, fv)
        runU(st, cp, sp, k, tabs, U) = D.run_rounds(st, cp, sp, k, tabs, 1, nothing, U, fv)
        a = map(Reactant.to_rarray, (plK.st, plK.cp, plK.sp, plK.k, tabs, U))
        fc = Reactant.@compile runU(a...)
        o = fc(a...)
        worst = maximum(maximum(abs.(Array(getfield(o, x)) .- getfield(stJ, x))) / max(maximum(abs.(getfield(stJ, x))), 1.0) for x in (:θ, :ω, :uc, :e, :u, :r))
        @printf("  :xloc, %d rounds × %d sites: compiled against arrays %.1e\n", R, B, worst)
        @test worst <= 1e-10
    end
end
