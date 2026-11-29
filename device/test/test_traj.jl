# The trajectory family `:traj` (device/src/traj.jl; docs/system/moves/storage.md, "Trajectory move"; docs/valley.md),
# device testing order steps 1–2. Deterministic, no statistics.
#   1. sites: one per long storage unit with a follower (a dispatchable without commitment at its node, the highest
#      marginal cost), rounds conflict-free (one unit per node);
#   2. arrays: one sweep of `run_rounds_g` with given uniforms equals `ehmm_apply!` (the array ground truth, ehmm.jl)
#      of every site in round order with the same cut, lattice step, pool positions and backward draws;
#   3. compiled (Reactant CPU backend) = arrays on the same uniforms (state, guards); the memory-lean form: no array of the
#      optimised program holds the step potentials of all instants (the largest at most 4 C·B·T·K elements);
#   4. with other families (FAMILIES_FAST, :slevel, :slong, :traj) on given uniforms: the grouped programs equal the
#      single sweep on arrays bitwise, and compiled equal the arrays to round-off; the guard counter equal;
#   5. off by default: `device_families` without `traj` has no :traj (with it, :traj after :slevel), and the uniforms
#      of every other family keep their (C, B, 3) shape.
# Set-up: `setup40` (configs/haar_poc.toml: 40 nodes × 6 h), no losses and lossy links, no commitment, 3 chains; pool size
# TRAJ_K (default 8; the campaign's 64 with TRAJ_K=64).
# TRAJ_DAILY=1: 40 × 24 h instead (the campaign's T = 365; with TRAJ_K=64 the campaign's shapes).
# Run: cd device && nice -n 19 julia --project=. -t 4 test/test_traj.jl   (COMPILE=0: arrays only)
include("setup40.jl")
using Test, LinearAlgebra
const COMPILE = get(ENV, "COMPILE", "1") != "0"
COMPILE && Reactant.set_default_backend("cpu")
const TK = parse(Int, get(ENV, "TRAJ_K", "8"))

weylu(n, off) = [mod(0.5 + (off + k) * 0.6180339887498949, 1.0) for k in 1:n]
"Given uniforms of a plan's families (their `udims`), one sweep."
function given_u(fams, tabs, C; off=0)
    NamedTuple{Tuple(fams)}(Tuple(begin
        B, R = size(tabs[f].on)
        D_ = D.traj_udim(size(get(tabs[f], :ce, zeros(1, 1)), 2))
        d = f === :traj ? D_ : 3
        reshape(weylu(C * B * d * R, 17 * i + off), C, B, d, R)
    end for (i, f) in enumerate(fams)))
end
maxrel(a::D.FlatState, b::D.FlatState) = maximum(maximum(abs.(getfield(a, f) .- getfield(b, f)); init=0.0) /
                                                  max(maximum(abs.(getfield(b, f)); init=0.0), 1.0) for f in (:θ, :ω, :uc, :e, :u, :r))
host(s) = D.FlatState(map(Array, (s.θ, s.ω, s.uc, s.e, s.u, s.r))...)

@testset "traj" begin
    lv = get(ENV, "TRAJ_DAILY", "0") == "1" ? [(10, 24), (40, 24)] : nothing     # TRAJ_DAILY=1: 40 × 24 h (the campaign's T)
    P, M, ix, S, ss = setup40(; C=3, losses=false, link_losses=false, uc=String[], levels=lv)
    C, T, N = size(S.e, 1), M.T, M.N
    Us, Ug = size(S.e, 3), size(S.ω, 3)
    β = P.βv
    sp, cp, k, st0 = D.static_params(M), D.chain_params(M, S), D.consts(M, β), D.flat_state(M, S)
    tp = D.topo(M; ctx=D.sched_ctx(; families=(:traj,), traj_k=TK))
    rounds = D.family_rounds(Val(:traj), tp, M, D.tclasses(T), MersenneTwister(1))
    ht = D.host_table(:traj, tp, rounds)
    tab = D.device_table(:traj, ht, tp)
    tabs = (traj=tab,)
    println("traj: T = $T, K = $TK, rounds ", length(rounds), ", sites ", sum(length.(rounds)), " (",
            join(["$(P.E.stors[ix.sidx[s][1]].carrier)→$(P.E.gens[ix.gidx[g][1]].carrier)" for r in rounds for (s, g) in r], ", "), ")")

    @testset "sites and rounds" begin
        @test !isempty(rounds)
        @test D.check_conflicts(:traj, ht)[1]
        for r in rounds, (s, g) in r
            @test M.sh[s] >= tp.ctx.slong_hours && M.guc[g] == 0 && tp.gnode[g] == tp.snode[s]
            @test M.gmc[g] == maximum(M.gmc[q] for q in tp.nodegens[tp.snode[s]] if M.guc[q] == 0 && M.ghi[q] > 0)
        end
        @test all(length(unique(tp.snode[s] for (s, _) in r)) == length(r) for r in rounds)
    end

    B, R = size(tab.on)
    U = given_u((:traj,), tabs, C)
    g0 = D.guard_zeros(C, 1)
    stA, gA = D.run_rounds_g(deepcopy(st0), g0, cp, sp, k, tabs, 1, nothing, U, Val((:traj,)))

    @testset "arrays = ehmm_apply! (the ground truth)" begin
        e = copy(reshape(st0.e, C, T, Us)); ω = copy(reshape(st0.ω, C, T, Ug)); r = copy(reshape(st0.r, C, T, N))
        ks = Array(cp.ks); kg = D.capacities(M, Array(S.kg), M.glo, M.ghi, M.gkfix, M.ginv, M.gcap)[1]
        hl = collect(tp.ctx.traj_steps); nL = length(hl)
        moved = 0
        for rr in 1:R, b in 1:B
            ht.on[b, rr] > 0 || continue
            s, g, n = ht.s[b, rr], ht.g[b, rr], ht.n[b, rr]
            u = U.traj[:, b, :, rr]
            τ = 1 + floor(Int, u[1, 1] * T)
            l = 1 + floor(Int, u[1, 2] * nL)
            hE = hl[l] .* min.(ks[:, s], cp.κg[:, g]) .* M.Δt
            res = D.ehmm_apply!(e, ω, r, M, ks, kg, D.EhmmSite(s, g, n, τ, hE), β, u[:, 3:T+2], u[:, T+3:2T+2]; K=TK)
            moved += sum(res.moved)
        end
        stG = D.FlatState(st0.θ, reshape(ω, C, T * Ug), st0.uc, reshape(e, C, T * Us), st0.u, reshape(r, C, T * N))
        d = maxrel(stA, stG)
        println("  arrays against ehmm_apply!: max relative difference $(d); instants moved $moved")
        @test d < 1e-10
        @test moved > 0
        @test gA == g0                                                     # no guard can hold a site
        r1, _ = D.cost_parts(M, (S1 = deepcopy(S); D.unflat!(S1, stA); S1))
        @test maximum(abs.(D.flat2(r1) .- stA.r)) < 1e-6                   # the residual cache
    end

    if COMPILE
        @testset "compiled = arrays (one family)" begin
            R_ = Reactant.to_rarray
            runU(st, g, cp, sp, k, tabs, U) = D.run_rounds_g(st, g, cp, sp, k, tabs, 1, nothing, U, Val((:traj,)))
            args = (R_(deepcopy(st0)), R_(g0), R_(cp), R_(sp), R_(k), R_(tabs), R_(U))
            tc = @elapsed f = D.ftcompile(() -> Reactant.@compile runU(args...))
            o, gC = f(args...)
            d = maxrel(host(o), stA)
            println("  compiled: compile $(round(tc; digits=0)) s, max relative |compiled − arrays| $d")
            @test d < 1e-8
            @test Array(gC) == gA
            # memory-lean: no array of the optimised program holds the step potentials of all instants (C·B·K²·(T−1)
            # elements); the largest is of the order of the forward messages C·B·T·K
            hlo = string(Reactant.@code_hlo optimize = true runU(args...))
            big = 0
            for mm in eachmatch(r"tensor<((?:\d+x)+)f(?:64|32)>", hlo)
                big = max(big, prod(parse.(Int, split(mm.captures[1], "x"; keepempty=false))))
            end
            println("  largest array of the optimised program: $big elements (C·B·T·K = $(C * B * T * TK), C·B·K²·(T−1) = $(C * B * TK^2 * (T - 1)))")
            @test big <= 4 * C * B * T * TK
            @test big < C * B * TK^2 * (T - 1)
        end
    end

    @testset "with other families: grouped = single (arrays), compiled = arrays" begin
        fams0 = (D.FAMILIES_FAST..., :slevel, :slong, :traj)
        pl = D.plan(M, S, β; families=fams0, rng=MersenneTwister(3), traj_k=TK)
        fams = collect(pl.fams); nf = length(fams)
        @test :traj in fams
        U2 = given_u(fams, pl.dev, C; off=5)
        mkg() = D.guard_zeros(C, nf)
        st1, g1 = D.run_rounds_g(deepcopy(pl.st), mkg(), pl.cp, pl.sp, pl.k, pl.dev, 1, nothing, U2, Val(Tuple(fams)))
        st2, g2 = deepcopy(pl.st), mkg()
        groups = D.sweep_groups(fams, 3)
        for r in groups
            st2, g2 = D.run_group_g(st2, g2, pl.cp, pl.sp, pl.k, pl.dev, nothing, U2, Val(Tuple(fams[r])), Val(Tuple(r)), Val(nf))
        end
        @test all(getfield(st1, f) == getfield(st2, f) for f in (:θ, :ω, :uc, :e, :u, :r)) && g1 == g2
        @test st1.e != pl.st.e
        if COMPILE
            R_ = Reactant.to_rarray
            cpd, spd, kd, tabsd, Ud = R_(pl.cp), R_(pl.sp), R_(pl.k), R_(pl.dev), R_(U2)
            stC, gC = R_(deepcopy(pl.st)), R_(mkg())
            for r in groups
                gv, iv, nv = Val(Tuple(fams[r])), Val(Tuple(r)), Val(nf)
                gpU(st, g, cp, sp, k, tabs, U) = D.run_group_g(st, g, cp, sp, k, tabs, nothing, U, gv, iv, nv)
                f = D.ftcompile(() -> Reactant.@compile gpU(stC, gC, cpd, spd, kd, tabsd, Ud))
                stC, gC = f(stC, gC, cpd, spd, kd, tabsd, Ud)
            end
            d = maxrel(host(stC), st1)
            println("  ", join(string.(fams), " "), ": $(length(groups)) programs, max relative |compiled − arrays| $d; guards ",
                    Int.(vec(sum(g1; dims=(1, 2)))))
            @test d < 1e-8
            @test Array(gC) == g1
        end
    end

    @testset "off by default" begin
        cfg = ML.load_config(joinpath(@__DIR__, "..", "..", "configs", "haar_poc.toml"))
        @test cfg.storage_traj == false
        LM = ML.LocalModel(P, ML.nlevels(P) - 1)
        ci = D.cell_info(P, LM, ix)
        f0 = D.device_families(M, ci)
        f1 = D.device_families(M, ci; traj=true)
        @test !(:traj in f0)
        @test :traj in f1 && findfirst(==(:traj), f1) == findfirst(==(:slevel), f1) + 1
        @test Tuple(filter(!=(:traj), collect(f1))) == f0
        for f in (:gen0, :soc, :theta, :slong, :slevel)
            @test D.udims(Val(f), C, 7, (on=zeros(7, 2),)) == Val((C, 7, 3))
        end
    end
end
