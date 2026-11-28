# The space-time transport hierarchy (`:stxs{K}`, `:stxf{K}`; docs/st_hierarchy.md), on Julia arrays (device
# testing order, step 1). Deterministic, no statistics.
#   (kinds :S, :F, :SF and the slack exchange :X, `:stxx{K}`; both follower charts / orientations)
#   1. geometry: the time blocks partition the year at every depth (first half ⌊n/2⌋, as PathHaar), the tent
#      (0 at both ends, 1 at the middle instant); the angle profile ψ of every contrast of the node tree
#      gives the injection pattern φ on the grounded parts of the cell and a zero-sum leak on its ring (L ψ); the line
#      listings of an :F site sum to zero per step, those of an :SF site cancel the storage's nominal injection
#      at its storage slots of grounded parts; the :S, :X cells of one class and level are nested or disjoint; every site in the
#      bucket of its slot count; both charts per site;
#   2. rounds: every family's rounds (sampled sites) conflict-free (`check_conflicts`), no shared slot;
#   3. exactness of NS sites of every family and chart (`check_exact!` on the line's region, exact_lib.jl):
#      incremental = global (the residual cache the global residual), reversibility (the same kinks at s(t),
#      the shifted potential, inverse Jacobians, −t returns), the potential linear between the slope-jump
#      points, the exact draw (dense and slope-jump forms agree, the inverse CDF of an independent
#      integration restricted to the hard bounds of the chart); a do_round of a round with given uniforms:
#      the drawn t inside the bounds, the committed state's residual cache the global residual.
# Set-up: `setup40` (configs/haar_poc.toml: 40 nodes × 6 h), no line losses and lossy links, no commitment, 3 chains.
# Run: cd device && nice -n 19 julia --project=. -t 4 test/test_stx.jl   (NS sites per family, default 3;
# PARTS=geometry: only check 1; FAMS: comma-separated family list, default every family up to 512 slots and one larger of each layout)
include("setup40.jl")
include("helpers.jl")
using Test, LinearAlgebra
include("exact_lib.jl")

const NS = parse(Int, get(ENV, "NS", "3"))

"Nodes of the cell P in a part (connected by lines inside P) that a line to the outside grounds."
function grounded_nodes(tp, P)
    inP = Set(P)
    parent = Dict(n => n for n in P)
    find(i) = (while parent[i] != i; i = parent[i]; end; i)
    for e in eachindex(tp.ebus0)
        a, b = tp.ebus0[e], tp.ebus1[e]
        (a in inP && b in inP) && (ra = find(a); rb = find(b); ra != rb && (parent[ra] = rb))
    end
    g = Set{Int}()
    for e in eachindex(tp.ebus0)
        a, b = tp.ebus0[e], tp.ebus1[e]
        (a in inP) != (b in inP) && push!(g, find(a in inP ? a : b))
    end
    return Set(n for n in P if find(n) in g)
end

@testset "stx" begin
    P, M, ix, S, ss = setup40(; C=3, losses=false, link_losses=false, uc=String[])
    kg1 = D.capacities(M, Array(S.kg), M.glo, M.ghi, M.gkfix, M.ginv, M.gcap)[1][1, :]
    ks1 = D.capacities(M, Array(S.ks), M.slo, M.shi, M.skfix, M.sinv, M.scap)[1][1, :]
    sites = D.stx_sites(P, M, ix, kg1, ks1; kinds=(:S, :F, :SF, :X))
    tp = D.topo(M; ctx=D.sched_ctx(; sources=(stx=sites,)))
    T, N = M.T, M.N
    sp, cp, k, st = D.static_params(M), D.chain_params(M, S), D.consts(M, P.βv), D.flat_state(M, S)
    println("stx: T = $T, N = $N, $(length(sites)) sites (", join(["$kd $(count(s -> s.kind == kd, sites))" for kd in (:S, :F, :SF, :X)], ", "),
            "), families ", D.stx_families(sites))

    @testset "geometry" begin
        bl = D.time_blocks(T)
        for d in 0:maximum(b.depth for b in bl)
            steps = sort(reduce(vcat, [b.steps for b in bl if b.depth == d]; init=Int[]))
            leaves = sort(reduce(vcat, [b.steps for b in bl if b.depth < d && b.n2 == 0]; init=Int[]))
            @test sort(vcat(steps, leaves)) == collect(1:T)                   # depth d and the leaves above it partition the year
        end
        @test all(b -> b.n2 == 0 || b.n1 == length(b.steps) ÷ 2, bl)
        @test D.tentv(0, 3, 4) == 0 && D.tentv(3, 3, 4) == 1 && D.tentv(7, 3, 4) == 0
        Lb = M.Dl * Diagonal(M.lb) * M.Dl'
        U, counts, _ = ML.haar_basis(P.E.parts, collect(1:N); edges=ML.transfer_edges(P.E.sys))
        for j in counts[1]+1:size(U, 2)
            Pc = findall(!iszero, U[:, j])
            φ = zeros(N); φ[Pc] .= U[Pc, j]
            ψ = D.stx_psi(M, Pc, φ)
            x = Lb * ψ
            out = setdiff(1:N, Pc)
            @test all(iszero, ψ[out])
            @test abs(sum(x)) <= 1e-9 * max(1.0, maximum(abs, x))                # the leak is zero in sum
            gn = collect(grounded_nodes(tp, Pc))                                 # φ holds where a line grounds the part
            isempty(gn) || @test maximum(abs.(x[gn] .- φ[gn])) <= 1e-8 * maximum(abs, φ)
        end
        nbad = Dict(:bucket => 0, :cancel => 0, :zerosum => 0, :tent => 0)       # one test per check over all sites
        for s in sites
            (D.nslots(s) <= D.stx_bucket(D.nslots(s)) <= max(2, 4 * D.nslots(s))) || (nbad[:bucket] += 1)
            if s.kind in (:F, :SF)                                                 # injection of the line listings per slot
                inj = Dict{Tuple{Int,Int},Float64}()
                gn = s.kind === :SF ? grounded_nodes(tp, s.nodes) : Set{Int}()
                for j in 1:D.nslots(s)
                    inj[(s.node[j], s.step[j])] = sum(s.ldf[j]; init=0.0)
                    if s.unit[j] > 0 && s.node[j] in gn     # :SF storage slot of a grounded part: the flows cancel the storage
                        κs = ks1[s.unit[j]] * M.sh[s.unit[j]] / M.Δt    # (on a part no line grounds φ is made zero-sum: the followers take it)
                        abs(inj[(s.node[j], s.step[j])] + κs * (s.ae1[j] - s.ae[j])) <= 1e-8 * max(1.0, κs) || (nbad[:cancel] += 1)
                    end
                end
                sc = max(1.0, maximum(abs, values(inj)))
                for τ in unique(s.step)                                            # zero in sum per step (flows only move energy)
                    abs(sum(v for ((n, t), v) in inj if t == τ)) <= 1e-8 * sc || (nbad[:zerosum] += 1)
                end
            end
            if s.kind in (:S, :SF)                                                 # the tent of every storage unit: 0 at the ends
                for u in unique(filter(>(0), s.unit))
                    js = findall(==(u), s.unit)
                    (s.ae[js[1]] == 0.0 && s.ae1[js[end]] == 0.0 && maximum(s.ae1[js]) ≈ 1.0) || (nbad[:tent] += 1)
                end
            end
        end
        println("geometry violations: ", nbad)
        @test all(==(0), values(nbad))
        cellsets = Dict{Any,Set{Vector{Int}}}()                                    # :S, :X cells of a class and level: a tree
        for s in sites                                                             # (nested or disjoint: a level's bisections nest)
            s.kind in (:S, :X) || continue
            thr = min(length(s.win) * M.Δt / 4, 24.0)                              # one tree per eligibility threshold of the window
            push!(get!(cellsets, (s.kind, s.cls, s.sb, thr), Set{Vector{Int}}()), sort(s.nodes))
        end
        @test all(cs -> all(a == b || isempty(intersect(a, b)) || issubset(a, b) || issubset(b, a) for a in cs, b in cs), values(cellsets))
        @test count(s -> s.chart == 0, sites) == count(s -> s.chart == 1, sites)
    end

    get(ENV, "PARTS", "all") == "geometry" && return
    fams = haskey(ENV, "FAMS") ? Symbol.(split(ENV["FAMS"], ",")) :
           [f for f in D.stx_families(sites) if D.stxinfo(f).K <= 512 ||
            D.stxinfo(f).K == minimum(D.stxinfo(g).K for g in D.stx_families(sites)
                                      if (D.stxinfo(g).lines, D.stxinfo(g).slack) == (D.stxinfo(f).lines, D.stxinfo(f).slack) && D.stxinfo(g).K > 512)]
    rng = MersenneTwister(11)
    @testset "rounds and exactness: $f" for f in fams
        ids = [i for i in eachindex(sites) if D.stxsym(sites[i]) == f]
        # sampled sites of both charts and every kind of the family
        pick = Int[]
        for kd in (:S, :F, :SF, :X), c in 0:1
            cand = [i for i in ids if sites[i].kind == kd && sites[i].chart == c]
            isempty(cand) || append!(pick, cand[randperm(rng, length(cand))[1:min(NS, length(cand))]])
        end
        rounds = D.stx_pack(sites, sort(pick), N, T)
        ok, nbad = D.check_conflicts(f, D.host_table(f, tp, rounds))
        @test ok
        for rd in rounds[1:min(2, end)]
            tab = jtab(f, tp, [rd])
            ws = Dict{Symbol,Float64}()
            check_exact!(ws, f, tab, S, st, M, cp, sp, k; tvals=(-0.25, -0.04, 0.015, 0.1, 0.3), draw=true, inbounds=true)
            # one round with given uniforms: t inside the region, the residual cache after the commit
            B = size(tab.on, 1)
            U = reshape(weyl(3 * B * 3, 7), 3, B, 3)
            st2, t, g = D.do_round(Val(f), st, cp, sp, k, tab, 1, U)
            tb, _ = D.build(Val(f), st, cp, sp, tab, 1, k)
            lim = D.linelim(tb)
            @test all((t .>= lim.lo .- 1e-12) .& (t .<= lim.hi .+ 1e-12))
            _, rd2 = op_of(M, S, st2)
            @test rd2 <= 1e-6 * max(1.0, maximum(abs.(st.r)))
            println(f, ": ", length(rd), " sites (", join(["$(sites[x[1]].kind)$(sites[x[1]].chart)" for x in rd], " "), "), ",
                    join(["$kk=$(round(v; sigdigits=3))" for (kk, v) in sort(collect(ws))], " "), "; moved ", count(t .!= 0.0), "/", length(t))
        end
    end
end
