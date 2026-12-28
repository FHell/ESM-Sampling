# 33 §33.10: the solves of the search for the centre (barrier/src/volumetric.jl) with the coarse space of the rounds. The search runs as built; at some of its matrices one solve each with other preconditioners.
#   julia --project=. -t 32 theory/scripts/check_centre_coarse.jl PROBLEM.jls [acc=5e-2] [every=10] [arms=hops,hops+zones:16,blocks+zones:16,...] [zones=16] [most=2000] [passes=1] [whole=16+64]
# whole=Z+M: afterwards the whole search again: from the start hops with Z zones, after the plain centre blocks by coupling, Z zones and M own labels, all chosen there once; the solves may end after 2 quiet iterations in place of 5. Then the first pass from other prices.
# An arm: hops (blocks of 4 neighbouring nodes, as built) or blocks (by coupling at this matrix, at most 16 stores), then +zones:Z (split labels), +own:M (M stores with labels of their own, from the slow directions of the arm before it), +tiny.
# In conjugate gradients the squared error after i iterations is the sum of the later gains; so one long solve gives the iterations to every accuracy. Nothing is written but the output.
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics; const BR = Barrier; BLAS.set_num_threads(1)
BR.first_guess!(z, V::BR.Centring, R) = V.K !== nothing && V.K.coarse !== nothing && (BR.precondition!(z, V.K, V.C, R; start=true); true)
"iterations until the error in the norm of the matrix is below e times the solution's; e0: energy of the start from the coarse space"
function needed(g, e0, e)
    rest = reverse(cumsum(reverse(g))); all_ = e0 + rest[1]; i = findfirst(<(e^2 * all_), rest); return i === nothing ? length(g) : i - 1
end
"stores by their share in the slow directions of n iterations (as `slow_stores` in cg.jl, for the matrix of V)"
function slow(V, b; n=90, below=0.1, most=40)
    K, C, nt = V.K, V.C, V.n; lp = K.lp; T = lp.T; ns = length(K.stores); R = copy(b); z, q, Aq = zero(b), zero(b), zeros(length(V.h)); rz = 0.0; al, be, Z = Float64[], Float64[], Matrix{Float32}[]
    if BR.first_guess!(z, V, R); BR.rows!(Aq, V.B, z, nt); Aq .*= V.h; BR.columns!(q, V.B, Aq, nt); R .-= q; q .= 0; end
    for i in 1:n
        BR.approx!(z, V, R); new = dot(z, R); new > 0 || break; b_ = i == 1 ? 0.0 : new / rz; rz = new; q .= z .+ b_ .* q; BR.rows!(Aq, V.B, q, nt); a = rz / sum(V.h .* Aq .^ 2); Aq .*= V.h
        push!(al, a); push!(be, b_); push!(Z, [Float32((-1)^i * z[BR.level_at(lp, s, t)] / sqrt(new)) for s in K.stores, t in 1:T]); BR.columns!(z, V.B, Aq, nt); R .-= a .* z
    end
    m = length(al); e = eigen(SymTridiagonal([1 / al[i] + (i > 1 ? be[i] / al[i-1] : 0.0) for i in 1:m], [sqrt(be[i+1]) / al[i] for i in 1:m-1])); own = BR.own_energies(K); J = zeros(ns); v = min(most, max(1, count(<(below), e.values)))
    for j in 1:v; X = zeros(Float32, ns, T); for i in 1:m; axpy!(Float32(e.vectors[i, j]), Z[i], X); end; p = [sum(own[s, t] * Float64(X[s, t] - X[s, mod1(t + 1, T)])^2 for t in 1:T) for s in 1:ns]; J .+= p ./ sum(p); end
    return K.stores[sortperm(J; rev=true)], v, e.values[1]
end
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[2:end]); d = deserialize(a[1]); R = BR.real_system(d; burn=false); sys = BR.straight(R.sys); P = BR.weigh(sys, "zero"); t0 = time(); num(k, v) = parse(typeof(v), get(o, k, string(v)))
    C = BR.Chain(BR.LocalPlan(sys, P), BR.from_device(R, d.states[1], 1; inner=0.02); k=1, ntask=Threads.nthreads()); acc = num("acc", 5e-2); V = BR.Centring(C, sys; region=4, rel=acc, lag=5); K0 = V.K; pl = V.C.pl; T = C.loc.lp.T
    @printf("%s: %d coordinates, %d limits, %d steps of the year, %d stores; set up in %.0f s\n", basename(a[1]), length(C.x), length(C.u), T, length(sys.lines), time() - t0); every = num("every", 10); kept = []; count_ = Ref(0); pass = Ref(0); at = Ref(1); t0 = time()
    function step(i, z)
        i == 1 && count_[] > 0 && (pass[] += 1); count_[] += 1; its = sum(V.its[at[]:end]); n = length(V.its) - at[] + 1; at[] = length(V.its) + 1
        now = mean(z.s .* z.p); keep = i % every == 0 || pass[] > 0 && i == 2; keep && push!(kept, (; name="pass $(pass[]), step $i", s=copy(z.s), p=copy(z.p), u=copy(z.u), now)); @printf("   pass %d, step %3d: way %.2g %.2g, A'p = c to %.1e, mean product %.3g, %d solves, %d iterations; %.0f s%s\n", pass[], i, z.ap, z.ad, z.dual, now, n, its, time() - t0, keep ? "  *" : ""); flush(stdout)
    end
    y = BR.volumetric(V, copy(C.x); e=0.35, passes=num("passes", 1), step); @printf("search as built: steps %s, %d solves, %d iterations, %.0f s (matrices %.0f, solves %.0f)\n\n", y.steps, length(V.its), sum(V.its), time() - t0, V.time...); V.most = num("most", 2000); n, m = length(C.x), length(C.u)
    @printf("%-20s %-28s | %-23s | %s\n", "matrix", "preconditioner", "its to 5, 1, 0.1 %", "seconds: set-up, one iteration")
    for S in kept
        h = S.p ./ S.s; e = max(1.0, 0.1S.now) ./ S.s .- h .* (S.u .- S.s); b = zeros(n); BR.columns!(b, V.B, e, V.n); b .-= pl.bc; stores = Int[]; lists = nothing
        for arm in split(get(o, "arms", "hops,hops+zones:16,blocks,blocks+zones:16,blocks+zones:16+own:64"), ",")
            w = split(arm, "+"); f = Dict(split(x, ":")[1] => (occursin(":", x) ? parse(Int, split(x, ":")[2]) : 1) for x in w[2:end]); Z = get(f, "zones", 0); M = get(f, "own", 0); tiny = haskey(f, "tiny")
            if w[1] == "blocks" && lists === nothing; V.K = K0; BR.matrix!(V, h); lists = BR.merge_blocks(BR.coupling(K0, C, zeros(0, 0), T <= 200 ? (1:T) : (1:T÷100:T); half=true), 16; least=0.002); println("   ", BR.block_line(lists)[1:min(end, 100)]); end
            K = w[1] == "hops" && Z == 0 ? K0 : BR.Cheap(C, sys, w[1] == "hops" ? 4 : lists; zones=Z, dense=48, tiny, soft=tiny, split=Z > 0, few=16, sums=true, zsums=Z > 0, forces=Z > 0, alone=M > 0 ? stores[1:M] : Int[]); V.K = K; V.time .= 0; BR.matrix!(V, h); ts = V.time[1]
            V.time .= 0; g = Float64[]; x = BR.solve(V, b; tol=0.0, rel=1e-4, gains=g); all_ = dot(x, b); e0 = max(0.0, all_ - sum(g))
            @printf("%-20s %-28s | %5d %5d %5d%s | %6.2f %7.4f   labels %d, steps again %d\n", S.name, arm, (needed(g, e0, r) for r in (0.05, 0.01, 0.001))..., length(g) >= V.most ? " not solved" : "", ts, V.time[2] / max(1, length(g)), K.coarse === nothing ? 0 : K.coarse.r, K.again[1])
            Z > 0 && M == 0 && any(startswith("blocks+zones:$Z+own"), split(get(o, "arms", "own"), ",")) && (q = slow(V, b); stores = q[1]; @printf("%-20s %d slow directions, smallest value %.4f\n", "", q[2], q[3])); flush(stdout)
        end
    end
    haskey(o, "whole") || return; Z, M = parse.(Int, split(o["whole"], "+")); V2 = BR.Centring(C, sys; region=4, rel=acc, lag=2); K1 = V2.K = BR.Cheap(C, sys, 4; zones=Z, dense=48, split=true, few=16, sums=true, zsums=true, forces=true)
    function choose(i, q, _, _)
        i == 0 || return; t1 = time(); its = length(V2.its); h = q.p ./ q.u; V2.K = K1; BR.matrix!(V2, h); lists = BR.merge_blocks(BR.coupling(K1, C, zeros(0, 0), T <= 200 ? (1:T) : (1:T÷100:T); half=true), 16; least=0.002); make(alone) = BR.Cheap(C, sys, lists; zones=Z, dense=48, split=true, few=16, sums=true, zsums=true, forces=true, alone)
        V2.K = make(Int[]); BR.matrix!(V2, h); b = zeros(n); BR.columns!(b, V2.B, sqrt.(h) .* randn(m), V2.n); v = slow(V2, b); V2.K = make(v[1][1:M]); @printf("   plain centre: %d solves, %d iterations, %.0f s; chosen in %.0f s: %s, labels %d, slow directions %d from %.4f\n", its, sum(V2.its), t1 - t0, time() - t1, BR.block_line(lists)[1:min(end, 60)], V2.K.coarse.r, v[2], v[3]); flush(stdout)
    end
    t0 = time(); y2 = BR.volumetric(V2, copy(C.x); e=0.35, passes=num("passes", 1), show=choose); q = y2.u ./ y.u
    @printf("search with coarse space: steps %s, %d solves, %d iterations, %.0f s (matrices %.0f, solves %.0f); distances against the first: 1 %% to 99 %%: %.3f to %.3f\n", y2.steps, length(V2.its), sum(V2.its), time() - t0, V2.time..., quantile(q, 0.01), quantile(q, 0.99))
    w, c = y.w, y.plain
    for (name, p) in (("the old prices", c.p), ("w / u", w ./ c.u), ("sqrt(w) / u", sqrt.(w) ./ c.u), ("max(w, 0.1) / u", max.(w, 0.1) ./ c.u))
        num("passes", 1) == 1 || break; n0 = length(V2.its); z = BR.weighted_centre(V2, w, c.x, c.u, p; tol=0.3, dual=0.01, most=100); @printf("first pass from %-16s: %d steps%s, %d iterations\n", name, z.steps, z.ok ? "" : " NOT REACHED", sum(V2.its[n0+1:end])); flush(stdout)
    end
    num("passes", 1) == 1 || return; n0 = length(V2.its); z = BR.weighted_centre(V2, sqrt.(w), c.x, c.u, c.p; tol=1.0, dual=0.05, most=100); z2 = BR.weighted_centre(V2, w, z.x, z.u, z.p; tol=0.3, dual=0.01, most=100); @printf("first pass by way of sqrt(w)   : %d + %d steps, %d iterations\n", z.steps, z2.steps, sum(V2.its[n0+1:end]))
end
main(ARGS)
