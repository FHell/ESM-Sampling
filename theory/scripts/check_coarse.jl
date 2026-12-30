# X70 (37 par. 37.3): the noise of the exact rounds by weeks, and what the force of a year with means over f steps misses, along recorded capacities.
#   julia --project=. -t 32 theory/scripts/check_coarse.jl DATA.jls RECORD.jls FACTOR ZONES BLOCKS STEPS(a,b,..) COARSE(3,24) ROUNDS [SAVE.jls]
# Coarse year: demand and availability averaged over f steps, dt f times as long, beta / f, r f: the slack of the whole year, the capacities' temperature and the price sums stay the same. Its start is the mean of the fine centre, strictly inside because every limit is linear.
# Forces in widths, as check_weeks.jl.
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Printf, Statistics, LinearAlgebra, SparseArrays; const BR = Barrier; BLAS.set_num_threads(1); include(joinpath(@__DIR__, "curve.jl"));
q = deserialize(ARGS[2]); d1 = deserialize(ARGS[1]); d1 = merge(d1, (; beta=parse(Float64, ARGS[3]) .* d1.beta)); ZONES, NB = parse.(Int, ARGS[4:5]); STEPS = parse.(Int, split(ARGS[6], ",")); COARSE = parse.(Int, split(ARGS[7], ",")); ROUNDS = parse(Int, ARGS[8])
c0 = max.(q.state.kap, 2e-3); D = q.widths[end][2]; W_ = haskey(q.law, :wall) ? q.law.wall : q.law.w; car = [z.carrier for z in q.caps]; kinds = unique(car); n = length(car)
means(v, f) = vec(mean(reshape(v, f, :); dims=1))
function coarse(d, f)
    f == 1 && return d; T = d.T ÷ f; T * f == d.T || error("$(d.T) steps by $f"); dn = zeros(1, T, d.N); for i in 1:d.N; dn[1, :, i] .= means(d.dnet[1, :, i], f); end
    gens = [merge(g, (; avail=means(g.avail, f))) for g in d.free.gens]; load = reduce(vcat, [means(d.free.load[i, :], f)' for i in 1:d.N]); return merge(d, (; T, dt=d.dt * f, dnet=dn, beta=d.beta ./ f, free=merge(d.free, (; gens, load))))
end
function build(f, x0)      # x0(F): a point strictly inside, order of the polytope
    F = BR.free_dispatch(coarse(d1, f), c0); L = BR.LongSteps(F, f == 1 ? c0 : q.kap[:, STEPS[1]], x0(F); r=q.set.r * f, eps=q.set.eps, gamma=q.set.gamma, k=q.set.k, alpha=q.set.alpha, tol=q.set.tol, relax=q.set.relax, calm=q.set.calm, stop=0.1, acc=5e-2, w=q.law.w, region=f == 1 ? q.blocks : 4)
    ZONES > 0 && (L.V.K = BR.Cheap(L.V.C, F.R.sys, 4; zones=ZONES, dense=48, split=true, few=16, sums=true, zsums=true, forces=true)); return (; L, F, f)
end
at!(M, c) = (z = BR.constants!(copy(M.F.a00), M.F, c); pl = M.L.G.C.pl; pl.P.a0 .= z; pl.a0 .= z[pl.lperm]); byrow(M, p) = (z = zeros(length(p)); z[M.L.G.C.pl.lperm] .= p; z)
function blocks(M, lam, c)      # price_sums by blocks, in widths
    G = zeros(n, NB); L = M.L; Threads.@threads for j in 1:n; for (A, h) in M.F.parts[j], t in eachindex(h); v = 0.0; for b in axes(A, 1); v += lam[A[b, t]]; end; top = max(L.big, L.small / (c[j] * h[t])); G[j, (t-1)*NB÷length(h)+1] += h[t] * clamp(v, -top, top); end; end
    return G .* (L.r .* D .* -expm1.(-c ./ W_))
end
function way(M, c, y); at!(M, c); empty!(M.L.V.its); t = @elapsed r = curve(M.L.V, ones(length(M.L.u)), y.x, y.s, y.p; tol=0.1, dual=0.01, most=80, even=-0.3, guard=0.25); r.ok || error("way not there"); return (; r..., G=blocks(M, byrow(M, r.p), c), t, its=sum(M.L.V.its)); end
"means over f steps of the fine point y; the level at the start of the long step, in MW x long step"
function averaged(M1, y, f, F)
    x1 = similar(y.x); x1[M1.L.G.C.pl.S.perm] .= y.x; P = BR.weigh(F.R.sys, "zero"); a = BR.constants!(copy(F.a00), F, q.kap[:, STEPS[1]]); i1, i2 = M1.F.R.idx, F.R.idx; T = size(i2.lev, 2)
    for by in (f,); x = zeros(size(P.A, 2))
        for k in (:theta, :link, :unit, :shed), t in 1:T, i in axes(i2[k], 1); i2[k][i, t] == 0 || (x[i2[k][i, t]] = mean(x1[i1[k][i, s]] for s in (t-1)*f+1:t*f)); end; for t in 1:T, i in axes(i2.lev, 1); x[i2.lev[i, t]] = x1[i1.lev[i, (t-1)*f+1]] / by; end
        u = P.A * x .+ a; @printf("start of the coarse year, levels by %g: smallest distance %.2e\n", by, minimum(u)); minimum(u) > 0 && return x; end; error("not inside")
end
show_(E) = (e = vec(sum(E; dims=2)); @sprintf("rms %.3f, largest %.2f, kinds %s", sqrt(mean(abs2, e)), maximum(abs, e), join([@sprintf("%s %.3f/%.2f", k, sqrt(mean(abs2, e[car.==k])), sum(e[car.==k]) / sqrt(count(==(k), car))) for k in kinds], ", ")))
half = size(q.force, 2)÷3:size(q.force, 2); Y = q.force[:, half] .* D; Y .-= mean(Y; dims=2); ev = eigen(Symmetric(Y * Y' ./ length(half))); g1 = ev.vectors[:, end]; @printf("stiff direction: frequency %.1f, %s\n", sqrt(ev.values[end]), join([@sprintf("%s %.2f", k, sum(abs2, g1[car.==k])) for k in kinds], ", "))
t0 = time(); M1 = build(1, F -> (pl = BR.LocalPlan(F.R.sys, BR.weigh(F.R.sys, "zero")).pl; x = similar(q.state.x); x[pl.S.perm] .= q.state.x; x)); BR.restore!(M1.L, q.state); y = (; M1.L.x, s=M1.L.u, M1.L.p); Y1 = []
for s in STEPS; global y = way(M1, q.kap[:, s], y); push!(Y1, y); @printf("fine, step %d: %d Newton steps, %d iterations, %.0f s\n", s, y.steps, y.its, y.t); flush(stdout); end
Gc = Dict(); for f in COARSE
    x0 = Ref(zeros(0)); M = build(f, F -> (x0[] = averaged(M1, Y1[1], f, F))); L = M.L; at!(M, q.kap[:, STEPS[1]]); u = similar(L.u); BR.rows!(u, L.V.B, L.x, L.V.n); u .+= L.G.C.pl.a0; z = (; x=copy(L.x), s=u, p=1 ./ u); Gs = []
    for s in STEPS; z = way(M, q.kap[:, s], z); push!(Gs, z.G); @printf("%d steps in one, step %d: %d Newton steps, %d iterations, %.0f s\n", f, s, z.steps, z.its, z.t); flush(stdout); end; Gc[f] = Gs
end
G1 = [z.G for z in Y1]; along(E) = dot(g1, vec(sum(E; dims=2))); println("\nper kind: root mean square over its capacities / sum in units of the spread of a sum of independent ones")
for f in COARSE; println("--- $f steps in one: fine minus coarse"); X = [G1[i] .- Gc[f][i] for i in eachindex(STEPS)]; for i in eachindex(STEPS); @printf("step %d: %s; along the stiff direction %.2f\n", STEPS[i], show_(X[i]), along(X[i])); end
    for i in eachindex(STEPS), j in i+1:length(STEPS); E, R = X[j] .- X[i], G1[j] .- G1[i]; @printf("after %d steps (%d to %d): the fine force changes by %s, along %.2f\n   the difference by %s, along %.2f\n", STEPS[j] - STEPS[i], STEPS[i], STEPS[j], show_(R), along(R), show_(E), along(E))
        o = sortperm(vec(sum(abs2, E; dims=1)); rev=true); for m in (3, 5, 10); b = trues(NB); b[o[1:m]] .= false; @printf("   %d weeks always fine (%s): %s, along %.2f\n", m, join(o[1:min(m, 5)], " "), show_(E[:, b]), along(E[:, b])); end; end; flush(stdout); end
keep = (; caps=q.caps, STEPS, G1, Gc, g1, D, t1=[(z.steps, z.its, z.t) for z in Y1], kap=q.kap[:, STEPS]); SAVE = length(ARGS) > 8 ? ARGS[9] : ""; SAVE == "" || serialize(SAVE, keep)      # read by check_coarse_weeks.jl
# the rounds, at the last centre
if ROUNDS > 0
    L, c = M1.L, q.kap[:, STEPS[end]]; at!(M1, c); G = L.G; L.x .= y.x; BR.rows!(L.u, L.V.B, L.x, L.V.n); L.u .+= G.C.pl.a0; L.p .= y.p; L.kap = copy(c); println("\nrounds from the centre, smallest distance $(minimum(L.u))"); BR.to_centre!(L); R = Matrix{Float64}[]; ok = 0
    t = @elapsed for i in 1:q.set.calm+ROUNDS; BR.step!(G); global ok += G.last.ok; i > q.set.calm || continue; lam = zeros(length(L.u)); lp = G.C.pl.lperm; for a in eachindex(lam); lam[lp[a]] = G.cg.e[a] / 2; end; push!(R, blocks(M1, lam, c)); end
    A = cat(R...; dims=3); SAVE == "" || serialize(SAVE, (; keep..., A, centre=y.G)); Vb = dropdims(var(A; dims=3); dims=3); T_ = dropdims(sum(A; dims=2); dims=2); vt = vec(var(T_; dims=2)); wk = vec(mean(Vb; dims=1)); w(v) = sum(sqrt, v)^2 / (NB * sum(v)); lag(l) = mean(sum((T_[:, 1:end-l] .- mean(T_; dims=2)) .* (T_[:, 1+l:end] .- mean(T_; dims=2)); dims=2) ./ (size(T_, 2) .* vt))
    @printf("%d rounds, %.1f s each, accepted %d; variance of the force in one round, mean over capacities: weeks added %.4f, whole %.4f; correlation of neighbours %.2f, two apart %.2f\n", ROUNDS, t / (q.set.calm + ROUNDS), ok, sum(wk), mean(vt), lag(1), lag(2)); o = sortperm(wk; rev=true)
    @printf("w = %.2f; weeks by variance: %s, shares %s; 80 %% in %d weeks\n", w(wk), join(o[1:5], " "), join(round.(wk[o[1:5]] ./ sum(wk); digits=2), " "), findfirst(>=(0.8), cumsum(wk[o]) ./ sum(wk)))
    for k in kinds; v = vec(mean(Vb[car.==k, :]; dims=1)); @printf("  %s: variance %.4f, w %.2f, largest week %.2f of it\n", k, sum(v), w(v), maximum(v) / sum(v)); end; a = vec(var(reshape(sum(g1 .* T_; dims=1), :))); vb = [var([dot(g1, A[:, b, i]) for i in axes(A, 3)]) for b in 1:NB]
    @printf("along the stiff direction: variance %.4f, weeks added %.4f, w %.2f, largest week %d with %.2f; centre against the mean of the rounds: %s\n", a[1], sum(vb), w(vb), argmax(vb), maximum(vb) / sum(vb), show_(dropdims(mean(A; dims=3); dims=3) .- y.G))
end; @printf("%.0f s in all\n", time() - t0)
