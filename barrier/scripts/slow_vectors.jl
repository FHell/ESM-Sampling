# H82, diagnosis (theory/28 par. 28.7): what makes the late solves of the capacity solver slow, at a kept state: the slowest Ritz vectors of a solve, and solves with a part held.
#   julia --project=. -t 32 barrier/scripts/slow_vectors.jl data=FILE from=near_NAME.jls factor=F [region=4] [zones=0] [few=4] [its=1500] [n=40] [show=12]
# 1. Iterations of a solve as the solver ends it (rel 1e-3), random right-hand side A'sqrt(h)z: all free, capacities held, levels held (a held coordinate gets a limit 1e6 times its own stiffness).
# 2. The solve again, `its` iterations: Lanczos numbers; again: the `n` slowest Ritz vectors made on the way. In the norm of the preconditioner (1 per vector) only levels and capacities count, the steps follow:
#    share of capacities = what is left if the levels follow the capacities as they like; share of levels = what is left if the capacities follow. Both small: the vector is one only as a pair.
#    Regions: 1 / sum of squared shares of the blocks. Capacities by carrier: share of the sum of (stiffness x change^2); only to read, nothing depends on it.
# 3. Another right-hand side with the first 5, 10, 20, ... of these vectors taken out (deflation): iterations to the same rule; once with those of the whole solve, once with what the solve that
#    stops by the rule knows of them (what the second solve of a step can have).
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics, LinearAlgebra, Random
const BR = Barrier
BLAS.set_num_threads(1)
function main(args)
    o = Dict(split(z, "="; limit=2) for z in args); opt(k, v) = String(get(o, k, v)); int(k, v) = parse(Int, opt(k, v)); d = deserialize(o["data"]); F = BR.free_system(d; start=0.5, factor=parse(Float64, o["factor"])); P = F.P
    zones = int("zones", "0"); V = BR.Joint(F; region=int("region", "4"), tiny=true, zones, split=zones > 0, few=int("few", "4"), most=int("its", "1500"), rel=1e-3, tol=0.0); perm, lperm = V.pl.S.perm, V.pl.lperm
    q = deserialize(o["from"]); h0 = (q.p ./ (P.A * q.x .+ P.a0))[lperm]; nt, m, n, k = V.n, length(h0), length(perm), length(F.caps); lp, K = V.K.lp, V.K; nl = lp.nx * lp.T; rng = Xoshiro(1); most = V.most
    dg = ((P.A .^ 2)' * h0[invperm(lperm)])[perm]; m1 = m - 2k; psum(a, b) = BR.psum(j -> a[j] * b[j], nt, length(a))
    rhs(rng) = (b = zeros(n); BR.columns!(b, V.B, sqrt.(h0) .* randn(rng, m), nt); b); b1, b2 = rhs(rng), rhs(rng); product!(z, x) = (Aq = V.Aq; BR.rows!(Aq, V.B, x, nt); Aq .*= V.h; BR.columns!(z, V.B, Aq, nt); z)
    # the solver's own loop, that keeps the numbers; use(i, z, R, rz) after each preconditioner; W, MW, E: vectors taken out
    function cg(b; most, stop=true, use=(_...) -> nothing, W=nothing, MW=nothing, E=nothing)
        R = copy(b); z, q_ = zeros(n), zeros(n); al, be, gains = Float64[], Float64[], Float64[]; rz = 0.0; out(z, r) = W === nothing || mul!(z, W, E \ (r isa Nothing ? MW' * z : r), -1.0, 1.0)
        W === nothing || (R .-= MW * (E \ (W' * b))); t = @elapsed for i in 1:most
            BR.approx!(z, V, R); W === nothing || out(z, nothing); new = psum(z, R); new > 0 || (println("   not positive at $i"); break); use(i, z, R, new); b_ = rz == 0 ? 0.0 : new / rz; rz = new; q_ .= z .+ b_ .* q_; Aq = V.Aq; BR.rows!(Aq, V.B, q_, nt)
            a = rz / BR.psum(j -> V.h[j] * Aq[j]^2, nt, m); push!(al, a); push!(be, b_); push!(gains, a * rz); Aq .*= V.h; BR.columns!(z, V.B, Aq, nt); R .-= a .* z
            stop && i >= V.lag && sum(@view gains[end-V.lag+1:end]) < V.rel^2 * sum(gains) && break
        end
        return al, be, gains, t
    end
    function held(who)
        h = copy(h0); if who == :capacities; for c in 1:k; h[m1+c] += 1e6 * dg[nl+length(K.stores)*lp.T+c]; end
        elseif who == :levels; for s in 1:length(K.stores), t in 1:lp.T; h[BR.limit_at(lp, s, t)] += 1e6 * dg[BR.level_at(lp, s, t)]; end; end
        lost = V.lost; BR.matrix!(V, h); r = cg(b1; most); @printf("held: %-10s  %5d iterations%s, %.3f s each; pivots lost %d\n", who, length(r[1]), length(r[1]) == most ? " (cap)" : "", r[4] / length(r[1]), V.lost - lost); flush(stdout); length(r[1])
    end
    function without(name, Y, MY)
        nv = size(Y, 2); print("without the slowest vectors $name:"); for j in unique([filter(<(nv), [5, 10, 20, 40, 80]); nv])
            g = Symmetric(Y[:, 1:j]' * MY[:, 1:j]); s = eigen(Symmetric(g ./ sqrt.(diag(g) * diag(g)'))); keep = s.values .> 1e-8; X = (s.vectors[:, keep] ./ sqrt.(s.values[keep])') ./ sqrt.(diag(g)); W = Y[:, 1:j] * X; MW = MY[:, 1:j] * X
            al, _ = cg(b2; most, W, MW, E=lu(W' * MW)); @printf(" %d: %d;", j, length(al)); flush(stdout)
        end; println()
    end
    nl + length(K.stores) * lp.T + k == n || error("order of the coordinates"); @printf("%d coordinates, %d stores, %d capacities, %d blocks, zones %d, state after %d steps (%s)\n", n, length(K.stores), k, length(V.blocks), zones, q.steps, q.ok ? "arrived" : "not arrived"); held(:capacities); held(:levels); short = held(:nothing)
    al, be, gains, _ = cg(b1; most, stop=false); r = length(al); T_ = SymTridiagonal([1 / al[i] + (i > 1 ? be[i] / al[i-1] : 0.0) for i in 1:r], [sqrt(be[i+1]) / al[i] for i in 1:r-1]); tri(d, u) = (w = LAPACK.stev!('V', copy(d), copy(u)); (values=w[1], vectors=w[2]));      # QR: the default of eigen fails on many copies of one value
    e = tri(T_.dv, T_.ev); first_(v) = [i for i in eachindex(v) if i == 1 || v[i] > (1 + 1e-5) * v[i-1]]; one = first_(e.values); nv = min(int("n", "40"), length(one))      # one: without the copies that Lanczos makes once its vectors are no longer orthogonal
    r0 = min(short, r); e0 = tri(T_.dv[1:r0], T_.ev[1:r0-1]); one0 = first_(e0.values); n0 = min(nv, length(one0))      # what the solve that stops by the rule knows
    left = reverse(cumsum(reverse(gains))); @printf("solve of %d iterations: eigenvalues %.3g to %.3g; below 0.001, 0.01, 0.1: %d, %d, %d; above 2, 5: %d, %d; error 0.1, 0.01, 1e-3 of the start after %s\n", r, e.values[1], e.values[end], (count(<(x), e.values[one]) for x in (1e-3, 1e-2, 0.1))..., count(>(2), e.values[one]), count(>(5), e.values[one]), join([something(findfirst(<(u^2 * left[1]), left), r) for u in (0.1, 0.01, 1e-3)], ", "))
    @printf("the first %d iterations only: smallest %.3g; below 0.001, 0.01, 0.1: %d, %d, %d\n", r0, e0.values[1], (count(<(x), e0.values[one0]) for x in (1e-3, 1e-2, 0.1))...)
    Y, Y0 = zeros(n, nv), zeros(n, n0); cg(b1; most=r, stop=false, use=(i, z, R, rz) -> (s = (isodd(i) ? 1.0 : -1.0) / sqrt(rz); Threads.@threads(for v in 1:nv; axpy!(s * e.vectors[i, one[v]], z, view(Y, :, v)); v <= n0 && i <= r0 && axpy!(s * e0.vectors[i, one0[v]], z, view(Y0, :, v)); end)))
    MY = zeros(n, nv); for v in 1:nv; product!(view(MY, :, v), Y[:, v]); end; carriers = unique(c.carrier for c in F.caps)
    # shape of the levels' part y in the norm of its own stiffness 1/Z = F_ii(t) + F_ii(t-1) + level limits (weights Z of the coarse space of cg.jl): what one free number per label and step can give of it
    region = int("region", "4"); ns, T = length(K.stores), lp.T; lev(q, t) = BR.level_at(lp, K.stores[q], t); Z = zeros(ns, T); for G in K.regions, i in 1:G.tree.b, t in 1:T; q = G.o + i; a = BR.limit_at(lp, K.stores[q], t); Z[q, t] = 1 / (G.own[i, t] + G.own[i, t == 1 ? T : t - 1] + h0[a] + h0[a+1]); end
    labels = ["1" => ones(Int, ns), "blocks" => [i for (i, G) in enumerate(K.regions) for _ in 1:G.tree.b]]; for z in (4, 16, 64); 2z < ns && push!(labels, "zones=$z few=4" => BR.Cheap(V.C, F.R.sys, region; zones=z, split=true, few=4).coarse.zone); end
    given(Y, lab) = (k_ = maximum(lab); u = zeros(k_, T); v = zeros(k_, T); for t in 1:T, q in 1:ns; u[lab[q], t] += Y[q, t]; v[lab[q], t] += Z[q, t]; end; sum(u .^ 2 ./ v) / sum(Y .^ 2 ./ Z)); shapes = zeros(nv, length(labels) + 1)
    println("labels: ", join(["$(a): $(maximum(b))" for (a, b) in labels], ", ")); means = zeros(nv, 2)
    println("vector: Ritz value, y'My | share of capacities, of levels | regions | mean over the year / size of the levels' part | capacities by carrier: ", join(carriers, " "), " | levels' part given by the labels: ", join(first.(labels), ", "), " | share of the year it takes")
    for v in 1:nv
        y = view(Y, :, v); cap = lvl = 0.0; per = zeros(length(V.blocks)); by = zeros(length(carriers)); flat = size_ = 0.0
        for (i, (B, G)) in enumerate(zip(V.blocks, K.regions))
            J = G.tree; S = LowerTriangular(B.S); yk = [y[nl+length(K.stores)*lp.T+a] for a in B.caps]; yl = [y[lev(G.o + J.q[j], J.t[j])] for j in eachindex(J.t)]; c1 = sum(abs2, S' * yk); Skk = Symmetric(S * S' + B.K' * B.CK)
            w = yk .+ Skk \ (B.K' * yl); c2 = dot(w, Skk * w); cap += c1; lvl += c2; per[i] = c1; for (j, a) in enumerate(B.caps); by[findfirst(==(F.caps[a].carrier), carriers)] += Skk[j, j] * yk[j]^2; end
            for s in 1:J.b; x = [y[lev(G.o + s, t)] for t in 1:lp.T]; flat += lp.T * mean(x)^2; size_ += sum(abs2, x); end
        end
        Yl = [y[lev(q, t)] for q in 1:ns, t in 1:T]; et = vec(sum(Yl .^ 2 ./ Z; dims=1)); shapes[v, :] .= [[given(Yl, l[2]) for l in labels]; sum(et)^2 / sum(abs2, et) / T]
        means[v, :] .= cap, 1 - lvl; (v <= int("show", "12") || v % 10 == 0) && @printf("%3d: %.3e %.3e | %.3f %.3f | %5.1f | %.2f | %s | %s | %.3f\n", v, e.values[one[v]], dot(y, view(MY, :, v)), cap, 1 - lvl, sum(per)^2 / sum(abs2, per), sqrt(flat / size_), join([@sprintf("%.2f", x / sum(by)) for x in by], " "), join([@sprintf("%.2f", x) for x in shapes[v, 1:end-1]], " "), shapes[v, end]); flush(stdout)
    end
    println("medians of the shapes: ", join([@sprintf("%.3f", x) for x in vec(median(shapes; dims=1))], " "))
    @printf("all %d: median share of capacities %.3f, of levels %.3f\n", nv, median(means[:, 1]), median(means[:, 2]))
    al, _ = cg(b2; most); @printf("another right-hand side: %d iterations\n", length(al)); without("of the whole solve", Y, MY)
    MY = nothing; M0 = zeros(n, n0); for v in 1:n0; product!(view(M0, :, v), Y0[:, v]); end; without("of the first $r0 iterations", Y0, M0)
end
main(ARGS)
