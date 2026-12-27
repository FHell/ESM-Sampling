# theory/31 par. 31.28: the local constant of Prop. 67 at saved states of the real system, every limit, no names. Metric M = sum theta''(u_a) n_a n_a', theta'' = 1/(mean u_a x u_a); for a limit on one coordinate that couples steps
# theta'' = 1/(r u (1 + (u/r)^3)) + floor/r^2, r^2 = 3 Var(change of that coordinate per step); floor=1e-10: without it the shift of a large reservoir is lost in round-off. c_a = g (2 th d/u - l) + ..., d = n' M^-1 n, l = L u_a; C_a = (1 - 3 c + 9/5.5 price) min(d / u^2, pi / (u^2 theta'')), pi = 1 / (1 + (u/r)^2) for the limits with an r, else 1. The saved states are single precision: a room is good to about half a unit in the last place of the largest level, 0.03 to 0.25 MW; in large systems a few come out negative. Diagonal of the inverse: blocks of two steps (k, T + 1 - k), so the closed year is a chain.
#   julia --project=. -t 4 theory/scripts/check_local_constant.jl PROBLEM.jls STATES.f32 [states=4 | at=0.5: one state | final=RUN.jls: its last state in double precision] [worst=50] [rule=all | best] [hold=1: with rule=best, limits that are held but not split off] [why=3: how many of the weakest limits are taken apart] [order=12: list the limits by their value at this 1/eta] [subsets=1: with rule=best hold=1, for the weak ones every set of at most 4 of 7 candidates] [prices=1: stop after the line on prices (Prop. 77)] [master=1: B of Prop. 81 (31.29) with the plain multiplier, then stop] [weights=0: weight 1 for every limit] [test=1: against plain solves]        40 nodes: 1 min per state
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Statistics, LinearAlgebra, Printf, SparseArrays; const BR = Barrier; BLAS.set_num_threads(Threads.nthreads())
opt(k, v) = (z = filter(startswith(k * "="), ARGS); isempty(z) ? v : parse(typeof(v), split(z[1], "=")[2]))
haskey_(k) = any(startswith(k * "="), ARGS)
"Prop. 73 for limit a. rule=all: N(a) = every b that the motion changes by more than half of u_b, until none is left; rule=one: only the one changed most, and none once the own part's value is at most 10. Returns own part's value, explained share, coupling, N, X, factor"
function nearest(a::Int, z::Vector{Float64}, F, At, u, th, ze, dd, c, Fc, all_, path=nothing, hold=false, long=false)
    N = Int[]; t::Vector{Float64} = At' * z; B = zeros(length(u), 0); G = zeros(length(u), 0); s = dd[a]; tN = t; dN = dd; out = (0.0, 0.0, 0.0, N, 0.0, 0.0)
    for it in 0:(all_ ? 6 : 12)
        cost = dot(z, c) - (isempty(N) ? 0.0 : dot(G[a, :], At[:, N]' * Fc)); ex = isempty(N) ? zero(u) : abs.(G) * u[N] ./ u
        c2 = min.(tN .^ 2 ./ (s .* dN), 1.0); sq = ze .* th .* dN; sq[N] .= 0; k = dot(sq .* c2, ex); sq[a] = 0; X = -u[a] * cost / s + sum(sq .* (1 .- c2) .* tN .* u[a] ./ (s .* u))
        out = ((1 - 3 * (1 - X) + 9 / 5.5) * s / u[a]^2, ex[a], k, copy(N), X, s / u[a]^2); if path !== nothing
            # Prop. 75: all of N is held, only N1 is split off: all of it (Prop. 73), or, with hold, also nobody and the members nearer than a
            bad = hold && !isempty(N) && wall(a, N, tN, dN, s, t, dd, u) < Inf
            for N1 in unique(hold && !bad ? [N, Int[], N[u[N].<u[a]]] : [N])
                s1 = dd[a]; t1 = t; ex1 = zero(u)
                if N1 == N; s1 = s; t1 = tN; ex1 = ex
                elseif !isempty(N1)
                    B1 = B[:, [findfirst(==(b), N) for b in N1]]; K1 = B1[N1, :]; G1 = Matrix(B1 / cholesky(Symmetric((K1 .+ K1') ./ 2 .+ 1e-12 .* Diagonal(diag(K1)))))
                    t1 = t .- G1 * t[N1]; s1 = max(t1[a], s); ex1 = abs.(G1) * u[N1] ./ u; end
                w = ze .* th .* abs.(tN) .* abs.(t1) ./ s; w[N] .= 0; push!(path, ((1 - X) / sqrt(s1 / s), ex1[a], length(N), s1 / u[a]^2, dot(w, ex1), length(N1), copy(N))); end
        end; (it == (all_ ? 6 : 12) || (path === nothing ? !all_ && out[1] <= 10 : it == 7 || !long && (it == 6 || maximum(q -> q[2] <= 1 && q[5] <= 1 ? q[1] : -9.0, path) >= 0.9))) && break
        push = u[a] .* abs.(tN) ./ (s .* u); push[a] = 0; push[N] .= 0; new = all_ ? findall(>(0.5), push) : [argmax(push)]; push[new[1:min(1, end)]] == [] && break; !all_ && push[new[1]] <= (path === nothing ? 0.5 : 0.02) && break
        length(N) + length(new) > 60 && (new = new[partialsortperm(-push[new], 1:60-length(N))]); isempty(new) && break
        B = hcat(B, At' * (F \ Matrix(At[:, new]))); append!(N, new); K = B[N, :]; G = Matrix(B / cholesky(Symmetric((K .+ K') ./ 2 .+ 1e-12 .* Diagonal(diag(K)))))      # G[c, b]: regression of n_c on N
        tN = t .- G * t[N]; dN = max.(dd .- vec(sum(G .* B, dims=2)), 1e-14 .* dd); s = dN[a]
    end
    return out
end
"What X_a consists of with the set N held: price part, own barrier's part, every other limit's push, and the root of the sum of squares of Prop. 78"
function parts(a::Int, z::Vector{Float64}, N, F, At, u, th, ze, dd, c, Fc)
    t = At' * z; tN = t; dN = dd; cost = dot(z, c)
    if !isempty(N); B = At' * (F \ Matrix(At[:, N])); K = B[N, :]; G = Matrix(B / cholesky(Symmetric((K .+ K') ./ 2 .+ 1e-12 .* Diagonal(diag(K))))); tN = t .- G * t[N]; dN = max.(dd .- vec(sum(G .* B, dims=2)), 1e-14 .* dd); cost -= dot(G[a, :], At[:, N]' * Fc); end
    s = dN[a]; c2 = min.(tN .^ 2 ./ (s .* dN), 1.0); r = tN .* u[a] ./ (s .* u); w = ze .* th .* dN .* (1 .- c2); w[N] .= 0; w[a] = 0
    return -u[a] * cost / s, w .* r, r, sqrt(sum(ze .* w .* r .^ 2))
end
const ETA = (5.5, 8, 12, 20); const FAR = 20.0
"the room, over u_a, of the nearest limit c outside N that V = tau^N n_a runs into from inside: n_a in span(N, n_c) with a positive coefficient (true copies of a excepted); Inf if there is none"
function wall(a, N, tN, dN, s, t, dd, u)
    r = Inf; @inbounds for b in eachindex(u); tN[b] > 0 && b != a && tN[b]^2 > (1 - 1e-7) * s * dN[b] && dN[b] > 1e-8 * dd[b] && t[b]^2 < (1 - 1e-9) * dd[a] * dd[b] && !(b in N) && (r = min(r, u[b] / u[a])); end
    return r
end
"""The best of all sets N of at most `most` limits out of `cand`, all of N held, any part N1 split off (Prop. 75), explained share and coupling at most 1. Twice: [1] with the condition at the walls for a fixed N (no c outside N with n_a in
span(N, n_c), positive coefficient, unless N1 = N), [2] only against such c with room below FAR u_a (N may change with the state). Each: (strength, explained share, number held, factor, coupling, number split off, N); val[1:2, e]: smallest value at ETA[e]"""
function subsets(a::Int, z::Vector{Float64}, cand, F, At, u, th, ze, dd, c, Fc, val; most=4)
    k = length(cand); t::Vector{Float64} = At' * z; Bc = At' * (F \ Matrix(At[:, cand])); Kc = Bc[cand, :]; Kc = (Kc .+ Kc') ./ 2 .+ 1e-12 .* Diagonal(diag(Kc)); tc = t[cand]; pc = At[:, cand]' * Fc; c0 = dot(z, c); best = fill((-9.0, 0.0, 0, 0.0, 0.0, 0, Int[]), 2)
    for bits in 0:(2^k-1); count_ones(bits) <= most || continue
        j = [i for i in 1:k if bits >> (i - 1) & 1 == 1]; N = cand[j]; g = isempty(j) ? zeros(0) : cholesky(Symmetric(Kc[j, j])) \ tc[j]; s = dd[a] - (isempty(j) ? 0.0 : dot(g, tc[j])); s > 1e-10 * dd[a] || continue
        tN = t; dN = dd; if !isempty(j); tN = t .- Bc[:, j] * g; H = Bc[:, j] / cholesky(Symmetric(Kc[j, j])).U; dN = max.(dd .- vec(sum(abs2, H, dims=2)), 1e-14 .* dd); end
        X = -u[a] * (c0 - (isempty(j) ? 0.0 : dot(g, pc[j]))) / s
        @inbounds for b in eachindex(u); b == a && continue; X += ze[b] * th[b] * (dN[b] - min(tN[b]^2 / s, dN[b])) * tN[b] * u[a] / (s * u[b]); end
        for b in N; X -= ze[b] * th[b] * (dN[b] - min(tN[b]^2 / s, dN[b])) * tN[b] * u[a] / (s * u[b]); end                      # the held ones do not count
        near = isempty(j) ? Inf : wall(a, N, tN, dN, s, t, dd, u)
        for b1 in 0:(2^length(j)-1)
            q = [j[i] for i in eachindex(j) if b1 >> (i - 1) & 1 == 1]; ok = length(q) == length(j) ? (true, true) : (near == Inf, near >= FAR); any(ok) || continue
            g1 = isempty(q) ? zeros(0) : cholesky(Symmetric(Kc[q, q])) \ tc[q]; ex = isempty(q) ? 0.0 : dot(abs.(g1), u[cand[q]]) / u[a]; ex <= 1 || continue
            s1 = max(dd[a] - (isempty(q) ? 0.0 : dot(g1, tc[q])), s); v = (1 - X) / sqrt(s1 / s); vals = [max(0, 1 - max(v, 0)^2 * e / 4) * s1 / u[a]^2 for e in ETA]
            any(o -> ok[o] && (v > best[o][1] || any(vals .< @view(val[o, :]))), 1:2) || continue
            cp = 0.0; if !isempty(q); G1 = Bc[:, q] / cholesky(Symmetric(Kc[q, q])); uq = u[cand[q]]; @inbounds for b in eachindex(u); x = 0.0; t1 = t[b]; for y in eachindex(q); x += abs(G1[b, y]) * uq[y]; t1 -= G1[b, y] * tc[q[y]]; end; cp += ze[b] * th[b] * abs(tN[b] * t1) / s * x / u[b]; end
                for b in N; x = 0.0; t1 = t[b]; for y in eachindex(q); x += abs(G1[b, y]) * uq[y]; t1 -= G1[b, y] * tc[q[y]]; end; cp -= ze[b] * th[b] * abs(tN[b] * t1) / s * x / u[b]; end; end
            cp <= 1 || continue
            for o in 1:2; ok[o] || continue; val[o, :] .= min.(@view(val[o, :]), vals); v > best[o][1] && (best[o] = (v, ex, length(j), s1 / u[a]^2, cp, length(q), N)); end; end
    end
    return best
end
"diagonal of A M^-1 A' for the rows of A' = At: M block tridiagonal in the blocks `of` (block of each coordinate)"
function leverages(M, At, of)
    K = maximum(of); I = [findall(==(k), of) for k in 1:K]; at = zeros(Int, length(of)); for i in I; at[i] = 1:length(i); end
    S = Vector{Any}(undef, K); E = [Matrix(M[I[k], I[k+1]]) for k in 1:K-1]; W = Vector{Matrix{Float64}}(undef, K - 1); D = Matrix(M[I[1], I[1]])
    for k in 1:K; S[k] = cholesky!(Symmetric(D)); k < K && (W[k] = S[k] \ E[k]; D = Matrix(M[I[k+1], I[k+1]]) .- E[k]' * W[k]); end
    G = Vector{Matrix{Float64}}(undef, K); O = Vector{Matrix{Float64}}(undef, K - 1); G[K] = inv(S[K]); for k in K-1:-1:1; O[k] = -W[k] * G[k+1]; G[k] = inv(S[k]) .- O[k] * W[k]'; end
    d = zeros(size(At, 2)); rv, nz = rowvals(At), nonzeros(At)
    Threads.@threads for a in axes(At, 2); s = 0.0; for p in nzrange(At, a), q in nzrange(At, a); i, j = rv[p], rv[q]; ki, kj = of[i], of[j]; s += nz[p] * nz[q] * (ki == kj ? G[ki][at[i], at[j]] : ki < kj ? O[ki][at[i], at[j]] : O[kj][at[j], at[i]]); end; d[a] = s; end
    return d
end
function main(fp, fx, ns, nw)
    wt = opt("weights", 1) == 1
    d = deserialize(fp); R = BR.real_system(d; burn=false); P = R.sys.P; n, m = BR.ncoord(P), BR.nlimit(P); T = d.T; ms = m ÷ T; At = SparseMatrixCSC(P.A'); kind = String.(R.sys.kind); K = filesize(fx) ÷ 4n; k0 = ceil(Int, 0.2K) + 1; ks = haskey_("at") ? [k0 + round(Int, opt("at", 0.0) * (K - k0))] : unique(round.(Int, range(k0, K, ns)))
    step = zeros(Int, n); for t in 1:T; step[R.idx.lev[:, t]] .= t; end; for a in 1:m; t = (a - 1) ÷ ms + 1; for i in @view(rowvals(At)[nzrange(At, a)]); step[i] == 0 && (step[i] = t); end; end
    of = [min(t, T + 1 - t) for t in step]; cp = zeros(Bool, n); cp[vec(R.idx.lev)] .= true; next = zeros(Int, n); for i in axes(R.idx.lev, 1), t in 1:T; next[R.idx.lev[i, t]] = R.idx.lev[i, mod1(t + 1, T)]; end      # coordinates that couple steps, and the same one a step later
    xm = zeros(n); s1 = zeros(n); s2 = zeros(n); io = open(fx); v = Vector{Float32}(undef, n); L = findall(cp); for k in k0:K; seek(io, 4n * (k - 1)); read!(io, v); xm .+= v; for i in L; z = Float64(v[next[i]]) - v[i]; s1[i] += z; s2[i] += z^2; end; end; nk = K - k0 + 1; xm ./= nk; vr = max.(s2 ./ nk .- (s1 ./ nk) .^ 2, 0)
    mu = P.a0 .+ At' * xm; cnt = diff(At.colptr); use = findall((mu .> 1e-9) .& (cnt .> 0)); At = At[:, use]; mu = mu[use]; kd = kind[use]; st = (use .- 1) .÷ ms .+ 1; a0 = P.a0[use]; mm = length(use); c = P.beta / 3 .* P.c
    lev = [cnt[use[a]] == 1 && cp[rowvals(At)[first(nzrange(At, a))]] for a in 1:mm]; r = fill(Inf, mm); for a in findall(lev); p = first(nzrange(At, a)); r[a] = max(abs(nonzeros(At)[p]) * sqrt(3 * vr[rowvals(At)[p]]), 1e-3 * mu[a]); end
    @printf("%d nodes, %d steps, %d coordinates, %d limits (%d on quantities that couple steps), %d kept states\n", d.N, T, n, mm, count(lev), nk); tot = Dict{String,Vector{Float64}}()
    fl = ifelse.(lev, opt("floor", 1e-10), 0.0); ro = copy(r)                                              # own scale of every limit: of the limits with an r that r, of the others tau at the mean rooms
    let q = ifelse.(lev, (mu ./ r) .^ 3, 0.0), w = ifelse.(lev, 1 ./ r, 1 ./ mu); t0 = leverages(At * Diagonal(w ./ (mu .* (1 .+ q)) .+ fl .* w .^ 2) * At', At, of); ro = ifelse.(lev, r, sqrt.(t0)); end
    fin = filter(startswith("final="), ARGS); isempty(fin) || (ks = [0])                 # state 0: the last one, in double precision
    for k in ks; GC.gc()
        if k == 0; z = deserialize(fin[1][7:end]); pl = BR.LocalPlan(R.sys, BR.weigh(R.sys, "zero"); reach=2).pl; uo = zeros(m); uo[pl.lperm] .= z.u; xo = zeros(n); xo[pl.S.perm] .= z.x; u = max.(uo[use], 1e-9 .* mu); e = maximum(abs.(uo .- P.a0 .- P.A * xo)); @printf("last state: rooms in the file against the rooms from its coordinates: %.1e; smallest room %.1e\n", e, minimum(u)); e < 1e-2 || error("order"); else; seek(io, 4n * (k - 1)); read!(io, v); u = max.(a0 .+ At' * Float64.(v), 1e-7 .* mu); end; q = ifelse.(lev, (u ./ r) .^ 3, 0.0); w = ifelse.(lev, 1 ./ r, 1 ./ mu); th = w ./ (u .* (1 .+ q)) .+ fl .* w .^ 2; ze = w .* (1 .+ 4 .* q) ./ (u .* (1 .+ q) .^ 2) ./ th
        M = At * Diagonal(th) * At'; dd = leverages(M, At, of); F = cholesky(Symmetric(M)); sg = th .* dd; g = 1 ./ (1 .+ q); l = At' * (F \ (At * (ze .* th .* dd ./ u) .- c))       # u = a0 + A x, so n = -A: l = A tau (A' s - c)
        if opt("test", 0) == 1; for a in rand(1:mm, 5); e = Vector(At[:, a]); @printf("   test: leverage %.6e by blocks, %.6e by a solve\n", dd[a], dot(e, F \ e)); end; @printf("   sum of leverages %.3f, coordinates %d\n", sum(sg), n); end
        cc = w .* g .* (2 .* dd ./ u .- l) .+ ifelse.(lev, 3 .* w .* g .^ 2 .* q ./ u, 0.0) .* dd; pr = (w .* g .* dd ./ u) .^ 2; pi_ = ifelse.(lev .& wt, 1 ./ (1 .+ (u ./ r) .^ 2), 1.0); cc .+= 2 .* (1 .- pi_) .* w .* g .* dd ./ u; pay = min.(dd ./ u .^ 2, pi_ ./ (u .^ 2 .* th)); C = (1 .- 3 .* cc .+ 9 / 5.5 .* pr) .* pay
        o = sortperm(C; rev=true); y = normalize!(randn(n)); Lm = 0.0; S = At * Diagonal(pi_ ./ dd) * At'; for _ in 1:opt("its", 60); z = F \ (S * y); Lm = sqrt(dot(z, M * z) / dot(y, M * y)); y = z ./ norm(z); end; f = pi_ .* (At' * y) .^ 2 ./ dd; f ./= sum(f); sh = Dict{String,Float64}(); for a in 1:mm; sh[kd[a]] = get(sh, kd[a], 0.0) + f[a]; end; bk = argmax(sh)
        @printf("state %d: smallest room / mean %.1e | C_a: share above 3, 30, 300: %.4f %.5f %.6f, largest %.1f | crowding: %.1f (%s %.2f, step %d)\n", k, minimum(u ./ mu), mean(C .> 3), mean(C .> 30), mean(C .> 300), C[o[1]], Lm, bk, sh[bk], st[argmax(f)])
        ph = 1 ./ (1 .+ (u ./ ro) .^ 2); top(S) = (y = normalize!(randn(n)); L = 0.0; for _ in 1:opt("its", 60); z = F \ (S * y); L = sqrt(dot(z, M * z) / dot(y, M * y)); y = z ./ norm(z); end; f = vec(At' * y) .^ 2; (L, f))
        lead(f) = (h = Dict{String,Float64}(); f = f ./ sum(f); for a in 1:mm; h[kd[a]] = get(h, kd[a], 0.0) + f[a]; end; b = argmax(h); @sprintf("%s %.2f", b, h[b]))
        wn = ph ./ dd; wf = ifelse.(lev, 0.0, (1 .- ph) ./ u .^ 2); L1, f1 = top(At * Diagonal(wn) * At'); L2, f2 = top(At * Diagonal(wf) * At'); @printf("   with own scales: near %.1f (%s), far %.1f (%s)\n", L1, lead(wn .* f1), L2, lead(wf .* f2))
        # Prop. 77: the price part of X_a for every limit, and Q = the largest factor of C_a times its square
        pp = max.(-u .* (At' * (F \ c)) ./ dd, 0); Qa = pay .* pp .^ 2; j = argmax(Qa); jf = argmax(Qa .* (pay .> 5))
        @printf("   prices: Q = %.1f (%s, factor %.1f, price part %.2f, room / mean %.1e); among factors above 5: Q = %.1f (%s, factor %.1f, price part %.2f, room / mean %.1e), price part above 0.4: %d, above 1: %d; largest price part where the factor is above 20: %.2f, above 50: %.2f\n", Qa[j], kd[j], pay[j], pp[j], u[j] / mu[j], Qa[jf], kd[jf], pay[jf], pp[jf], u[jf] / mu[jf], count((pay .> 5) .& (pp .> 0.4)), count((pay .> 5) .& (pp .> 1)), maximum(pp[pay.>20]; init=0.0), maximum(pp[pay.>50]; init=0.0))
        opt("prices", 0) == 1 && continue
        # Prop. 81 with the plain multiplier, one alpha and one eta for all: sum z_a n_a n_a' / u_a^2 <= B M, z = pi (1 - alpha c + eta alpha^2 pi s), s = sqrt(price) <= leverage. Smallest B by bisection: B M - Z positive definite or not
        if opt("master", 0) == 1
            GC.gc()
            s_ = sqrt.(pr); co(B, z) = B .* th .- max.(z ./ u .^ 2, -opt("cap", 1e4) .* th, -opt("top", 1e6) .* w .^ 2); Fw = cholesky(Symmetric(M)); fac(B, z) = cholesky!(Fw, Symmetric(At * Diagonal(co(B, z)) * At'); check=false); pd(B, z) = issuccess(fac(B, z))      # helpful terms are capped at cap x theta'' and at top / (own scale)^2: B can only grow, and round-off stays small
            for al in (opt("full", 0) == 1 ? (4.0, 8.0, 16.0, 32.0) : (4.0, 8.0)), ie in (2al, 4al, 8al)
                z = pi_ .* (1 .- al .* cc .+ al^2 / ie .* pi_ .* s_); lo, hi = 0.0, 1.0; while !pd(hi, z) && hi < 1e6; lo = hi; hi *= 4; end; for _ in 1:(hi < 1e6 ? 7 : 0); md = lo == 0 ? hi / 4 : sqrt(lo * hi); pd(md, z) ? (hi = md) : (lo = md); end
                H = fac(1.02hi, z); txt = ""
                if issuccess(H); y = normalize!(randn(n)); for _ in 1:30; y = H \ (M * y); normalize!(y); end; f = z .* (At' * y) .^ 2 ./ u .^ 2; f ./= sum(abs, f); b = sortperm(f; rev=true)[1:2]; e = argmin(f); txt = join([@sprintf("%s step %d (room / mean %.1e, c %.2f, z %.1f, part %.2f)", kd[a], st[a], u[a] / mu[a], cc[a], z[a], f[a]) for a in [b; e]], "; "); end
                @printf("   Prop. 81, alpha %g, 1/eta %g: B between %.2f and %.2f | largest single term %.1f | worst direction: %s\n", al, ie, lo, hi, maximum(z .* pay ./ pi_), txt); flush(stdout)
            end; continue
        end
        if opt("order", 0.0) > 0                                    # the list by the value at this 1/eta (simple multiplier with its best factor, or none) instead of C_a: then the last one of the list bounds every limit outside it
            v0 = max.(0, 1 .- max.(cc, 0) .^ 2 ./ max.(pr, 1e-300) .* opt("order", 0.0) ./ 4) .* pay; o = sortperm(v0; rev=true)
            @printf("   by the value at 1/eta = %.1f with the simple multiplier or none: largest %.1f, above 10: %d, 5: %d, 3: %d, 2: %d, 1: %d; largest outside the list of %d: %.2f\n", opt("order", 0.0), v0[o[1]], [count(>(x), v0) for x in (10, 5, 3, 2, 1)]..., nw, v0[o[nw+1]])
        end
        W = o[1:nw]; ZW = F \ Matrix(At[:, W]); Fc = F \ c; Q = [opt("order", 0.0) > 0 ? (0.0, 0.0, 0.0, Int[], 0.0, 0.0) : nearest(a, ZW[:, i], F, At, u, th, ze, dd, c, Fc, any(==("rule=all"), ARGS)) for (i, a) in enumerate(W)]; kc = Dict{String,Int}(); for a in W; kc[kd[a]] = get(kc, kd[a], 0) + 1; end; val = first.(Q); nn = [length(q[4]) for q in Q]
        @printf("   %d worst (down to C = %.1f): %s | nearest first: largest value of the own part %.1f, above 10: %d, above 30: %d | explained share: largest %.2f, median %.2f | coupling: largest %.2f | limits in N: largest %d, median %.0f\n", nw, C[W[end]], join(["$a $b" for (a, b) in sort(collect(kc), by=x -> -x[2])[1:min(5, end)]], ", "), maximum(val), count(>(10), val), count(>(30), val), maximum(q[2] for q in Q), median([q[2] for q in Q]), maximum(q[3] for q in Q), maximum(nn), median(nn))
        h = 1:min(50, nw); bt = min.(val, C[W]); @printf("   the first 50 alone: own part %.1f, explained %.2f, coupling %.2f, in N %d | all %d, the better of simple multiplier and own part: largest %.1f, above 10: %d, above 20: %d; explained share where the own part is used: %.2f\n", maximum(val[h]), maximum(q[2] for q in Q[h]), maximum(q[3] for q in Q[h]), maximum(nn[h]), nw, maximum(bt), count(>(10), bt), count(>(20), bt), maximum([Q[i][2] for i in 1:nw if val[i] < C[W[i]]]; init=0.0))
        # rule=best: strength = gain / sqrt(price) of the best multiplier, the factor alpha free: the simple one (c / sigma), or nearest first with 0 to 6 limits in N and an explained share of at most 1. Value at 1/eta: (1 - strength^2 / 4 eta) x factor, at least 0
        if any(==("rule=best"), ARGS)
            st_ = zeros(nw); wh = Vector{Tuple{Int,Float64,Float64,Int}}(undef, nw); fa = zeros(nw); Nb = fill(Int[], nw)
            b_ = BLAS.get_num_threads(); BLAS.set_num_threads(1)
            Threads.@threads for i in 1:nw; a = W[i]; path = []; nearest(a, ZW[:, i], F, At, u, th, ze, dd, c, Fc, false, path, any(==("hold=1"), ARGS)); st_[i] = cc[a] / sqrt(pr[a]); wh[i] = (-1, 0.0, 0.0, 0); fa[i] = pay[a]; for q in path; q[2] <= 1 && q[5] <= 1 && q[1] > st_[i] && (st_[i] = q[1]; wh[i] = (q[3], q[2], q[5], q[6]); fa[i] = q[4]; Nb[i] = q[7]); end; end; BLAS.set_num_threads(b_)
            if opt("subsets", 0) == 1                              # the weak ones again: every set of at most 4 of the (up to 7) limits the greedy rule came across
                show_(l) = @printf("   %s: weakest strength %.2f, below 0.58: %d, below 0.85: %d | C at 1/eta = 5.5: %.1f, 8: %.1f, 12: %.1f, 20: %.1f\n", l, minimum(st_), count(<(0.58), st_), count(<(0.85), st_), [maximum(max.(0, 1 .- max.(st_, 0) .^ 2 .* e ./ 4) .* fa) for e in (5.5, 8, 12, 20)]...); show_("greedy choice of N")
                wk = findall(<(0.9), st_); new_ = Vector{Any}(undef, length(wk)); vb = [min(pay[W[i]], max(0, 1 - max(st_[i], 0)^2 * e / 4) * fa[i]) for i in 1:nw, o in 1:2, e in ETA]; b0 = BLAS.get_num_threads(); BLAS.set_num_threads(1)
                Threads.@threads for q in eachindex(wk); i = wk[q]; a = W[i]; path = []; nearest(a, ZW[:, i], F, At, u, th, ze, dd, c, Fc, false, path, true, true); new_[q] = subsets(a, ZW[:, i], path[end][7], F, At, u, th, ze, dd, c, Fc, @view(vb[i, :, :])); end; BLAS.set_num_threads(b0)
                keep = (copy(st_), copy(fa), copy(wh), copy(Nb))
                for (o, name) in ((2, "sets that may change with the state (walls nearer than $FAR u_a count)"), (1, "fixed sets"))
                    st_ .= keep[1]; fa .= keep[2]; wh .= keep[3]; Nb .= keep[4]; for (q, i) in enumerate(wk); v = new_[q][o]; v[1] > st_[i] && (st_[i] = v[1]; wh[i] = (v[3], v[2], v[5], v[6]); fa[i] = v[4]; Nb[i] = v[7]); end; show_("best of the " * name)
                    @printf("      smallest value over all multipliers, none included: C at 1/eta = 5.5: %.1f, 8: %.1f, 12: %.1f, 20: %.1f | held but not all split off: %d\n", maximum(vb[:, o, :], dims=1)..., count(q -> q[1] > q[4], wh)); j = argmax(vb[:, o, 3]); @printf("      the largest at 12: %s step %d, room / mean %.1e, leverage %.2f, factor of C_a %.1f, strength %.2f\n", kd[W[j]], st[W[j]], u[W[j]] / mu[W[j]], sg[W[j]], pay[W[j]], st_[j])
                end
            end
            v_(e) = maximum(max.(0, 1 .- max.(st_, 0) .^ 2 .* e ./ 4) .* fa); @printf("   best multiplier for each of the %d: weakest strength %.2f, below 0.58: %d, below 0.85: %d | C at 1/eta = 5.5: %.1f, 8: %.1f, 12: %.1f, 20: %.1f | taken: simple %d, N of 0: %d, 1: %d, 2: %d, more: %d | held but not all split off: %d | explained at most %.2f, coupling at most %.2f\n", nw, minimum(st_), count(<(0.58), st_), count(<(0.85), st_), v_(5.5), v_(8), v_(12), v_(20), [count(q -> q[1] == j, wh) for j in -1:2]..., count(q -> q[1] > 2, wh), count(q -> q[1] > q[4], wh), maximum(q[2] for q in wh), maximum(q[3] for q in wh))
            for i in sortperm(st_)[1:min(opt("why", 3), nw)]; a = W[i]; @printf("     weakest: %-18s step %4d: room / mean %.1e, leverage %.2f, C %.1f, strength %.2f with %s, factor %.1f\n", kd[a], st[a], u[a] / mu[a], sg[a], C[a], st_[i], wh[i][1] < 0 ? "the simple one" : "$(wh[i][1]) held, $(wh[i][4]) of them split off", fa[i])
                pr_, pu, r_, ms = parts(a, ZW[:, i], Nb[i], F, At, u, th, ze, dd, c, Fc); pp_ = sortperm(-abs.(pu))[1:4]
                @printf("        X = %.2f = prices %+.2f, pushes %+.2f (%d limits above 0.005; without the four largest %+.2f); against the root of the sum of squares %.2f: %.1f times | %s\n", pr_ + sum(pu), pr_, sum(pu), count(>(0.005), abs.(pu)), sum(pu) - sum(pu[pp_]), ms, (pr_ + sum(pu)) / ms, join([@sprintf("%s step %d: %+.2f, rate %.2f, room %.1f times", kd[b], st[b], pu[b], r_[b], u[b] / u[a]) for b in pp_], "; "))
                if abs(pr_ + sum(pu)) > 4ms; h_ = Dict{String,Vector{Float64}}(); for b in 1:mm; v = get!(h_, kd[b], zeros(3)); v[1] += pu[b]; v[2] += abs(pu[b]); v[3] += abs(pu[b]) > 1e-5; end; ks_ = sort(collect(h_), by=x -> -x[2][2])[1:6]; @printf("        by kind (sum, sum of sizes, number above 1e-5): %s\n", join([@sprintf("%s %+.2f, %.2f, %d", k_, v_1...) for (k_, v_1) in ks_], "; ")); end
            end
        end
        for i in sortperm(bt; rev=true)[1:3]; a = W[i]; q = Q[i]; @printf("     %-18s step %3d: room / mean %.1e, leverage %.2f, C %.1f, own part %.1f (X %.2f, factor %.1f), explained %.2f, N: %s\n", kd[a], st[a], u[a] / mu[a], sg[a], C[a], q[1], q[5], q[6], q[2], join(["$(kd[b]) $(st[b]) ($(round(u[b] / u[a], sigdigits=2)))" for b in q[4][1:min(6, end)]], ", ")); end
    end; close(io)
end
main(ARGS[1], ARGS[2], opt("states", 4), opt("worst", 50))
