# The way to the next centre with helper matrices renewed only in the time steps where the matrix has changed: every step is the full step of `curve`, the equations are those of now, only the preconditioner is that of mixed weights. 34 §34.10.
# A time step is renewed when the diagonal of the matrix has changed by more than a factor R at one of its coordinates since it was renewed last. The old ones are carried over from the last way.
#   julia --project=. -t 8 theory/scripts/check_partial.jl DATA.jls RECORD.jls FACTOR FIRST COUNT [R=1.5,3,10] [zones=0] [form=mixed|card] [join=today|sum|both] [levels]       join: how blocks B and coarse space Q work together on the levels (S their matrix): today B + Q (1 - S B), right only for a coarse matrix that fits S; sum B + Q, one product with S an iteration less; both Q + (1 - Q S) B (1 - S Q), one more; these two are symmetric and positive with any coarse matrix. card: the factors of the time steps are those of now in every step, as they are part of the operator there; only the energies of blocks and coarse vectors are old, and a renewed step takes its neighbours along. levels: the limits of the stores' levels are those of now in every helper (they enter blocks and coarse space as a diagonal, without any solve). zones: the coarse space of the card, so many parts of the grid (33 §33.10)
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, Printf, Statistics, LinearAlgebra, SparseArrays; const BR = Barrier; BLAS.set_num_threads(1); include(joinpath(@__DIR__, "curve.jl"));
q = deserialize(ARGS[2]); d = deserialize(ARGS[1]); d = merge(d, (; beta=parse(Float64, ARGS[3]) .* d.beta)); first_, count_ = parse.(Int, ARGS[4:5]); first_ == 0 && (first_ = q.state.step + 2 - count_); c0 = max.(q.state.kap, 2e-3); F = BR.free_dispatch(d, c0); pl0 = BR.LocalPlan(F.R.sys, BR.weigh(F.R.sys, "zero")).pl; x0 = similar(q.state.x); x0[pl0.S.perm] .= q.state.x
L = BR.LongSteps(F, c0, x0; r=q.set.r, eps=q.set.eps, gamma=q.set.gamma, relax=q.set.relax, calm=q.set.calm, stop=0.1, acc=5e-2, w=q.law.w, region=q.blocks); BR.restore!(L, q.state); V = L.V; pl = L.G.C.pl; m = length(L.u); D = q.widths[end][2]; one_ = ones(m); kind = F.R.sys.kind
at!(c) = (z = BR.constants!(copy(L.F.a00), L.F, c); pl.P.a0 .= z; pl.a0 .= z[pl.lperm]); byrow(p) = (z = zeros(m); z[pl.lperm] .= p; z); sums(p, c) = BR.price_sums(L.F, byrow(p), c; L.big, L.small)[1]; g = q.set.r .* D
T_ = d.T; ms = m ÷ T_; A = F.R.sys.P.A; tr_ = [(a - 1) ÷ ms + 1 for a in 1:m]; tr = tr_[pl.lperm]; tc_ = [(r = nzrange(A, j); isempty(r) ? 1 : sort(tr_[A.rowval[r]])[(length(r)+1)÷2]) for j in axes(A, 2)]; tc = tc_[pl.S.perm]
square(B::BR.Matrix2) = BR.Matrix2(B.pl, B.cp, B.ci, B.cv .^ 2); square(Y::BR.Year) = (f(R) = BR.Rows(R.p, R.i, R.v .^ 2); BR.Year(Y.T, Y.nx, Y.mx, Y.ns, f.(Y.rows), f(Y.cols), f(Y.now), f(Y.next), 1.0, Ref{Any}(nothing)))
ZONES = length(ARGS) > 6 ? parse(Int, ARGS[7]) : 0; ZONES > 0 && (V.K = BR.Cheap(V.C, F.R.sys, 4; zones=ZONES, dense=48, split=true, few=16, sums=true, zsums=true, forces=true); println("coarse space, zones ", ZONES)); B2 = square(V.B); n_ = length(L.x); diag_(h) = (D = zeros(n_); BR.columns!(D, B2, h, V.n); D); RS = length(ARGS) > 5 ? parse.(Float64, split(ARGS[6], ",")) : [1.5, 3.0, 10.0]
FORM = length(ARGS) > 7 ? ARGS[8] : "mixed"; FORM in ("mixed", "card") || error("form")
"the stores' own part of S, by the weights of now"
lam!(K, C) = (B = K.coarse; for t in 1:K.lp.T, q in eachindex(K.stores); a = BR.limit_at(K.lp, K.stores[q], t); B.lam[q, t] = C.r[a]^2 / C.q[a] + C.r[a+1]^2 / C.q[a+1]; end)
"the factors of all time steps for the weights h, everything else of the set-up as it is"
function factors!(V, h)
    C, K = V.C, V.K; L = C.loc; lp = K.lp; st = lp.step; C.r .= sqrt.(C.q .* h)
    BR.run_free(min(C.ntask, lp.T), lp.T) do t, z; D = L.steps[t]; B = L.pool[z]; D.Mx = B.Mx; BR.assemble!(D); D.lost = BR.factor_rows!(st.S, D.Mx, D.Lx, D.dropped, 1:lp.nx, B.rows[1]); BR.lowest_pivot(st.S, D) < 1e-9 && (D.lost = BR.factor_twice!(st, D.r, D.q, D.Lx, D.dropped, K.twice[z]...)); return; end
end
JOIN = length(ARGS) > 8 ? ARGS[9] : "today"; JOIN in ("today", "sum", "both") || error("join")
function joined!(z, V, R)
    C, K = V.C, V.K; B = K.coarse; lp = K.lp; T = lp.T; ns = length(K.stores); c = K.c; nt = min(C.ntask, T); lv(q, t) = BR.level_at(lp, K.stores[q], t); be(t) = t == 1 ? T : t - 1; each_(f) = BR.run_chunks((t, _) -> (for q in 1:ns; f(q, t); end), nt, T)
    BR.steps_first!(z, K, C, R); b = zeros(ns, T); each_((q, t) -> (b[q, t] = R[lv(q, t)] - c[q, t] + c[q, be(t)])); y1 = zeros(ns, T)
    coarse_!(start) = (B.b .= b; start && fill!(B.y, 0.0); BR.correct!(B, K, C; start))
    if JOIN == "both"; coarse_!(true); y1 .= B.y; BR.stiffness!(B.h, B.on, y1, B.walls[], K, C); each_((q, t) -> (b[q, t] -= B.lam[q, t] * y1[q, t] + B.h[q, t] - B.h[q, be(t)])); end
    BR.block_answers!((q, t, y) -> (z[lv(q, t)] = y), (q, t) -> b[q, t], K, C)
    if JOIN == "both"; each_((q, t) -> (B.y[q, t] = z[lv(q, t)])); coarse_!(false); each_((q, t) -> (z[lv(q, t)] = B.y[q, t] + y1[q, t])); else; coarse_!(true); each_((q, t) -> (z[lv(q, t)] += B.y[q, t])); end
    return BR.steps_last!(z, K, C)
end
JOIN == "today" || (APPROX[] = joined!)
stand(S) = something(findfirst(i -> i > 1 && (e = g .* (S[i] .- S[i-1]); sqrt(mean(abs2, e)) < 0.02 && maximum(abs, e) < 0.2), eachindex(S)), length(S))
LEVELS = length(ARGS) > 9 && ARGS[10] == "levels"; level_rows = falses(m); V.K === nothing || for t in 1:V.K.lp.T, q in eachindex(V.K.stores); a = BR.limit_at(V.K.lp, V.K.stores[q], t); level_rows[a:a+1] .= true; end; LEVELS && println("limits of the levels always new: ", count(level_rows), " of ", m)
"R = 0: everything renewed in every step"
function way(c, y; R=0.0)
    at!(c); empty!(V.its); S = Vector{Float64}[]; share = Float64[]; old = y.p ./ y.u; Do = diag_(old); made = false
    function prepare(h)
        R == 0 && (push!(share, 1.0); return BR.matrix!(V, h)); D = diag_(h); hard = falses(T_); for j in 1:n_; abs(log(D[j] / Do[j])) > log(R) && (hard[tc[j]] = true); end; FORM == "card" && any(hard) && (hard .|= circshift(hard, 1) .| circshift(hard, -1))
        push!(share, count(hard) / T_); if any(hard) || !made || LEVELS; for a in 1:m; (hard[tr[a]] || LEVELS && level_rows[a]) && (old[a] = h[a]); end; Do = diag_(old); BR.matrix!(V, old); made = true; end; FORM == "card" && (factors!(V, h); V.K.coarse === nothing || lam!(V.K, V.C)); V.h .= h; return
    end
    r = curve(V, one_, y.x, y.u, y.p; tol=0.1, dual=0.01, most=60, even=-0.3, guard=0.25, prepare, watch=(i, s, p, off, b) -> (push!(S, sums(p, c)); nothing)); return (; r..., its=sum(V.its), S, share, each=copy(V.its))
end
H = [NTuple{4,Float64}[] for _ in 0:length(RS)]; y1 = way(q.kap[:, first_-1], (; L.x, L.u, L.p)); println("start there: ", y1.ok); flush(stdout)
for j in first_:first_+count_-1
    global y1; c = q.kap[:, j]; r = way(c, y1); r.ok || (println("way $j not there"); break); println("way $j")
    for (k, R) in enumerate([0.0; RS]); z = k == 1 ? r : way(c, y1; R); push!(H[k], (z.steps, z.its, stand(z.S), sum(z.share))); @printf("   R %-4g %d steps%s, %d iterations, set-ups worth %.2f, sums stand after %d, end off %.4f; renewed per step %s; iterations %s\n", R, z.steps, z.ok ? "" : " NOT THERE", z.its, sum(z.share), stand(z.S), sqrt(mean(abs2, g .* (z.S[end] .- r.S[end]))), join([@sprintf("%.2f", x) for x in z.share], " "), join(z.each, " ")); flush(stdout); end
    y1 = r
end
for (R, v) in zip([0.0; RS], H); @printf("mean, R %g: %.1f steps, %.0f iterations, sums stand after %.1f, set-ups worth %.2f\n", R, (mean(getindex.(v, k)) for k in 1:4)...); end
