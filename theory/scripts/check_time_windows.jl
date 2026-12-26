# X37 (theory/NEXT_EXPERIMENTS.md): a second set of blocks for the solver: the whole grid over two neighbouring steps with the levels between them, added to the prototype's groups (stores in groups, whole year, with zones).
# One round's system at a saved state, solved by the same conjugate gradients with the groups alone, and with both. Prototype of the idea with CHOLMOD, not of its speed.
#   julia --project=. -t 8 theory/scripts/check_time_windows.jl PROBLEM.jls RECORD.jls [zones=0: with zones the added part would have to respect their projection, not done here] [theta=1] [capped=0] [show=4]
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, SparseArrays, Printf, Statistics; const BR = Barrier; BLAS.set_num_threads(1)
opt(k, v) = (z = filter(startswith(k * "="), ARGS); isempty(z) ? v : parse(typeof(v), split(z[1], "=")[2]))
function pcg(S, C, G, w, ww, prec!, kap; most=400, lag=3, tol=S.tol)      # as `solve!`: same start, same stopping rule; returns iterations and the Lanczos numbers
    nt = C.ntask; m = length(C.u); c = 1 + 1 / kap; f = 2 .* S.ref; W = G.W; k = G.S.k; U = S.U; R = S.R; n = length(f); z = zeros(n); p = zeros(n); d = zeros(length(U)); e = similar(d)
    fresh() = (BR.rowsw!(U, S, W, f, nt); (@view U[1:m]) .+= 2 .* S.pl.a0; for q in eachindex(S.hw); S.hw[q] == 0 || (U[m+q] += 2S.a0w[q]); end; BR.residual!(S, C.r, C.q, kap, nt); BR.wall_residual!(S, W, k, kap))
    fresh(); S.P.coarse === nothing || (BR.precondition!(z, S.P, C, R; start=true); f .+= z ./ c; fresh()); al = Float64[]; be = Float64[]; rz = 0.0; g = Float64[]; done = false; V = Vector{Float32}[]; rzs = Float64[]
    while length(al) < most
        prec!(z, R); new = dot(z, R) / c; new > 0 || break; b = rz == 0 ? 0.0 : new / rz; rz = new; p .= z .+ b .* p; BR.rowsw!(d, S, W, p, nt); pq = sum(@view(d[1:m]) .^ 2 .* w) + sum(S.hw .^ 2 .* @view(d[m+1:end]) .^ 2); a = rz / pq; push!(al, a); push!(be, b); push!(g, a * rz); push!(V, Float32.(z)); push!(rzs, rz)
        f .+= a .* p; U .+= a .* d; BR.residual!(S, C.r, C.q, kap, nt); BR.wall_residual!(S, W, k, kap); length(g) > lag && sum(@view g[end-lag+1:end]) < tol^2 && (done = true; break)
    end
    J = length(al); D = [1 / al[j] + (j > 1 ? be[j] / al[j-1] : 0.0) for j in 1:J]; O = [sqrt(be[j+1]) / al[j] for j in 1:J-1]; return J, done, eigen(SymTridiagonal(D, O)), V, rzs, f, O
end
function main()
    t0 = time(); d, s = deserialize(ARGS[1]), deserialize(ARGS[2]); g = s.gauss; R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); PM = BR.PairMoves(lp.pl, sys.lines); BL = g.cg.chosen.blocks
    perm = lp.pl.S.perm; x = similar(s.x); x[perm] .= s.x; C = BR.Chain(lp, x; k=s.k, seed=2, ntask=Threads.nthreads(), shifts=BR.level_shifts(sys))
    G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, thin=g.thin, kw=g.kw, cg=(; g.cg.tol, region=BL, zones=opt("zones", 0), tiny=true)); G.z .= g.z; G.cg.ref .= g.cg.ref; S = G.cg
    C.round += 1; C.pass = 1; BR.refresh!(C); foreach(i -> BR.shift!(C, i), eachindex(C.shifts)); BR.auxiliaries!(G); BR.wall_energies!(S, C, G.W, G.S.k); BR.setup!(S.P, C, S.walls); BR.right_side!(G)
    kap = (1 + G.alpha) / (1 - G.alpha); m = length(C.u); n = length(S.f); T, nx, mx = lp.T, lp.nx, lp.mx; ns = length(R.stores); w = C.r .^ 2 ./ C.q; @printf("%s: ready %.0f s\n", basename(ARGS[2]), time() - t0); flush(stdout)
    A = R.sys.P.A[lp.pl.lperm, perm]; v = randn(n); y = zeros(length(S.U)); BR.rowsw!(y, S, G.W, v, C.ntask); @printf("limits by rows agree to %.1e\n", maximum(abs, A * v .- @view y[1:m]))
    wc = copy(w); opt("capped", 0) == 1 && for t in 1:T; rr = BR.weights(S.P, C, t); a = (t-1)*mx+1:t*mx; wc[a] .= rr .^ 2 ./ @view C.q[a]; end       # capped=1: as the groups' factor caps them, without the correction of Lemma 55: then the windows are too soft and the largest eigenvalue is thousands
    on = findall(!=(0), S.hw); Aw = sparse([on; on], [G.W.j[on]; G.W.i[on]], [sign.(S.hw[on]); -sign.(S.hw[on])], length(S.hw), n); t1 = time(); F = sparse(A' * (Diagonal(wc) * A)) + sparse(Aw' * (Diagonal(S.hw .^ 2) * Aw))
    lev(t) = [n - ns * T + (q - 1) * T + t for q in 1:ns]; J = [(u = t == T ? 1 : t + 1; sort(vcat((t-1)*nx+1:t*nx, (u-1)*nx+1:u*nx, lev(t)))) for t in 1:T]; n == nx * T + ns * T || error("coordinates")
    ch = Vector{Any}(undef, T); Threads.@threads :static for t in 1:T; M = F[J[t], J[t]]; dg = diag(M); ch[t] = cholesky(Symmetric(M + 1e-12 * Diagonal(dg))); end; @printf("windows: matrix and factors %.0f s, %d coordinates each, %.1f million numbers in the factors\n", time() - t1, length(J[1]), sum(nnz(sparse(ch[t].L)) for t in 1:max(1, T÷20):T) * length(1:T) / length(1:max(1, T÷20):T) / 1e6); flush(stdout)
    th = opt("theta", 1.0); buf = [zeros(n) for _ in 1:Threads.nthreads()]; z1 = zeros(n)
    function both!(z, r); BR.precondition!(z, S.P, C, r); parts = Vector{Vector{Float64}}(undef, T); Threads.@threads :static for t in 1:T; parts[t] = ch[t] \ r[J[t]]; end; for t in 1:T; @views z[J[t]] .+= th .* parts[t]; end; return z; end
    for (name, pr) in (("groups alone", (z, r) -> BR.precondition!(z, S.P, C, r)), ("groups and windows", both!))
        t1 = time(); its, done, E, V, rzs, f, O = pcg(S, C, G, w, 0, pr, kap); e = E.values; @printf("%-20s %3d iterations, %s, %.0f s | smallest %s | largest %s\n", name, its, done ? "finished" : "BROKE", time() - t1, join([@sprintf("%.4f", q) for q in e[1:min(8, end)]], " "), join([@sprintf("%.2f", q) for q in e[max(1, end-2):end]], " ")); flush(stdout)
        name == "groups alone" && continue; last = -1.0; shown = 0
        for i in 1:its
            shown >= opt("show", 4) && break; e[i] < last * 1.02 && continue; last = e[i]; shown += 1; q = zeros(n); for j in 1:its; q .+= (iseven(j) ? 1 : -1) * E.vectors[j, i] / sqrt(rzs[j]) .* V[j]; end
            dl = zeros(length(S.U)); BR.rowsw!(dl, S, G.W, q, C.ntask); en = w .* @view(dl[1:m]) .^ 2; et = [sum(@view en[(t-1)*mx+1:t*mx]) for t in 1:T]; half = findfirst(>=(sum(et) / 2), cumsum(sort(et; rev=true))); L = [q[nx*T+(a-1)*T+t] for a in 1:ns, t in 1:T]; P = L .- circshift(L, (0, 1)); ws = [sum(abs2, @view P[a, :]) for a in 1:ns]; b = sortperm(ws; rev=true)[1:4]
            @printf("   %.4f: half of the energy in %d steps, largest %d | level over power %.1f steps | %s\n", e[i], half, argmax(et), sqrt(sum(abs2, L) / sum(abs2, P)), join([@sprintf("%s n%d %.2f", d.scar[R.stores[a]], d.snode[R.stores[a]], ws[a] / sum(ws)) for a in b], ", "))
        end
    end
    @printf("%.0f s\n", time() - t0)
end
abspath(PROGRAM_FILE) == @__FILE__() && main()
