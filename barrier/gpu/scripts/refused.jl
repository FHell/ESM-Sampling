# Which limits refuse the rounds of a chain (theory/33 §33.22): the first rounds after RECORD again with the same random numbers, and per round every entry that would end at or below 0 (the test's `outside`: limits and crossed walls): what it is, step, distance before, t, distance after. Nothing is written.
#   run.sh 16 scripts/refused.jl PROBLEM.jls FIXED.jls RECORD.jls [rounds=24] [same=RECORD2]       same: a record of the chain that made these rounds: iterations and tests have to agree
# t = u sqrt(w / k): the variable of the limit in the round (its scale of the way; at a wall that of the wall); share: the part of the whole force of the limits in this step that sits in it, w / largest w of the step. Entries once seen are followed: a line in every later round, whatever their end.
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, Serialization, Printf; const BG = BarrierGPU
"y <- distances after the round (limits), t of the walls after it; 1 where there is none"
function ends_kernel!(y, f, x, w, b, F, G, nx, mx, ns)
    a = Int(BG.threadIdx().x) + (Int(BG.blockIdx().x) - 1) * BG.NL; t = Int(BG.blockIdx().y); a <= size(y, 1) || return; t2 = BG.after(t, size(x, 2)); n = nx + ns; m = mx + 2ns; D(i, s) = @inbounds f[i, s] - 2x[i, s]
    @inbounds if a <= mx; d = 0.0; for p in G.rows.p[a]:G.rows.p[a+1]-1; i = Int(G.rows.i[p]); d = BG.dot_on(d, G.rows.v[p], i <= n ? D(i, t) : D(i - ns, t2)); end; y[a, t] = b.u[a, t] + d
    elseif a <= m; y[a, t] = b.u[a, t] + (a <= mx + ns ? D(nx + a - mx, t) : -D(nx + a - mx - ns, t))
    else; h = b.wt[a-m, t]; y[a, t] = h == 0 ? 1.0 : abs(h) + sqrt(w[a, t] / F.k) * copysign(1.0, h) * (D(nx + a - m, t2) - D(nx + a - m, t)); end; return
end
"names of the coordinates of a step (order of the problem) and of the limits, from their coordinates; R: the problem"
function namer(R, d)
    N = R.N; c = collect(1:N); for _ in 1:N; o = copy(c); for (i, j) in zip(R.bus0, R.bus1); c[i] = c[j] = min(c[i], c[j]); end; o == c && break; end; units = findall(>(1e-6), R.Acap); st = findall(>(1e-6), R.ks); (; T, nx, mx, ns) = d.dims
    what = [[(:angle, n, n) for n in 1:N if c[n] != n]; [(:link, k, 0) for k in 1:length(R.kcap)]; [(:unit, g, R.unode[g]) for g in units]; [(:shed, n, n) for n in 1:N]]; length(what) == nx || error("coordinates of a step: $(length(what)), not $nx"); place = d.observables.place; ns == length(st) || error("stores")
    coordinate(i, t) = (p = place[(t-1)*nx+i] - ns * T; q = what[mod1(p, nx)]; fld1(p, nx) == t || error("step"); q)
    store(q) = (s = st[q]; @sprintf("%s %d at node %d (%.4g MW, %.3g h)", R.scar[s], q, R.snode[s], R.ks[s], R.h[s])); M = d.rows
    function limit(a, t)
        a > mx + 2ns && return "wall of the kink, " * store(d.stores[a-mx-2ns]); a > mx && return (a > mx + ns ? "level, upper, " : "level, lower, ") * store(d.stores[mod1(a - mx, ns)]); P = M.p[a]:M.p[a+1]-1; X = [(coordinate(M.i[p], t), M.v[p]) for p in P if M.i[p] <= nx]; S = unique([mod1(M.i[p] - nx, ns) for p in P if M.i[p] > nx])
        isempty(X) && return "charge or release, " * join(store.(S), "; ") * @sprintf(", factor %.3g of the level's change", M.v[last(P)]); k = unique(first.(first.(X)))
        if length(X) == 1; (w, v) = X[1]; w[1] === :unit && return (v > 0 ? "unit, lower, " : "unit, upper, ") * @sprintf("%s at node %d (%.4g MW)", R.ucar[w[2]], w[3], R.Acap[w[2]]); w[1] === :shed && return "shed at node $(w[2])"; w[1] === :link && return (v > 0 ? "link, lower, " : "link, upper, ") * "$(w[2]): $(R.lbus0[w[2]]) - $(R.lbus1[w[2]]) ($(R.kcap[w[2]]) MW)"; end
        k == [:angle] && isempty(S) && return "line, angles at nodes " * join((w[3] for (w, _) in X), ", ") * @sprintf(" (factors %s)", join((@sprintf("%.3g", v) for (_, v) in X), " ")); at = [w[2] for (w, _) in X if w[1] === :shed]; return "dump at node " * join(at, ",") * " ($(count(q -> q[1][1] === :unit, X)) units, stores: " * join(store.(S), "; ") * ")"
    end
    return limit
end
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[4:end]); all(in(("rounds", "same")), keys(o)) || error("options"); d, s = deserialize(a[2]), deserialize(a[3]); name = namer(deserialize(a[1]), d); same = haskey(o, "same") ? (r = deserialize(o["same"]); (; r.gauss.tests, r.gauss.cg.its)) : nothing
    P = BG.Problem(d); BG.fits(P, BG.needs_chain(P)); C = BG.Chain(BG.Solver(P), d; s.x, s.gauss.z, s.u, seed=100s.seed + (s.start == "A" ? 1 : 2), s.round); S = C.S; (; T, nx, mx, ns, ml) = P.dims; m = mx + 2ns; seen = Tuple{Int,Int}[]; count_ = Dict{Tuple{Int,Int},Vector{Int}}(); first_ = s.passes
    for i in 1:parse(Int, get(o, "rounds", "24"))
        C.round += 1; K = BG.Keys(C.seed, C.round); q = BG.inputs(C, K); BG.refresh!(C); BG.shift!(C, K); BG.auxiliaries!(C, K); BG.setup!(S, C.w); C.solved = BG.solve!(S, q); ok = BG.test!(C, K, C.solved.why !== :number); l = C.last      # `round!`, looked at before the move
        now_ = CUDA.zeros(Float64, ml, T); @cuda threads=BG.NL blocks=(BG.grid(ml), T) ends_kernel!(now_, S.v.f, C.x, q.w, q.b, C.F, P.G, nx, mx, ns); out = [(Int(z[1]), Int(z[2])) for z in Tuple.(Array(findall(now_ .<= 0)))]
        agree = same === nothing ? "" : (j = first_ + i; j > length(same.its) ? "" : (l.ok, l.outside, l.walls) == Tuple(same.tests[j]) && C.solved.its == same.its[j] ? "; as recorded" : "; RECORDED: accepted, below 0, walls $(same.tests[j]), $(same.its[j]) iterations")
        @printf("round %d: %s, %d at or below 0 (test: %d, of them walls %d, limits without a variable %d); %d iterations; log ratio without the limits below 0 %.3g%s\n", C.round, ok ? "accepted" : "refused", length(out), l.outside, l.hit, l.unseen, C.solved.its, l.logw + l.kink + l.fix, agree)
        for z in unique([out; seen]); (r, t) = z; top = maximum(@view C.w[:, t]); at(X, i, j) = Array(view(X, i:i, j:j))[1]; w = at(C.w, r, t); y = at(now_, r, t)
            if r > m; h = at(C.wt, r - m, t); @printf("   %s row %d step %d: t %.4g -> %.4g, w %.3g, share %.2g | %s%s\n", y <= 0 ? "BELOW 0" : "       ", r, t, abs(h), y, w, w / top, name(r, t), h == 0 ? " (no wall in this round)" : "")
            else; u = at(C.u, r, t); k = r <= mx ? C.F.k : C.F.kw; @printf("   %s row %d step %d: u %.4g -> %.4g, t %.4g, score %.2f, w %.3g, share %.2g | %s\n", y <= 0 ? "BELOW 0" : "       ", r, t, u, y, u * sqrt(w / k), at(C.z, r, t), w, w / top, name(r, t)); end; y <= 0 && push!(get!(() -> Int[], count_, z), C.round); end
        union!(seen, out); CUDA.unsafe_free!(now_); ok && BG.take!(C); flush(stdout)
    end
    println("\nentries at or below 0, and in which rounds:"); for (z, l) in sort(collect(count_); by=x -> -length(x[2])); println("  row $(z[1]) step $(z[2]): rounds $(join(l, " ")) | ", name(z...)); end
end
main(ARGS)
