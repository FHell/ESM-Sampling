# 27 §27.11: curvature of the price function over the capacities at the centre of the capacity solver, the dispatch eliminated. Uses barrier/src as it is; one solve per capacity.
#   julia --project=. -t 16 theory/scripts/check_capacity_curvature.jl DATA FACTOR OUT.bin      (40 nodes daily: factor 3.97, minutes; 256: 20.9, one to two hours)
#   … OUT.bin part=i/q: only every q-th column, for large grids
#   … OUT.bin STATE.txt: with the capacities held near those of a state of a run (extract_capacity_states.jl)
# OUT.bin: Int64 k; N = (M^-1) over the capacities, k x k; weight of the capacities' own bounds; capacity; lo; hi; cost (all Float64). OUT.bin.txt: carrier, node, store or not
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Random; const BR = Barrier; BLAS.set_num_threads(1)
d = deserialize(ARGS[1]); out = ARGS[3]; weigh = ARGS[end] == "weights"; weigh && pop!(ARGS); piece = startswith(ARGS[end], "part=") ? parse.(Int, split(pop!(ARGS)[6:end], "/")) : Int[]      # weights: limits weighted by 29 §29.8 instead of 1 each
if length(ARGS) > 3      # capacities pinned to those of a state, 10 % up and down; all of them, in the same order
    L = split.(readlines(ARGS[4])); f = d.free; g_ = [f.gens; f.stores]; length(L) == length(g_) && all(l[1] == string(q.carrier) && l[2] == string(q.node) for (l, q) in zip(L, g_)) || error("other capacities")
    pin(q, l) = (c = parse(Float64, l[3]); merge(q, (; lo=0.9c, hi=1.1c))); ng = length(f.gens); d = merge(d, (; free=merge(f, (; gens=[pin(q, l) for (q, l) in zip(f.gens, L[1:ng])], stores=[pin(q, l) for (q, l) in zip(f.stores, L[ng+1:end])]))))
end
F = BR.free_system(d; start=0.5, factor=parse(Float64, ARGS[2])); k = length(F.caps); @printf("beta %.3g\n", F.P.beta)
V = BR.Joint(F; tiny=true, zones=1, split=true, project=true, rel=1e-2, tol=0.0); P = F.P; pl = V.pl; m, n = BR.nlimit(P), BR.ncoord(P); most = k
x = F.x0[pl.S.perm]; s = (P.A * F.x0 .+ P.a0)[pl.lperm]; t0 = time(); r = BR.weighted_centre(V, ones(m), x, s, 1 ./ s; tol=0.1, most=900)
@printf("centre: ok %s, %d steps, %d iterations, %.0f s, cost %.8g; %d capacities\n", r.ok, r.steps, sum(V.its), time() - t0, BR.total_cost(F, r.x[invperm(pl.S.perm)]), k); flush(stdout)
W = ones(m)
if weigh      # weights that add up to n: 29 §29.8, exponent 0.35, 32 probes per pass; the last passes averaged
    e = 0.35; rng = Xoshiro(1); probes = 32
    for pass in 1:7
        half = W .^ (e / 2); BR.matrix!(V, W .^ e ./ r.u .^ 2); new = zeros(m); b, y = zeros(n), zeros(m)
        for _ in 1:probes; BR.columns!(b, V.B, half .* randn(rng, m) ./ r.u, V.n); BR.rows!(y, V.B, BR.solve(V, b; tol=0.0, rel=1e-3), V.n); new .+= (half .* y ./ r.u) .^ 2 ./ probes; end
        new .= max.(new, 1e-3); global W = pass == 1 ? new : pass <= 3 ? sqrt.(W .* new) : W .+ (new .- W) ./ (pass - 3); s_ = r.u; global r = BR.weighted_centre(V, W, r.x, s_, W ./ s_; tol=0.1, most=900)
        @printf("weights, pass %d: sum of the new ones / n %.4f, of those used %.4f; centre ok %s, %d steps, cost %.8g, %.0f s\n", pass, sum(new) / n, sum(W) / n, r.ok, r.steps, BR.total_cost(F, r.x[invperm(pl.S.perm)]), time() - t0); flush(stdout)
    end
end
u = r.u; BR.matrix!(V, W ./ u .^ 2); pl.S.perm[n-k+1:n] == n-k+1:n || error("capacities not at the end"); its0 = length(V.its)
c = r.x[n-k+1:n]; lo, hi = [q.lo for q in F.caps], [q.hi for q in F.caps]; own = zeros(k); let wl = W[invperm(pl.lperm)]; for j in 1:k; own[j] = wl[m-2k+j] / (c[j] - lo[j])^2 + wl[m-k+j] / (hi[j] - c[j])^2; end; end
open(out * ".txt", "w") do io; for q in F.caps; println(io, q.carrier, " ", q.node, " ", q.store > 0 ? "store" : "unit"); end; end
column(j; rel=1e-6) = (b = zeros(n); b[n-k+j] = 1.0; y = BR.solve(V, b; tol=0.0, rel); y[n-k+1:n])
if !isempty(piece)      # part=i/q: columns i, i + q, ...; written every 20 columns, a restarted job goes on from there; put together by check_capacity_groups.py assemble
    i, q = piece; js = i:q:k; file = out * ".part$(i)of$q"; old = isfile(file) ? open(io -> (read(io, Int64); done = read(io, Int64); skip(io, 40k); read!(io, zeros(k, done))), file) : zeros(k, 0); cols = [old[:, l] for l in axes(old, 2)]; @printf("part %d of %d: %d columns, %d there\n", i, q, length(js), length(cols)); flush(stdout)
    for l in length(cols)+1:length(js)
        push!(cols, column(js[l]; rel=3e-6)); (l % 20 == 0 || l == length(js)) || continue
        open(file * "-tmp", "w") do io; write(io, Int64(k), Int64(l), own, c, lo, hi, [Float64(q.cost) for q in F.caps], reduce(hcat, cols)); end; mv(file * "-tmp", file; force=true); @printf("  %d columns, %.0f s, %d iterations per solve\n", l, time() - t0, round(Int, sum(V.its[its0+1:end]) / (length(V.its) - its0))); flush(stdout)
    end
    @printf("part written, %.0f s\n", time() - t0); exit()
end
N = zeros(k, most); for j in 1:most; b = zeros(n); b[n-k+j] = 1.0; y = BR.solve(V, b; tol=0.0, rel=1e-6); N[:, j] .= @view y[n-k+1:n]; j % 50 == 0 && (@printf("  %d columns, %.0f s, %d iterations per solve\n", j, time() - t0, round(Int, sum(V.its[its0+1:end]) / j)); flush(stdout)); end
most == k && @printf("largest asymmetry %.1e of the diagonal\n", maximum(abs(N[i, j] - N[j, i]) / sqrt(N[i, i] * N[j, j]) for i in 1:k, j in 1:k))
open(out, "w") do io; write(io, Int64(k), Int64(most), N, own, c, lo, hi, [Float64(q.cost) for q in F.caps]); end
@printf("written, %.0f s\n", time() - t0)
