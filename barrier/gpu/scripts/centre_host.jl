# From a problem file to what the search for the centre needs (src/centre.jl), on the CPU: patterns, first blocks (nodes side by side) and parts of the grid, and the far start; with the functions of barrier/src, which this environment can load as far as they go here.
module Host
using LinearAlgebra, SparseArrays, Random, Statistics, Printf, Serialization
for f in ("order", "line", "core", "pairs", "build", "local", "thin", "cg", "real"); include(joinpath(@__DIR__, "..", "..", "src", f * ".jl")); end
end
include("pick.jl"); pick!(Host, joinpath(@__DIR__, "..", "..", "src", "gauss.jl"), (:contrasts, :push_signs, :pushed)); pick!(Host, joinpath(@__DIR__, "..", "..", "scripts", "stage_c.jl"), (:moments,))      # gauss.jl does not load here
"nothing, or why the contrasts of two problems are not the same quantities: grid, cuts, units, stores and the year have to agree, the number of steps need not"
function other_contrasts(a, b, cuts)
    use(d) = (u = findall(>(1e-6), d.Acap); s = findall(>(1e-6), d.ks); ((d.N, d.T * d.dt), Tuple(Set.(d.cuts[c]) for c in cuts), (d.ucar[u], d.unode[u]), (d.scar[s], d.snode[s]), (d.Acap[u], d.ks[s], d.h[s]))); x, y = use(a), use(b)
    for (what, p, q) in zip(("nodes or hours", "cuts", "units", "stores"), x, y); p == q || return what; end; return all(size(p) == size(q) && isapprox(p, q; rtol=1e-6) for (p, q) in zip(x[5], y[5])) ? nothing : "capacities"
end
"""
What stage_c.jl keeps of its push (without `start`), and the contrasts G; one state of the file in memory at a time. from: the problem file of these states if they have other time steps than R: the values of the contrasts are taken with its own contrasts (energies of a year, first against second half: the same
quantities, `other_contrasts`), G is R's.
"""
function push_of(R, file, cuts, D, signs, from=nothing)
    names, G = Host.contrasts(R, cuts); signs in ("plus", "auto") || error("signs"); H = G
    if from !== nothing; d = deserialize(from); why = other_contrasts(R.d, d, cuts); why === nothing || error("$from: other $why"); n, H = Host.contrasts(Host.real_system(d; burn=false), cuts); n == names || error("$from: other contrasts"); end; m = Host.moments(file, H); s = signs == "auto" ? Host.push_signs(m.K)[1] : ones(Int, length(names)); return (; names, D, file, m..., signs=s, rows=s .* (m.K * s)), G
end
"the system without the kinks in the cost of its stores (`straight` of volumetric.jl, which does not load here)"
straight(sys) = Host.System((k === :lines ? [Host.StoreLines(s.node, s.ein, s.eout, s.lev, s.ch, s.gas, s.lim, s.dump, 0.0, s.inflow) for s in sys.lines] : getfield(sys, k) for k in fieldnames(Host.System))...)
csr_(v) = (p = cumsum([1; length.(v)]); (; p, i=Int[x[1] for l in v for x in l], v=Float64[x[2] for l in v for x in l]))
"d: a problem file; far: its start, 1 or 3 as stage_c.jl has them. Fields as `fixed` in cpu_side.jl makes them, and x (positions of the plan), place (position -> coordinate of the polytope), lperm (position -> limit), base (part of the grid per store), lists (first blocks), all stores in the order of `stores`. push (file, cuts, D, signs[, problem of the states]) and side: the cost pushed along the contrasts of the states in `file`, as push= of stage_c.jl."
function centre_data(d, far; zones, region=4, side=0, push=nothing)
    threads = Host.BLAS.get_num_threads(); Host.BLAS.set_num_threads(1); R = Host.real_system(d; burn=false); sys = straight(R.sys); W = Host.weigh(sys, "zero"); pushed = nothing      # one thread: the bits of stage_c.jl
    if push !== nothing; pushed, F = push_of(R, push...); W = Host.Polytope(W.A, W.a0, Host.pushed(R, side, F, pushed.sd; pushed.D, pushed.signs), W.b, W.beta); end; Host.BLAS.set_num_threads(threads); lp = Host.LocalPlan(sys, W); x = Host.from_device(R, d.states[1], far; inner=0.02); C = Host.Chain(lp, x; k=1); G = Host.Cheap(C, sys, region; zones, dense=48, split=true, few=typemax(Int), sums=true, zsums=true, forces=true)      # few: all labels are parts of the grid
    st = lp.step; P = st.S; Y = lp.pl.year; base = copy(G.coarse.zone); lists = [collect(Q.o+1:Q.o+Q.tree.b) for Q in G.regions]; zone = Host.split_labels([i for (i, l) in enumerate(lists) for _ in l], base, 16)
    return (; dims=(; lp.T, lp.nx, lp.mx, ns=length(G.stores), m0=length(st.a0), r=maximum(zone)), k=1.0, kap=1.0, tol=1e-2, lag=2, most=1000, bc=copy(lp.pl.bc), a0=copy(lp.pl.a0), ref=zeros(length(lp.pl.bc)), rows=(; Y.rows[1].p, Y.rows[1].i, Y.rows[1].v), stores=copy(G.stores), g=csr_(G.g),
        step=(; st.Ap, st.Ai, st.Av, P.Lp, P.Li, P.Rp, P.Rj, P.Rpos, P.first, P.depth, st.asm_ptr, st.asm), blocks=length.(lists), zone, base, lists, node=[sys.lines[q].node for q in G.stores], x=copy(C.x), place=copy(lp.pl.S.perm), lperm=copy(lp.pl.lperm), side, push=pushed)
end
"the CPU's random numbers of a pass (`leverages`): number i of pass `key`, in the plan's order"
cpu_normals(d, seed, key, i) = Host.randn(Host.keyed(seed, key, 1 << 27, i), length(d.lperm))[d.lperm]
"""
What the end of a search must hold, made anew from x on the CPU with loops of its own (x, p, w in the plan's order): the least distance, the largest |p u - w| / max(w, 0.1), the largest |beta c - A'p| / (|beta c| + |A|'p), and the distances.
"""
function check_centre(d, x, p, w)
    (; T, nx, mx, ns) = d.dims; M = d.rows; u = copy(d.a0); r, D = zeros(length(x)), zeros(length(x)); lev(q, t) = nx * T + (q - 1) * T + t; at(i, t) = i <= nx ? (t - 1) * nx + i : i <= nx + ns ? lev(i - nx, t) : lev(i - nx - ns, mod1(t + 1, T)); add!(j, a, v) = (u[a] += v * x[j]; r[j] += v * p[a]; D[j] += abs(v) * p[a])
    for t in 1:T, a in 1:mx, k in M.p[a]:M.p[a+1]-1; add!(at(M.i[k], t), (t - 1) * mx + a, M.v[k]); end
    for q in 1:ns, t in 1:T; a = mx * T + 2 * ((q - 1) * T + t) - 1; add!(lev(q, t), a, 1.0); add!(lev(q, t), a + 1, -1.0); end
    return (; low=minimum(u), miss=maximum(abs(p[a] * u[a] - w[a]) / max(w[a], 0.1) for a in eachindex(u)), dual=maximum(abs(d.bc[j] - r[j]) / (abs(d.bc[j]) + D[j]) for j in eachindex(x)), u)
end
