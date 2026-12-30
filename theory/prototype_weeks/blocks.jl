# 36 §36.5, §36.6; X68, X69. The year cut at fixed dates into blocks that know of each other only through the stored energies at the cuts.
#
# The year is the system of barrier/src (`free_dispatch`): distances u = A x + a00 + H kappa of a step's limits, every step the same rows and coordinates, the level of a store at the start of a step one coordinate.
# A cut at step t takes the levels at the start of t, all stores alike, out of the coordinates: they become constants s of the two blocks beside it. A block has the limits of its steps and the coordinates that are left
# in them, so nothing of the model is built anew. The year is a ring, so NB cuts make NB blocks; NB = 1 means no cut at all: law A by the same code.
#
#   Phi(kappa, s) = sum over the blocks of max_x [ -beta c.x + sum log u ]  - beta c_s.s
#
# Every limit of the year is in exactly one block, those of the levels at a cut too (as constants of the block that begins there). So max over s of Phi is the centre value of the year, exactly.
using LinearAlgebra, SparseArrays, Statistics
const BR = Barrier

struct Year
    F::BR.FreeDispatch; T::Int; ms::Int                   # steps, limits per step
    A::SparseMatrixCSC{Float64,Int}; H::SparseMatrixCSC{Float64,Int}; a00::Vector{Float64}; bc::Vector{Float64}; beta::Float64
    lev::Matrix{Int}; hi::Matrix{Int}                     # (store, step): coordinate of the level at the start of the step, its upper limit
    order::Vector{Int}                                    # place of a step's own coordinates in the elimination, 0 for levels
    step::Vector{Int}                                     # step of every coordinate
end
function Year(F::BR.FreeDispatch)
    sys = F.R.sys; T = sys.T; P = BR.weigh(sys, "zero"); A = P.A; m, n = size(A); ms = m ÷ T; k = length(F.caps)
    ia, ja, va = Int[], Int[], Float64[]; for j in 1:k, (Q, h) in F.parts[j], t in eachindex(h), b in axes(Q, 1); push!(ia, Q[b, t]); push!(ja, j); push!(va, h[t]); end
    lev = F.R.idx.lev; hi = reduce(vcat, [permutedims(l.lim[2, :]) for l in sys.lines]); step = zeros(Int, n); At = copy(A'); for a in 1:m, z in nzrange(At, a); step[At.rowval[z]] = (a - 1) ÷ ms + 1; end
    for t in 1:T, i in axes(lev, 1); step[lev[i, t]] = t; end
    # a step's own coordinates, by minimum degree in the matrix of step 1; the same order in every step (they are built in the same order)
    isl = falses(n); isl[lev] .= true; own = [Int[] for _ in 1:T]; for j in 1:n; isl[j] || push!(own[step[j]], j); end; B = A[1:ms, own[1]]; p = cholesky(Symmetric(B'B + 1e-3I)).p; order = zeros(Int, n); for t in 1:T; length(own[t]) == length(p) || error("steps differ"); order[own[t][p]] .= 1:length(p); end
    return Year(F, T, ms, A, sparse(ia, ja, va, m, k), F.a00, P.beta .* P.c, P.beta, lev, hi, order, step)
end
ncaps(Y::Year) = size(Y.H, 2)
nstores(Y::Year) = size(Y.lev, 1)
"what a store can hold at capacities c, MW x step"
contents(Y::Year, c) = [Y.a00[Y.hi[i, 1]] + dot(view(Y.H, Y.hi[i, 1], :), c) for i in 1:nstores(Y)]

mutable struct Block
    steps::UnitRange{Int}; rows::UnitRange{Int}; cols::Vector{Int}      # limits and free coordinates of the year; the latter in the order of elimination
    A::SparseMatrixCSC{Float64,Int}; At::SparseMatrixCSC{Float64,Int}; Aabs::SparseMatrixCSC{Float64,Int}
    bc::Vector{Float64}; free::BitVector                  # free: limits that a free coordinate enters; the others are constants, their price is 1 / u
    M::SparseMatrixCSC{Float64,Int}; fac::Any             # lower half of A'hA, scaled to diagonal 1
    a::Vector{Float64}; x::Vector{Float64}; s::Vector{Float64}; p::Vector{Float64}      # constants at the present capacities and levels; the way's point: distances s and prices p are unknowns of their own
    made::Int; seconds::Float64; fails::Int               # Newton steps so far
end
Base.length(B::Block) = length(B.steps)

struct Weeks
    Y::Year; first::Vector{Int}; B::Vector{Block}; cut::Matrix{Int}      # first step of every block; cut: (store, block) coordinate of the level at the start of the block; empty for one block
    S::SparseMatrixCSC{Float64,Int}                       # limits x levels at the cuts
    bcs::Vector{Float64}
end
"the first steps of nb blocks of (nearly) equal length"
starts(T, nb) = [findfirst(t -> (t - 1) * nb ÷ T + 1 == b, 1:T) for b in 1:nb]
function Weeks(Y::Year, nb::Int)
    T = Y.T; f = starts(T, nb); cut = nb == 1 ? zeros(Int, nstores(Y), 0) : Y.lev[:, f]; held = falses(size(Y.A, 2)); held[cut] .= true
    late = maximum(Y.order) + 1; key(j) = Y.order[j] > 0 ? (0, Y.step[j], Y.order[j]) : (1, Y.step[j], j)      # every step by itself, then the levels along the time
    At = copy(Y.A'); blocks = Block[]
    for b in 1:nb
        st = f[b]:(b == nb ? T : f[b+1] - 1); rows = (first(st)-1)*Y.ms+1:last(st)*Y.ms; seen = unique(At.rowval[nzrange_(At, rows)]); cols = sort!([j for j in seen if !held[j]]; by=key)
        A = Y.A[rows, cols]; Aabs = abs.(A); M = tril(Aabs'Aabs); push!(blocks, Block(st, rows, cols, A, copy(A'), Aabs, Y.bc[cols], vec(sum(Aabs; dims=2)) .> 0, M, nothing, zeros(length(rows)), zeros(length(cols)), ones(length(rows)), ones(length(rows)), 0, 0.0, 0))
    end
    sum(B -> length(B.cols), blocks) + length(cut) == size(Y.A, 2) || error("a coordinate in no block or in two"); return Weeks(Y, f, blocks, cut, Y.A[:, vec(cut)], Y.bc[vec(cut)])
end
nzrange_(At, rows) = At.colptr[first(rows)]:At.colptr[last(rows)+1]-1
"the constants of all blocks at capacities c and levels s (store, cut), MW x step"
function constants!(W::Weeks, c, s)
    a = W.Y.a00 .+ W.Y.H * c; isempty(s) || (a .+= W.S * vec(s)); for B in W.B; B.a .= @view a[B.rows]; end; return W
end

"lower half of A'diag(h) A, scaled to diagonal 1; returns the scale"
function assemble!(B::Block, h, nt=1)
    A, At, M = B.A, B.At, B.M; n = size(A, 2); d = zeros(n); @inbounds for j in 1:n; e = 0.0; for z in nzrange(A, j); e += h[A.rowval[z]] * A.nzval[z]^2; end; d[j] = 1 / sqrt(e); end
    part(r) = (w = zeros(n); @inbounds for j in r
        for z in nzrange(A, j); a = A.rowval[z]; v = h[a] * A.nzval[z]; for y in nzrange(At, a); i = At.rowval[y]; w[i] += v * At.nzval[y]; end; end
        for z in nzrange(M, j); i = M.rowval[z]; M.nzval[z] = w[i] * d[i] * d[j]; end; for z in nzrange(A, j), y in nzrange(At, A.rowval[z]); w[At.rowval[y]] = 0.0; end; end)
    nt == 1 ? part(1:n) : (q = round.(Int, range(0, n; length=4nt + 1)); Threads.@threads :dynamic for i in 1:4nt; part(q[i]+1:q[i+1]); end); return d
end
"factor of A'diag(h) A; a solve with it is refined on the matrix as it is until the correction is small in the norm of the matrix"
function factor!(B::Block, h, nt=1)
    d = assemble!(B, h, nt); M = Symmetric(B.M, :L); B.fac === nothing && (B.fac = cholesky(M; perm=1:size(M, 1), shift=1.0, check=false))      # the shift only makes the pattern factor
    cholesky!(B.fac, M; check=false); if !issuccess(B.fac); B.fails += 1; cholesky!(B.fac, M; shift=1e-11, check=false); issuccess(B.fac) || error("factor lost"); end
    return (; d, h)
end
function solve(B::Block, K, b; most=6)
    y = zeros(length(b)); r = copy(b); u = zeros(length(K.h)); for i in 1:most
        z = K.d .* (B.fac \ (K.d .* r)); e = dot(z, r); y .+= z; mul!(u, B.At', y); u .*= K.h; mul!(r, B.At, u); r .= b .- r; e <= 1e-16 * dot(y, b) && break; end
    return y
end

"""
The way of one block to its centre: Newton on s p = 1 of every limit (theory/scripts/curve.jl): after a step the one of s and p that grows takes its part of the full step, the other is 1 over it, so no step length is needed. A step whose W = sum d^2 / (1 + |d|), d = ds / s,
is larger than the last one's is shortened to the ratio, at least 1/4. Ends as today's, also before the first step: every |u / s - 1| < off and the balance A'p = beta c within `dual` of the size of its terms. g: s p = g instead (cold starts). watch: called after every step; true ends the way there, x may still be outside then.
Returns the number of steps, or -1.
"""
function centre!(B::Block; off=0.01, dual=0.01, most=80, g=1.0, nt=1, guard=0.25, watch=nothing, only_test=false)
    t0 = time_ns(); done(n) = (B.seconds += (time_ns() - t0) / 1e9; n); A, At = B.A, B.At; f = B.free; a, x, s, p = B.a, B.x, B.s, B.p; m, n = size(A); u, ds, D, e = zeros(m), zeros(m), zeros(n), zeros(n); last_W = Inf
    test() = (mul!(u, At', x); u .+= a; mul!(e, At, p); mul!(D, B.Aabs', p); (maximum(i -> abs(u[i] / s[i] - 1), 1:m), maximum(j -> abs(B.bc[j] - e[j]) / (abs(B.bc[j]) + D[j]), 1:n)))
    @inbounds for i in 1:m; if !f[i]; a[i] > 0 || return done(-1); s[i] = a[i]; end; p[i] = g / s[i]; end; o, r = test(); most > 1 && o < off && r < dual && return done(0); only_test && return done(-1)      # most = 1: a step is wanted in any case
    for step in 1:most
        mul!(e, At, p); rd = B.bc .- e; rp = u .- s; h = p ./ s; K = factor!(B, h, nt); mul!(e, At, h .* rp); y = solve(B, K, -e .- rd); mul!(ds, At', y); ds .+= rp
        l = 1.0; W = 0.0; for i in 1:m; d = abs(ds[i] / s[i]); W += d^2 / (1 + d); end; W > last_W && (l = max(guard, last_W / W)); last_W = W; x .+= l .* y; ds .*= l
        @inbounds for i in 1:m; if ds[i] > 0; s[i] += ds[i]; p[i] = g / s[i]; else; p[i] = (g - p[i] * ds[i]) / s[i]; s[i] = g / p[i]; end; end
        o, r = test()
        B.made += 1; watch === nothing || watch(step, W, l, o, r) === true && return done(step); o < off && r < dual && return done(step)
    end
    return done(-1)
end
"value, distances: the point itself, not s"
value(B::Block) = (u = B.At' * B.x .+ B.a; minimum(u) > 0 || error("outside"); sum(log, u) - dot(B.bc, B.x))

"All blocks to their centres, side by side, the longest first. Returns the steps of each (-1: no centre)."
function centres!(W::Weeks; nt=Threads.nthreads(), kw...)
    n = zeros(Int, length(W.B)); length(W.B) == 1 && return [centre!(W.B[1]; nt, kw...)]; Threads.@threads :greedy for b in sortperm(length.(W.B); rev=true); n[b] = centre!(W.B[b]; kw...); end; return n
end
"Newton steps in years: every block's steps times its share of the year"
years(W::Weeks, n) = sum(abs(n[b]) * length(W.B[b]) for b in eachindex(n)) / W.Y.T
prices(W::Weeks) = (p = zeros(length(W.Y.a00)); for B in W.B; p[B.rows] .= B.p; end; p)
"Phi, its derivatives by the capacities (levels held) and by the levels at the cuts"
function phi(W::Weeks, s)
    p = prices(W); return (; value=sum(value, W.B) - dot(W.bcs, vec(s)), kap=W.Y.H' * p, s=reshape(W.S' * p .- W.bcs, size(s)))
end

"The point of all blocks as vectors of the year: coordinates (levels at the cuts: s), distances, prices; and back. The distances of a block that has arrived are its u."
function point(W::Weeks, s)
    x = zeros(size(W.Y.A, 2)); d = zeros(size(W.Y.A, 1)); p = zero(d); for B in W.B; x[B.cols] .= B.x; d[B.rows] .= B.s; p[B.rows] .= B.p; end; x[vec(W.cut)] .= vec(s); return (; x, s=d, p)
end
put!(W::Weeks, z) = (for B in W.B; B.x .= @view z.x[B.cols]; B.s .= @view z.s[B.rows]; B.p .= @view z.p[B.rows]; end; W)
"levels at the cuts of a point"
cuts(W::Weeks, z) = z.x[W.cut]

"A first point of the year at capacities c: levels half way, the rest 0, and the products s p = g lowered from far above 1. W: one block. Returns the steps."
function cold!(W::Weeks, c; nt=Threads.nthreads())
    B = only(W.B); Y = W.Y; constants!(W, c, zeros(nstores(Y), 0)); x = zeros(size(Y.A, 2)); for (i, e) in enumerate(contents(Y, c)); x[Y.lev[i, :]] .= e / 2; end; B.x .= x[B.cols]; B.s .= max.(B.At' * B.x .+ B.a, 100.0)
    return sum(g -> (n = centre!(B; g, nt, most=200); n > 0 || error("cold!: no centre at g = $g"); n), (1e5, 1e4, 1e3, 1e2, 1e1, 1.0))
end

"""
What a store can do in a step, whatever the rest does (shed has no limit, so nothing else can make a dispatch impossible): its level changes by lo to hi and stays between 0 and its content. Read from the limits that levels of one store alone enter, all of the form
f (e(t+1) - e(t)) + a >= 0. Rows and factors: `Moves`; the numbers at given constants: `rates`.
"""
struct Moves; row::Vector{Int}; store::Vector{Int}; step::Vector{Int}; f::Vector{Float64}; end
function Moves(Y::Year)
    who = zeros(Int, size(Y.A, 2)); at = zero(who); for i in 1:nstores(Y), t in 1:Y.T; who[Y.lev[i, t]] = i; at[Y.lev[i, t]] = t; end; M = Moves(Int[], Int[], Int[], Float64[]); At = copy(Y.A')
    for a in axes(Y.A, 1)
        z = nzrange(At, a); j = At.rowval[z]; v = At.nzval[z]; length(j) == 2 && all(>(0), who[j]) && who[j[1]] == who[j[2]] || continue; t = (a - 1) ÷ Y.ms + 1; now = at[j[1]] == t && !(Y.T == 1) ? 1 : 2; at[j[now]] == t && at[j[3-now]] == mod1(t + 1, Y.T) && v[1] ≈ -v[2] || error("a limit of another form")
        push!(M.row, a); push!(M.store, who[j[1]]); push!(M.step, t); push!(M.f, v[3-now])
    end
    return M
end
function rates(Y::Year, M::Moves, a)
    lo, hi = fill(-Inf, nstores(Y), Y.T), fill(Inf, nstores(Y), Y.T)
    for (r, i, t, f) in zip(M.row, M.store, M.step, M.f); f > 0 ? (lo[i, t] = max(lo[i, t], -a[r] / f)) : (hi[i, t] = min(hi[i, t], -a[r] / f)); end; return lo, hi
end
"""
Where every store can be at the end of every block if it begins at s: (lo, hi)[store, block]. A block has a centre exactly if the next cut's level lies strictly between. a: constants of the limits at these capacities.
"""
function reach(W::Weeks, M::Moves, c, s)
    Y = W.Y; dlo, dhi = rates(Y, M, Y.a00 .+ Y.H * c); E = contents(Y, c); lo, hi = copy(s), copy(s)
    for (b, B) in enumerate(W.B), t in B.steps; for i in axes(s, 1); l, h = lo[i, b] + dlo[i, t], hi[i, b] + dhi[i, t]; t == last(B.steps) || (l = max(l, 0.0); h = min(h, E[i])); lo[i, b], hi[i, b] = l, h; end; end; return lo, hi
end
"which stores have possible levels s at capacities c?"
function inside(W::Weeks, M::Moves, c, s)
    E = contents(W.Y, c); lo, hi = reach(W, M, c, s); nb = size(s, 2); return [all(0 < s[i, b] < E[i] && lo[i, b] < s[i, mod1(b + 1, nb)] < hi[i, b] for b in 1:nb) for i in axes(s, 1)]
end
possible(W::Weeks, M::Moves, c, s) = all(inside(W, M, c, s))
