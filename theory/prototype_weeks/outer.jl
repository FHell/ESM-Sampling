# X68: the centre of the year from the centres of its blocks, the levels at the cuts solved for (36 §36.5). Law A, nothing of the ensemble changes.
#
# (1) every block goes to its centre with the levels at the cuts held; (2) one Newton step in these levels; repeat. The matrix of (2) is the year's with everything inside the blocks eliminated, its force the difference of the
# prices of stored energy on the two sides of a cut. Where all blocks are at their centres this is the full Newton step of the year, so it is computed as one (one factor of the year, 0.3 s at 40 nodes daily); on several
# cards it would be a block tridiagonal system. Its answer also moves the blocks' insides, from where they start again.
"error of the balance at the cuts, of the size of its terms: the end test of the ways, for the coordinates that no block has; and where it is largest (store, cut)"
function balance(W::Weeks)
    p = prices(W); g = W.S' * p .- W.bcs; r = abs.(g) ./ (abs.(W.bcs) .+ abs.(W.S)' * p); return maximum(r), CartesianIndices(W.cut)[argmax(r)]
end
"""
The share of the step ds to take: at most `part` of the way to where the levels stop being possible, at most 1. part = 0.95 (all that is needed to stay inside) is not enough: near that wall the blocks push back harder than the straight step foresees,
and the way goes to and fro for ever (seen at 256 nodes daily in half of the ways, with 12 blocks too). With 0.5 a distance to the wall at most halves in a step. One share for all stores: a share for every store by itself, as what is possible is
decided store by store, was tried and went to and fro for ever at the first way it was tried on (256 nodes daily, step 1098, 12 blocks), where the common share needs 3 steps.
"""
function longest(W::Weeks, M::Moves, c, s, ds; part=0.5)
    ok(h) = possible(W, M, c, s .+ h .* ds); ok(1 / part) && return 1.0; lo, hi = 0.0, 1 / part; for _ in 1:20; h = (lo + hi) / 2; ok(h) ? (lo = h) : (hi = h); end; return min(1.0, part * lo)
end
"""
From the point z (year vectors, a centre at capacities c0) to the centre at c. W1: the year as one block. first: :blocks, or :year for a full step before the blocks' first ways. Returns the point, whether it arrived, and per round: Newton steps of every block, balance at the cuts after them,
share of the outer step taken, its largest relative change of a level's distance to empty or full.
inner: how far the blocks go on their own, `off` as X68 has it. Larger: a block only goes on until every limit is within that share, where Newton's method converges fast, and full steps do the rest. The end test is the same.
"""
function outer!(W::Weeks, W1::Weeks, M::Moves, c, c0, z; off=0.01, dual=0.01, most=25, first=:blocks, inner=off, nt=Threads.nthreads(), show=(_...) -> nothing)
    E0, E = contents(W.Y, c0), contents(W.Y, c); s0 = cuts(W, z); s = s0 .* E ./ E0; none = zeros(nstores(W.Y), 0); rounds = NamedTuple[]; Y1 = W1.B[1]
    possible(W, M, c, s) || (s .= s0); possible(W, M, c, s) || return (; z, s, ok=false, rounds, why="the first levels are not possible")
    function step!()      # a Newton step of the year from where the blocks are
        x = point(W, s); put!(W1, x); constants!(W1, c, none); BLAS.set_num_threads(nt); centre!(Y1; most=1, nt); BLAS.set_num_threads(1); y = point(W1, none); ds = cuts(W, y) .- s; l = longest(W, M, c, s, ds)
        far = maximum(abs.(ds) ./ ifelse.(ds .< 0, s, E .- s)); s .+= l .* ds; l < 1 && (for (o, n) in ((x.x, y.x), (x.s, y.s)); n .= o .+ l .* (n .- o); end; y.p .= 1 ./ y.s); put!(W, y); return l, far
    end
    put!(W, z); constants!(W, c, s); l, far = first == :year ? step!() : (NaN, NaN)
    for round in 1:most
        constants!(W, c, s); n = centres!(W; off=inner, dual=max(dual, inner)); all(>=(0), n) || return (; z, s, ok=false, rounds, why="$(count(<(0), n)) blocks without a centre"); r, at = balance(W); there = r < dual && (inner == off || all(==(0), centres!(W; off, dual, only_test=true))); push!(rounds, (; n, r, at, l, far)); show(round); there && return (; z=point(W, s), s, ok=true, rounds, why="")
        l, far = step!()
    end
    return (; z=point(W, s), s, ok=false, rounds, why="rounds")
end

"""
The same with the end of 34 §34.12: what is wanted is the force on the capacities, so a way ends as soon as a step changes it by little, whatever single limits still do. Always a full step of the year first, then every block on its own until a step changes its part of the force by
little for one of so many blocks, at least one step if the full step was shortened (else the next one points at the same wall again, and the ways stuck there); done when the force as a whole has changed by little since the last round, by little also if the step taken had been a full one. part(B): a block's part of the force from its prices; small(e, blocks). The point goes on from s, not from u, and may be used as the start of the next way. Returns also the full steps and the blocks' steps in years.
"""
function early!(W::Weeks, W1::Weeks, M::Moves, c, c0, z, part, small; most=25, nt=Threads.nthreads())
    E0, E = contents(W.Y, c0), contents(W.Y, c); s = cuts(W, z) .* E ./ E0; Y1 = W1.B[1]; none = zeros(nstores(W.Y), 0); nb = length(W.B); used = 0.0; put!(W, z); G = [part(B) for B in W.B]; possible(W, M, c, s) || (s = cuts(W, z)); shares = Float64[]
    for round in 1:most
        put!(W1, point(W, s)); constants!(W1, c, none); BLAS.set_num_threads(nt); centre!(Y1; most=1, nt); BLAS.set_num_threads(1); y = point(W1, none); ds = cuts(W, y) .- s; l = longest(W, M, c, s, ds); push!(shares, l)
        if l < 1; o = point(W, s); y.x .= o.x .+ l .* (y.x .- o.x); y.s .= o.s .+ l .* (y.s .- o.s); y.p .= 1 ./ y.s; end; s .+= l .* ds; put!(W, y); constants!(W, c, s); n = zeros(Int, nb); new = copy(G)
        Threads.@threads :greedy for b in 1:nb
            B = W.B[b]; g = part(B); e = g .- G[b]; if l < 1 || !small(e, nb); n[b] = centre!(B; watch=(_...) -> (h = part(B); e = h .- g; g = h; small(e, nb))); g = part(B); end; new[b] = g
        end
        used += years(W, n); all(>=(0), n) || return (; z=point(W, s), ok=false, full=round, used, shares, G=sum(new)); there = small((sum(new) .- sum(G)) ./ l, 1); G = new; there && return (; z=point(W, s), ok=true, full=round, used, shares, G=sum(G))
    end
    return (; z=point(W, s), ok=false, full=most, used, shares, G=sum(G))
end
