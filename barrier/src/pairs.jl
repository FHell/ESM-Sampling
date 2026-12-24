# Moves of pi itself along fixed directions of the stores (b = 0): energy moved between two steps of one store, both ends balanced at the
# store's node. Directions depend on random numbers only, never on the state; each draw is a heat bath of pi, exact.

"""
What a pair needs to know of one store, by coordinates and limits of the polytope. Level in MW x step; charge raises it by `ein` per MW,
a release of 1 MW lowers it by 1/`eout`. ch, gas: coordinates per step, 0 where the store cannot charge or the node has no gas unit.
lim (9, T): level lo hi, charge lo hi, release lo hi, gas lo hi, dump.
The form without burning (real.jl, burn = false) has no charge; d = change of the level - inflow. Then `dump` is not empty: lim[9:end] are the dump
limits of the node and dump[i] is what limit 8+i changes per unit of d; lim[3:4] = 0; lim[5:6]: the largest d (changes by -1/ein per unit) and the
smallest (by eout); for hydro ein = 1/eout. The cost has the part kink |d| beside the linear one.
"""
struct StoreLines
    node::Int; ein::Float64; eout::Float64
    lev::Vector{Int}; ch::Vector{Int}; gas::Vector{Int}
    lim::Matrix{Int}
    dump::Vector{Float64}; kink::Float64; inflow::Float64
end
StoreLines(node, ein, eout, lev, ch, gas, lim) = StoreLines(node, ein, eout, lev, ch, gas, lim, Float64[], 0.0, 0.0)

"The same in the sampler's positions, grouped by node: stores of different nodes touch disjoint limits and run in parallel."
struct PairMoves
    T::Int; draws::Int                                    # draws per store and round
    groups::Vector{Vector{StoreLines}}
    cost::Vector{Matrix{Float64}}                         # beta c per store: (level, charge, gas) x T
    slot::Vector{Int}                                     # number of the group's first store
    tests::Array{Int,3}                                   # form without burning: (accepted, tested) by length (`bin`) and group
end
const NBIN = 16
"class of a length: 1, 2, 3-4, 5-8, ..."
bin(l) = min(NBIN, l <= 1 ? 1 : 65 - leading_zeros(l - 1))
function PairMoves(pl::Plan, stores::Vector{StoreLines}; draws=length(stores[1].lev))
    all(==(0.0), pl.b) || error("pairs in time: only for b = 0 (an exponential on an interval)")
    ip, il = invperm(pl.S.perm), invperm(pl.lperm); at(p, i) = i == 0 ? 0 : p[i]
    S = [StoreLines(s.node, s.ein, s.eout, at.(Ref(ip), s.lev), at.(Ref(ip), s.ch), at.(Ref(ip), s.gas), at.(Ref(il), s.lim), s.dump, s.kink, s.inflow) for s in stores]
    nodes = sort(unique(s.node for s in S)); groups = [[s for s in S if s.node == n] for n in nodes]
    bc(i) = i == 0 ? 0.0 : pl.bc[i]
    cost = [permutedims(hcat(bc.(s.lev), bc.(s.ch), bc.(s.gas))) for g in groups for s in g]
    return PairMoves(length(S[1].lev), draws, groups, cost, cumsum(vcat(1, length.(groups)))[1:end-1], zeros(Int, 2, NBIN, length(groups)))
end

const TINY = 1e-12                                        # a distance the round-off of an update would make negative; see new_round!

"""
Level +1 on the steps s, ..., s+l-1 (cyclic): 1 unit of energy in during step s-1, out during s+l-1. in, out: 1 more charge (less charge) or
0 less release (more release); g1, g2: balanced by gas, else by dump. Draw t from exp(-z t) on the interval the limits leave; returns t.
"""
function pair!(C::Chain, S::StoreLines, c, s, l, c1, g1, c2, g2, rng)
    T = length(S.lev); u, x = C.u, C.x; a, z = s == 1 ? T : s - 1, s + l - 1; z > T && (z -= T)
    hi, lo, slope = Inf, -Inf, 0.0
    f1 = c1 ? 1 / S.ein : S.eout; f2 = -(c2 ? 1 / S.ein : S.eout)      # what the node has to give up at the two ends
    @inbounds begin
        for (t, f, by, g) in ((a, f1, c1, g1), (z, f2, c2, g2))
            k = by ? 3 : 5; d = by ? f : -f               # charge + f or release - f
            v0, v1 = u[S.lim[k, t]], u[S.lim[k+1, t]]     # distances to lower and upper limit
            d > 0 ? (lo = max(lo, -v0 / d); hi = min(hi, v1 / d)) : (hi = min(hi, -v0 / d); lo = max(lo, v1 / d))
            by && (slope += c[2, t] * f)
            if g
                w0, w1 = u[S.lim[7, t]], u[S.lim[8, t]]
                f > 0 ? (lo = max(lo, -w0 / f); hi = min(hi, w1 / f)) : (hi = min(hi, -w0 / f); lo = max(lo, w1 / f))
                slope += c[3, t] * f
            else
                w = u[S.lim[9, t]]; f > 0 ? (hi = min(hi, w / f)) : (lo = max(lo, w / f))
            end
        end
        for t0 in s:s+l-1
            t = t0 > T ? t0 - T : t0
            lo = max(lo, -u[S.lim[1, t]]); hi = min(hi, u[S.lim[2, t]]); slope += c[1, t]
        end
        lo < hi || return 0.0
        h = lo; n = 0
        while !(lo < h < hi); h = trunc_exp(1 - rand(rng), -slope, lo, hi); (n += 1) > 100 && return 0.0; end
        add(i, d) = (u[i] = max(u[i] + d, TINY))
        for (t, f, by, g) in ((a, f1, c1, g1), (z, f2, c2, g2))
            if by; x[S.ch[t]] += h * f; add(S.lim[3, t], h * f); add(S.lim[4, t], -h * f); else add(S.lim[5, t], -h * f); add(S.lim[6, t], h * f); end
            if g; x[S.gas[t]] += h * f; add(S.lim[7, t], h * f); add(S.lim[8, t], -h * f); else add(S.lim[9, t], -h * f); end
        end
        for t0 in s:s+l-1
            t = t0 > T ? t0 - T : t0
            x[S.lev[t]] += h; add(S.lim[1, t], h); add(S.lim[2, t], -h)
        end
    end
    return h
end

"[lo, hi] cut by a distance u that changes by d per unit"
narrow(lo, hi, u, d) = d > 0 ? (max(lo, -u / d), hi) : d < 0 ? (lo, min(hi, -u / d)) : (lo, hi)
"change of the level of a store less its inflow in step t"
netto(x, S::StoreLines, t) = x[S.lev[t == length(S.lev) ? 1 : t + 1]] - x[S.lev[t]] - S.inflow

"""
The same pair in the form without burning. The level is all that moves in the store: d + t in step a = s-1, d - t in step z = s+l-1. Gas (g1, g2) takes the
difference at the price of charging (c1, c2) or of releasing; the dump takes what is left. t is drawn for the linear part of the cost and accepted
or not with the kinks at the two ends. Returns t (0: rejected) and the change of log pi that was tested.
"""
function pair_net!(C::Chain, S::StoreLines, c, s, l, c1, g1, c2, g2, rng, tests)
    T = length(S.lev); u, x = C.u, C.x; a, z = s == 1 ? T : s - 1, s + l - 1; z > T && (z -= T); nd = length(S.dump)
    ends = ((a, 1.0, g1 ? (c1 ? 1 / S.ein : S.eout) : 0.0), (z, -1.0, g2 ? -(c2 ? 1 / S.ein : S.eout) : 0.0))      # step, change of d, of gas
    lo, hi, slope = -Inf, Inf, 0.0
    @inbounds begin
        for (t, d, g) in ends
            lo, hi = narrow(lo, hi, u[S.lim[5, t]], -d / S.ein); lo, hi = narrow(lo, hi, u[S.lim[6, t]], d * S.eout)
            if g != 0; lo, hi = narrow(lo, hi, u[S.lim[7, t]], g); lo, hi = narrow(lo, hi, u[S.lim[8, t]], -g); slope += c[3, t] * g; end
            for i in 1:nd; lo, hi = narrow(lo, hi, u[S.lim[8+i, t]], S.dump[i] * d + g); end
        end
        for t0 in s:s+l-1
            t = t0 > T ? t0 - T : t0
            lo = max(lo, -u[S.lim[1, t]]); hi = min(hi, u[S.lim[2, t]]); slope += c[1, t]
        end
        lo < hi || return 0.0, 0.0
        h = lo; n = 0
        while !(lo < h < hi); h = trunc_exp(1 - rand(rng), -slope, lo, hi); (n += 1) > 100 && return 0.0, 0.0; end
        dl = 0.0
        if S.kink != 0
            for (t, d, _) in ends; y = netto(x, S, t); dl -= C.pl.P.beta * S.kink * (abs(y + d * h) - abs(y)); end
            ok = -randexp(rng) < dl; b = bin(l); tests[1, b] += ok; tests[2, b] += 1; ok || return 0.0, dl
        end
        add(i, d) = (u[i] = max(u[i] + d, TINY))
        for (t, d, g) in ends
            add(S.lim[5, t], -h * d / S.ein); add(S.lim[6, t], h * d * S.eout)
            if g != 0; x[S.gas[t]] += h * g; add(S.lim[7, t], h * g); add(S.lim[8, t], -h * g); end
            for i in 1:nd; w = S.dump[i] * d + g; w != 0 && add(S.lim[8+i, t], h * w); end
        end
        for t0 in s:s+l-1
            t = t0 > T ? t0 - T : t0
            x[S.lev[t]] += h; add(S.lim[1, t], h); add(S.lim[2, t], -h)
        end
    end
    return h, dl
end

"""
The random choice of one pair: uniform start, log-uniform length in 1..T/2; half the pairs release at both ends against gas, the others
draw charge or release and gas or dump by a coin at each end. Where a choice does not exist (hydro cannot charge, no gas unit) the other is taken.
"""
function draw_pair(rng, S::StoreLines)
    T = length(S.lev); l = clamp(floor(Int, exp(rand(rng) * log(T ÷ 2 + 1))), 1, T ÷ 2); s = rand(rng, 1:T)
    can = S.ch[1] != 0 || S.kink != 0; gas = S.gas[1] != 0; coin() = rand(rng, Bool); easy = coin()
    c1, g1, c2, g2 = !easy & coin(), easy | coin(), !easy & coin(), easy | coin()
    return s, l, c1 & can, g1 & gas, c2 & can, g2 & gas
end

"""
T pairs for every store; the result does not depend on the number of threads. own: a generator for every pair instead of one per group: then a draw that is
repeated or left out, which depends on the state, does not shift the random numbers of the pairs after it (chains with equal random numbers, scripts/coupled.jl).
"""
function pairs!(C::Chain, P::PairMoves; ntask=C.ntask, own=false)
    run_chunks(min(ntask, length(P.groups)), length(P.groups)) do g, _
        rng = keyed(C.seed, C.round, 1 << 29, g)
        tests = @view P.tests[:, :, g]
        for (i, S) in enumerate(P.groups[g]), j in 1:P.draws
            own && (rng = keyed(C.seed, C.round, 1 << 27, (P.slot[g] + i - 2) * P.draws + j))
            c = P.cost[P.slot[g]+i-1]; isempty(S.dump) ? pair!(C, S, c, draw_pair(rng, S)..., rng) : pair_net!(C, S, c, draw_pair(rng, S)..., rng, tests)
        end
    end
    return C
end

"(accepted, tested) as text, by length"
tests_line(M) = isempty(M) || sum(M) == 0 ? "no tests" : @sprintf("%.3f of %d; by length %s", sum(M[1, :]) / sum(M[2, :]), sum(M[2, :]), join((@sprintf("%s: %.3f", b == 1 ? "1" : b == 2 ? "2" : "$(2^(b-2)+1)-$(2^(b-1))", M[1, b] / M[2, b]) for b in axes(M, 2) if M[2, b] > 0), ", "))

"The direction of a pair in the polytope's coordinates (dense); for the tests."
function pair_direction(n, S::StoreLines, s, l, c1, g1, c2, g2)
    T = length(S.lev); w = zeros(n)
    for t in s:s+l-1; w[S.lev[mod1(t, T)]] += 1; end
    for (t, h, by, g) in ((mod1(s - 1, T), 1.0, c1, g1), (mod1(s + l - 1, T), -1.0, c2, g2))
        f = by ? h / S.ein : h * S.eout
        by && isempty(S.dump) && (w[S.ch[t]] += f); g && (w[S.gas[t]] += f)
    end
    return w
end
