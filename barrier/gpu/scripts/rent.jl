# The rents of the capacities off the prices of a centre, one text for rents.jl (environment of the repository) and correct.jl (that of the card).
"""
Rent over annual cost per free capacity. F: `free_dispatch` of barrier/src/longstep.jl: which limits a capacity moves; p: the prices in the order of the polytope's limits; beta: that of the centre they belong to.
Rent: sum over those limits of price / beta times the change per MW, EUR/MW/a; for a renewable less its running cost and the dump's price on all it could give.
"""
rents(F, p, beta) = [(sum(h[t] * p[A[b, t]] for (A, h) in F.parts[j] for t in eachindex(h) for b in axes(A, 1)) / beta - (F.K[j] - z.cost)) / z.cost for (j, z) in enumerate(F.caps)]
"what tells a unit in files of other time steps (as in barrier/scripts/fix_capacities.jl)"
key(z) = (z.carrier, z.node, z.lo, z.hi, z.cost)
"10 %, median, 90 % of v with the weights m, and the mean"
function spread(v, m); b = sortperm(v); W = cumsum(m[b]) ./ sum(m); at_(x) = v[b][searchsortedfirst(W, x)]; return at_(0.1), at_(0.5), at_(0.9), sum(v .* m) / sum(m); end
