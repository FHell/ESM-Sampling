# A year with steps of different length (theory/36 par. 36.10): a few weeks keep hourly steps, elsewhere several hours form one, and every limit of a step of n hours counts n times. In place of the means of the flows their sums are the unknowns: then the constants of the limits and what the capacities add to them are sums over the hours as well,
# the costs, the ties of the levels (differences alone, factor 1) and the levels' own limits stay, and n is nothing but the weight g of the limits of the step in the search for the centre (`long` of `LongSteps`). So the problem has the form of the hourly one, with fewer steps.
"the lengths of the steps: hours, but `long` steps together outside of the weeks `keep` (of `week` steps; what is left over at the year's end counts as one more week); long divides week and the rest"
function lengths_of(T, long, keep; week=168)
    n = Int[]; for b in 1:cld(T, week); h = min(week, T - (b - 1) * week); h % long == 0 || error("$long steps do not divide $h"); append!(n, b in keep ? fill(1, h) : fill(long, h ÷ long)); end; return n
end
"the first steps of the groups of these lengths"
starts_of(n) = cumsum([1; n[1:end-1]])
"rows of M (row, step) summed over the groups"
summed_over(M, n) = (S = zeros(size(M, 1), length(n)); Threads.@threads for j in eachindex(n); a = sum(@view n[1:j-1]); for t in a+1:a+n[j], i in axes(M, 1); S[i, j] += M[i, t]; end; end; S)
"the fixed data d (scripts/prepare_steps.jl) with steps of the lengths n; only for the search for centres: what the rounds need is left as it is"
function mixed_year(d, n)
    (; T, nx, mx, ns) = d.dims; T1 = length(n); at = starts_of(n); sum(n) == T || error("mixed_year: not the whole year"); q = d.steps; flow(v, m) = reshape(@view(v[1:m*T]), m, T)
    bc = flow(d.bc, nx); all(bc .== @view(bc[:, 1:1])) && all(iszero, @view d.bc[nx*T+1:end]) || error("mixed_year: costs that change over the year, or of levels"); drift = zeros(mx); for a in 1:mx, p in d.rows.p[a]:d.rows.p[a+1]-1; d.rows.i[p] > nx && (drift[a] += d.rows.v[p]); end; maximum(abs, drift) < 1e-9 || error("mixed_year: a limit with a level itself")
    flows(v) = vec(summed_over(flow(v, mx), n)); levels(v, k) = vec(reshape(v, k, T, ns)[:, at, :]); a0 = [flows(d.a0); levels(@view(d.a0[mx*T+1:end]), 2)]; coordinates(v) = [vec(summed_over(flow(v, nx), n)); levels(@view(v[nx*T+1:end]), 1)]
    return merge(d, (; dims=merge(d.dims, (; T=T1)), bc=[vec(repeat(bc[:, 1:1], 1, T1)); zeros(ns * T1)], a0, ref=coordinates(d.ref), steps=merge(q, (; base=summed_over(q.base, n), prof=[summed_over(q.prof, n); q.prof[:, at]], part_prof=[p + (q.part_store[q.part_p[i]] > 0 ? size(q.prof, 1) : 0) for (i, p) in enumerate(q.part_prof)]))))      # a level's limit is met once a step, whatever its length: its factor is no sum
end
"a state s of the hourly chain (`state`) for the mixed year d1 = mixed_year(d, n): sums of the flows, levels where a group begins; distances likewise, strictly positive as the limits are linear; prices length / distance"
function mixed_state(d, n, s)
    (; T, nx, mx, ns) = d.dims; at = starts_of(n); part(v, m, k) = [vec(summed_over(reshape(@view(v[1:m*T]), m, T), n)); vec(reshape(@view(v[m*T+1:end]), k, T, ns)[:, at, :])]; x, u = part(s.x, nx, 1), part(s.u, mx, 2); g = [repeat(n; inner=mx); repeat(repeat(n; inner=2), ns)]
    return merge(s, (; x, u, p=g ./ u, cx=x, cu=u, open=false))
end
"for every week the steps of the mixed year with these lengths"
weeks_in(n; week=168) = (w = fld1.(starts_of(n), week); [findfirst(==(b), w):findlast(==(b), w) for b in 1:w[end]])
function range_kernel!(out, p, H, from, to)      # as price_kernel! for the prices of a centre, not clipped, over the steps from:to
    l = Int(threadIdx().x); n = Int(blockIdx().x); buf = shared(NL, 0); s = 0.0; q = H.parts
    @inbounds begin; @mine j to - from + 1 NL begin; t = from + j - 1; v = 0.0; for z in q.p[n]:q.p[n+1]-1; v += p[q.row[z], t]; end; s += H.prof[q.prof[n], t] * v; end; s = lane_sum(s, buf); l == 1 && (out[n] = s); end; return
end
"the price sums of the prices p (limits, step), p.ex. those of the last centre, by ranges of steps: (capacity, range). L: LongSteps, or anything with its H and host"
function range_sums(L, p, ranges)
    m = length(L.host.cap); out = CUDA.zeros(Float64, m); S = zeros(maximum(L.host.cap), length(ranges)); for (b, r) in enumerate(ranges); @cuda threads=NL blocks=m shmem=8NL range_kernel!(out, p, L.H, first(r), last(r)); for (i, v) in zip(L.host.cap, Array(out)); S[i, b] += v; end; end; return S
end

# ---- in the chain (theory/NEXT_EXPERIMENTS.md, X71)
"""
The ways of the steps in a mixed year (`mixed` of `LongSteps`). M: a LongSteps of its own, of which only the search for the centre is used; its weeks hourly throughout, `weeks`, change, their number does not, so its solver stays.
In a step with rounds there is a way in both years: B = u (sums of the hourly centre - those of the mixed one), u = `pulls`, is measured and held, as a force in units of the widths, until the next one; what the rounds add to the hourly centre is learned and held apart from it (shares.jl), and knows nothing of weeks.
most: per week the largest part (root mean square over the capacities, in widths) it has had in that difference at any measurement; the weeks with the largest are hourly. Where they change the mixed centre and B are made anew in the same step, from the hourly centre. at: the capacities of the last hourly centre.
"""
mutable struct MixedSteps; d::Any; M::Any; long::Int; weeks::Vector{Int}; most::Vector{Float64}; B::Vector{Float64}; at::Vector{Float64}; info::NamedTuple; end
"the state s of the hourly chain has a whole centre, or, with `old`, what `kept_mixed` gave. more: as for the hourly LongSteps; S: makes a solver for a problem's data"
function MixedSteps(d, s, count_, long; solver, old=nothing, week=168, more...)
    T = d.dims.T; full = T ÷ week; 1 <= count_ < full || error("mixed: a number of weeks"); weeks = old === nothing ? collect(1:count_) : copy(old.weeks); n = lengths_of(T, long, weeks; week); dm = mixed_year(d, n); st = old === nothing ? mixed_state(d, n, s) : merge(s, (; old.x, old.u, old.p, old.open, cx=old.x, cu=old.u))
    M = LongSteps(solver(dm), dm, st; more..., long=n, shares=nothing); return MixedSteps(d, M, long, weeks, old === nothing ? zeros(full) : copy(old.most), old === nothing ? zeros(length(s.kap)) : copy(old.B), old === nothing ? copy(s.kap) : copy(old.at), (;))
end
kept_mixed(X::MixedSteps) = (P = X.M.C.S.P; y = X.M.centre; (; weeks=copy(X.weeks), most=copy(X.most), B=copy(X.B), at=copy(X.at), x=to_cpu(P, y.x), u=limits_back(P, y.u), p=limits_back(P, y.p), X.M.open))
"other weeks hourly; the mixed centre is then the sums of the hourly one, that of L at the capacities c"
function new_weeks!(X::MixedSteps, L, weeks, c)
    M = X.M; P = L.C.S.P; n = lengths_of(P.dims.T, X.long, weeks); length(n) == length(M.long) || error("new_weeks!: another number of steps"); X.weeks = copy(weeks); dm = mixed_year(X.d, n); st = mixed_state(X.d, n, (; x=to_cpu(P, L.C.x), u=limits_back(P, L.C.u), p=limits_back(P, L.C.p))); Q = M.C.S.P
    M.long .= reshape(n, 1, :); copyto!(M.H.base, dm.steps.base); copyto!(M.H.prof, dm.steps.prof); copyto!(M.C.a0.a0, limits_here(Q, dm.a0)[1:Q.dims.mx, :]); at_centre!(M, c, (; x=to_here(Q, st.x), u=limits_here(Q, st.u), p=limits_here(Q, st.p))); return X
end
"both centres stand at the capacities c: measures their difference and takes the weeks from it, up to `tries` times; true: other weeks than before"
function measure!(X::MixedSteps, L, c; tries=1)
    M = X.M; u = pulls(L, c); T = L.C.S.P.dims.T; H = range_sums(L, L.C.p, weeks_in(ones(Int, T))); old = copy(X.weeks); K = length(old); steps = its = 0
    for i in 1:tries
        E = u .* (H .- range_sums(M, M.C.p, weeks_in(Int.(vec(M.long))))); X.most .= max.(X.most, vec(sqrt.(sum(abs2, E; dims=1) ./ size(E, 1)))[1:length(X.most)]); w = sort(partialsortperm(X.most, 1:K; rev=true)); w == X.weeks && break; new_weeks!(X, L, w, c); q = jump!(M, c); steps += q.steps; its += q.its
    end
    B = u .* (centre_sums(L)[1] .- centre_sums(M)[1]); change = B .- X.B; X.B = B; other = X.weeks != old; return (; other, change, steps, its)
end
"The way of a step to the capacities c: in the mixed year, and where it has rounds in the hourly one too. Returns what `jump!` does and the price sums that stand for those of the hourly centre, in the form of `centre_sums`"
function both_ways!(X::MixedSteps, L, c, ran)
    M = X.M; t0 = time(); if !ran; q = jump!(M, c; rough=true); L.kap = copy(c); s, cut, hit = centre_sums(M); X.info = (; steps=q.steps, its=q.its, q.fell, change=Float64[], other=false, weeks=copy(X.weeks), seconds=(0.0, time() - t0)); return q, (s .+ X.B ./ pulls(L, c), cut, hit); end
    L.kap = copy(X.at); q = jump!(L, c); X.at = copy(c); CUDA.synchronize(); t1 = time(); m = jump!(M, c); r = measure!(X, L, c); X.info = (; steps=m.steps + r.steps, its=m.its + r.its, m.fell, r.change, r.other, weeks=copy(X.weeks), seconds=(t1 - t0, time() - t1)); return q, centre_sums(L)
end
