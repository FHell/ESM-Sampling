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
