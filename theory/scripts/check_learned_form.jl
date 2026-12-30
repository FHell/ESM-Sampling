# 34 §34.11. What form should the learned part of the held correction (X63) have? On the records of arm B of H110, which measure every 5th step (or of runs with the coin, H108): keep only measurements at least M steps apart, predict the price at the steps
# between from it, compare with what was measured there. Error b in % of the capital cost by the size of the capacity, and the shift of a kind's sum in its spreads (as check_price_bias.jl). A minute.
#   julia --project=. -t 4 theory/scripts/check_learned_form.jl [M=20] [ridge=0.1: damping as a share of the variance over the whole run; live=true: of the variance so far, its own and the mean over the capacities] [pern=0: damping pern / n more after n measurements] [first=200] [last=] [cold=true: no measurements before the first one kept] [forms=1+3+6] [profile=false] RECORD.jls …
using Serialization, Statistics, Printf
o = Dict(split(z, "="; limit=2) for z in ARGS if occursin("=", z)); M = parse(Int, get(o, "M", "20")); prof = get(o, "profile", "false") == "true"; Q = deserialize.(filter(z -> !occursin("=", z), ARGS)); const FIRST = parse(Int, get(o, "first", "200")); const LAST_ = parse(Int, get(o, "last", "1000000")); const cold = get(o, "cold", "false") == "true"; const pern = parse(Float64, get(o, "pern", "0")); const live = get(o, "live", "false") == "true"; only = split(get(o, "forms", ""), "+")
car = [z.carrier for z in Q[1].caps]; w = Q[1].law.w; edges = [0, .1, .3, 1, 3, 10, Inf]; bin(x) = clamp(searchsortedlast(edges, x), 1, 6); nb = 6
"steps with rounds, kappa there, u (price to force in units of the widths), z, y = u (s - s_c)"
function data(q)
    g = q.gpu.share; J = findall(g.ran); c = J .+ q.gpu.first_ .+ 1; W = haskey(q.law, :wall) ? q.law.wall : q.law.w; D = q.widths[end][2]; k = q.kap[:, c]; u = D .* q.set.r .* -expm1.(-k ./ W); z = (k .+ W .* log.(-expm1.(-k ./ W))) ./ D
    y = u .* (q.s[:, c] .- g.centre[:, J]); st = g.state; n = st.n; f = sum(z; dims=2) .- (st.early[:, 2] .+ st.later[:, 2]); h = sum(y; dims=2) .- (st.early[:, 1] .+ st.later[:, 1]); @printf("steps with rounds %d; sums against the record: z off %.1e, y off %.1e\n", length(J), maximum(abs, f), maximum(abs, h)); (; J, k, u, z, y, D, W)
end
X = data.(Q)
if prof
    println("mean of y and of the price s - s_c in % of the capital cost, by kind and size"); E = [0, .03, .1, .3, .6, 1, 2, 3, 6, 10, 30, Inf]
    for K in unique(car); i = findall(==(K), car); @printf("%-8s", K); for j in 1:length(E)-1; a, b, n = 0.0, 0.0, 0; for x in X, t in axes(x.k, 2), l in i; E[j] <= x.k[l, t] / w[l] < E[j+1] || continue; n += 1; a += x.y[l, t]; b += x.y[l, t] / x.u[l, t] * Q[1].set.r * w[l]; end; @printf(" | %4.4g: %6.3f %6.1f", E[j], a / n, 100b / n); end; println(); end
end
forms = [("straight in z (X63)", x -> (x.z,)), ("only held", x -> ()), ("log(1 + k/w)", x -> (log1p.(x.k ./ w),)), ("k", x -> (x.k ./ x.D,)), ("z and log(1 + k/w)", x -> (x.z, log1p.(x.k ./ w))), ("g and log(1 + k/w)", x -> (-expm1.(-x.k ./ x.W), log1p.(x.k ./ w)))]
kinds = unique(car); kk = [findfirst(==(c), kinds) for c in car]; @printf("M = %d; shift of the sums in spreads; root mean square error of the force in widths, one capacity; the same along the sum of each kind (all in step: root of their number times larger)\n%-32s %s\n", M, "", join([@sprintf("%-8s", k) for k in kinds]))
"the prediction errors of a form, held and not held: e[capacity, steps], and the steps; ridge regression per capacity on the measurements so far (one or two columns), by running sums"
function errors(x, P; ridge=parse(Float64, get(o, "ridge", "0.1")))
    n = size(x.y, 1); p = length(P); f = findfirst(>(30), x.J); used = cold ? [f] : collect(11:f); for l in f+1:length(x.J); x.J[l] - x.J[used[end]] >= M && push!(used, l); end; E1, E0, at = Matrix{Float64}[], Matrix{Float64}[], Int[]; A = p > 0 ? P[1] : zeros(n, size(x.y, 2)); B = p > 1 ? P[2] : zeros(n, size(x.y, 2)); va, vb = [ridge .* vec(var(z; dims=2)) .+ 1e-12 for z in (A, B)]
    a, b, y, aa, ab, bb, ay, by = (zeros(n) for _ in 1:8); c = 0
    for (c_, t) in enumerate(used)
        u, v, r = view(A, :, t), view(B, :, t), view(x.y, :, t); c += 1; a .+= u; b .+= v; y .+= r; aa .+= u .* u; ab .+= u .* v; bb .+= v .* v; ay .+= u .* r; by .+= v .* r
        t < f && continue; q = t+1:(c_ < length(used) ? used[c_+1] - 1 : length(x.J)); q = q[x.J[q].-x.J[t].<M]; q = q[FIRST .< x.J[q] .<= LAST_]; isempty(q) && continue
        Caa = aa ./ c .- (a ./ c) .^ 2; Cbb = bb ./ c .- (b ./ c) .^ 2; live ? (l_ = ridge + pern / c; Caa .+= l_ .* (Caa .+ mean(Caa)) .+ 1e-12; Cbb .+= l_ .* (Cbb .+ mean(Cbb)) .+ 1e-12) : (Caa .+= va; Cbb .+= vb); Cab = ab ./ c .- a .* b ./ c^2; ra = ay ./ c .- a .* y ./ c^2; rb = by ./ c .- b .* y ./ c^2; det = Caa .* Cbb .- Cab .^ 2; sa = (Cbb .* ra .- Cab .* rb) ./ det; sb = (Caa .* rb .- Cab .* ra) ./ det
        d(u, v) = y ./ c .+ sa .* (u .- a ./ c) .+ sb .* (v .- b ./ c); e = d(view(A, :, q), view(B, :, q)) .- x.y[:, q]; push!(E0, e); push!(E1, e .+ r .- d(u, v)); append!(at, q)
    end; (reduce(hcat, E1), reduce(hcat, E0), at)
end
for (k_, (name, F)) in enumerate(forms)
    only == [""] || string(k_) in only || continue
    R = [errors(x, F(x)) for x in X]; for hold in (1, 2)
        name == "only held" && hold == 2 && continue; b = zeros(nb, length(kinds)); nn = zeros(nb, length(kinds)); along = zeros(length(kinds)); m, e2 = 0, 0.0
        for (x, q, r) in zip(X, Q, R); e = r[hold]; at = r[3]; e2 += mean(abs2, e) / length(X); for (l, a) in enumerate(at), i in axes(e, 1); j = bin(x.k[i, a] / w[i]); b[j, kk[i]] += e[i, l] / x.u[i, a] * q.set.r * w[i]; nn[j, kk[i]] += 1; end; for K in eachindex(kinds); along[K] += mean(abs2, vec(sum(e[kk.==K, :]; dims=1))) / count(==(K), kk) / length(X); end; end
        b ./= max.(nn, 1); sh = map(eachindex(kinds)) do K; i = findall(==(K), kk); phi(v) = sum(b[j, K] * max(0.0, min(v, edges[j+1]) - edges[j]) for j in 1:nb); Z = [q.kap[i, FIRST+1:end] ./ w[i] for q in Q]; s = [vec(sum(z; dims=1)) for z in Z]; p = [vec(sum(phi, z; dims=1)) for z in Z]; mean(cov.(s, p)) / mean(std.(s)); end
        @printf("%-22s %-9s %s  %.3f  %s | b of batteries, %% %s\n", name, hold == 1 ? "held" : "not held", join([@sprintf("%+.3f  ", v) for v in sh]), sqrt(e2), join([@sprintf("%.2f", sqrt(v)) for v in along], " "), join([@sprintf("%.1f", 100v) for v in b[:, findfirst(==("battery"), kinds)]], " "))
    end
end
