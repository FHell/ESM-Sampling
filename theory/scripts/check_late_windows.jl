# 36 par. 36.13, X74: several short windows, each with its own few stores, from the slowest directions of a round (campaigns/H112/late121.jl), against one window with the stores of largest rise. SAVE: the list of the second row (nine directions, hours with more than 0.005):
# steps, stores (positions in the file), their numbers in the problem.   julia --project=. -t 8 theory/scripts/check_late_windows.jl FILE [SAVE]   (1 min, 12 GB)
using Serialization, Statistics, LinearAlgebra, Printf
say(x...) = (println(x...); flush(stdout))
function shares(Y, own); ns, T, nv = size(Y); P = zeros(Float32, ns, T, nv); Threads.@threads for v in 1:nv; tot = 0.0; for t in 1:T, i in 1:ns; d = Float64(Y[i, t, v]) - Y[i, mod1(t + 1, T), v]; p = own[i, t] * d^2; P[i, t, v] = p; tot += p; end; @views P[:, :, v] ./= tot; end; return P; end
function cover(P, sets); nv = size(P, 3); c = zeros(nv); Threads.@threads for v in 1:nv; s = 0.0; for (h, J) in sets, t in h, i in J; s += P[i, t, v]; end; c[v] = s; end; return join(round.(c; digits=2), " "); end
function rises(own); ns, T = size(own); up = zeros(Float32, T, ns); Threads.@threads for i in 1:ns; e = log.(own[i, :]); up[:, i] .= e .- median(e); end; return up; end
summed(P, m) = (Q = zeros(Float32, size(P, 1), size(P, 2)); for v in 1:m; Q .+= @view P[:, :, v]; end; Q)
function sets_of(Q, pad, gap, tau, part, most); ns, T = size(Q); hs = findall(>(tau), vec(sum(Q; dims=1))); runs = Tuple{Int,Int}[]; for h in hs; a, b = h - pad, h + pad; if !isempty(runs) && a - runs[end][2] <= gap; runs[end] = (runs[end][1], b); else; push!(runs, (a, b)); end; end
    return [(h = mod1.(a:b, T); s = vec(sum(Q[:, h]; dims=2)); o = sortperm(s; rev=true); c = cumsum(s[o]) ./ sum(s); (h, o[1:min(most, findfirst(>=(part), c))])) for (a, b) in runs]; end
function main(file, save); q = deserialize(file); own = q.own; ns, T = size(own); P = shares(q.vectors, own); say("read"); up = rises(own); w0 = q.windows.firsts[1]; W0 = mod1.(w0:w0+71, T); J0 = sortperm(vec(mean(up[W0, :]; dims=1)); rev=true)
    say("window in use:     ", cover(P, [(W0, J0[1:800])])); say("with 1720 stores:  ", cover(P, [(W0, J0[1:1720])])); say("with all stores:   ", cover(P, [(W0, collect(1:ns))]))
    for (m, tau, part, most) in ((9, 0.02, 0.97, 64), (9, 0.005, 0.98, 128), (14, 0.02, 0.97, 128), (14, 0.005, 0.98, 256)); s = sets_of(summed(P, m), 2, 6, tau, part, most)
        say(@sprintf("from %2d vectors, hours with more than %.3f: %d windows, %d hours in all, longest %d, stores %d to %d; solves worth %.1f iterations, %.2f GB", m, tau, length(s), sum(length(z[1]) for z in s), maximum(length(z[1]) for z in s), extrema(length(z[2]) for z in s)..., sum(length(z[1]) * length(z[2]) for z in s) / T, sum(3 * 8 * length(z[1]) * length(z[2])^2 for z in s) / 1e9), "\n   inside: ", cover(P, s)); save != "" && m == 9 && tau == 0.005 && serialize(save, [(; steps=h, stores=J, numbers=q.stores[J]) for (h, J) in s]); end; end
main(ARGS[1], length(ARGS) > 1 ? ARGS[2] : "")
