# The random numbers of the CPU's sampler for a round, in the GPU's layout (`Given` of src/numbers.jl): the same generator and keys (`keyed` of barrier/src/line.jl), drawn on the host in the CPU's order.
module CpuNumbers
using Random; include("../../src/line.jl")
"`normals!` of barrier/src/gauss.jl"
function normals(n, seed, round, tag); z = zeros(n); q = 4096; Threads.@threads for i in 1:cld(n, q); randn!(keyed(seed, round, tag, i), @view z[(i-1)*q+1:min(i * q, n)]); end; return z; end
end
"host arrays; cpu_numbers(...) |> BarrierGPU.gpu for the card"
function cpu_numbers(d, P, seed, round)
    (; T, mx, ns) = d.dims; m = (mx + 2ns) * T; o = P.host.stores; tag = 1 << 28; key(p, i) = CpuNumbers.keyed(seed, round, p, i); w = d.wall_order; wexp, wnormal, wn = zeros(ns, T), zeros(ns, T), zeros(ns, T); raw_ = CpuNumbers.normals(m + length(w) * T, seed, round, tag + 1); rng = key(tag + 3, 1)
    for (j, q) in enumerate(w), t in 1:T; wexp[q, t] = CpuNumbers.randexp(rng); wnormal[q, t] = CpuNumbers.randn(rng); wn[q, t] = raw_[m+(j-1)*T+t]; end
    start = zeros(ns); d.thin === nothing || for (i, q) in enumerate(d.thin.order); start[q] = rand(key(tag + 4, i), 0:T-1); end; shift = [(r = key(1 << 30, q); [1 - rand(r) for _ in 1:8]) for q in 1:ns]
    return (; score=BarrierGPU.limits_here(P, CpuNumbers.normals(m, seed, round, tag)), noise=[BarrierGPU.limits_here(P, raw_[1:m]); wn[o, :]], wexp=wexp[o, :], wnormal=wnormal[o, :], start=start[o], shift=permutedims(reduce(hcat, shift))[o, :], test=CpuNumbers.randexp(key(tag + 2, 1)))
end
