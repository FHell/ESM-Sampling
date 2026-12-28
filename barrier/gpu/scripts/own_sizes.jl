# The own kernels on the steps' matrices alone, to set beside cudss_sizes.jl: factorisation (without caps), blocks and tables, one solve.   run.sh 4 scripts/own_sizes.jl PATTERN.jls [batches=8760,2920]      (its steps are repeated to fill the batch, each copy times a factor)
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, LinearAlgebra, Serialization, Printf, Statistics; const BG = BarrierGPU; using .BG: NL, ONE, sync_threads, threadIdx, blockIdx
function eliminate!(L, bad, S, f)                          # the loop of `factor_kernel!` without the caps; bad: steps with a pivot that is not positive (they need caps), whose sign is dropped here
    t = Int(blockIdx().x); @inbounds for q in 1:f.n
        BG.@mine i f.ep[q] f.ep[q+1] - 1 NL begin; e = f.ents[i]; s = L[e, t]; for p in f.pp[i]:f.pp[i+1]-1; s = muladd(-L[f.a[p], t], L[f.b[p], t], s); end; L[e, t] = s; end; sync_threads()
        BG.@mine i f.cp[q] f.cp[q+1] - 1 NL begin; e = S.Lp[f.cols[i]]; y = L[e, t]; y > 0 || (bad[t] = 1); L[e, t] = CUDA.sqrt(abs(y)); end; sync_threads()
        BG.@mine i f.op[q] f.op[q+1] - 1 NL (L[f.off[i], t] /= L[S.Lp[f.oc[i]], t]); sync_threads()
    end; return
end
function one_solve!(x, b, S, K, nx); t = Int(blockIdx().x); n = nx + NL + 1; v = BG.shared(n, 0); @inbounds begin; BG.@mine i n NL (v[i] = i <= nx ? b[i, t] : 0.0); sync_threads(); BG.solve_step!(v, S, K, t); BG.@mine i nx NL (x[i, t] = v[i]); end; return; end
ms(f) = (CUDA.synchronize(); 1e3 * @elapsed((f(); CUDA.synchronize())))
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[2:end]); d = deserialize(a[1]); s = d.step; nx = d.dims.nx; m = length(s.Li); R = [Tuple{Int,Int}[] for _ in 1:nx]; for j in 1:nx, p in s.Lp[j]+1:s.Lp[j+1]-1; push!(R[s.Li[p]], (j, p)); end
    s = merge(s, (; Rp=cumsum([1; length.(R)]), Rj=[x[1] for r in R for x in r], Rpos=[x[2] for r in R for x in r])); println(CUDA.name(CUDA.device()), ", nx $nx, numbers of a factor $m, shared memory of a block $(8 * (nx + NL + 1)) bytes"); f = BG.factor_table(s); isdiag = falses(m); isdiag[s.Lp[1:nx]] .= true
    for N in parse.(Int, split(get(o, "batches", "8760,2920"), ",")), blocks in (true, false)
        F, B, lists = BG.passes(s; blocks); st = BG.block_starts(lists); (tf, ff), (tb, fb) = BG.tables(F, st), BG.tables(B, st); code(from) = CuArray(Int32.([f == ONE ? 0 : isdiag[f] ? -f : f for f in from])); pos = isempty(lists) ? Int[] : reduce(vcat, vec.(BG.block_positions.(Ref(s), lists)))
        S = BG.gpu((; nx, Lp=s.Lp, F=tf, B=tb)); G = BG.gpu((; f.n, f.ep, f.ents, f.pp, a=f.a, b=f.b, f.cp, f.cols, f.op, f.off, f.oc)); X = BG.gpu((; n=length(lists), size=length.(lists), start=st[1:end-1], pos)); Fc, Bc = code(ff), code(fb); z(n) = CUDA.zeros(Float64, n, N)
        M0 = CuArray(d.Mx); M = M0[:, [mod1(t, size(d.Mx, 2)) for t in 1:N]] .* CuArray(1 .+ 0.001 .* (1:N))'; L = copy(M); K = (; Fv=z(length(Fc)), Bv=z(length(Bc)), W=z(Int(st[end]))); bad = CUDA.zeros(Int32, N); x, b = z(nx), CUDA.ones(Float64, nx, N)
        go(t) = (L .= M; t[1] = ms(() -> @cuda threads=NL blocks=N eliminate!(L, bad, S, G)); t[2] = ms() do; isempty(lists) || @cuda threads=NL blocks=(N, length(lists)) shmem=8NL * NL BG.invert_kernel!(K.W, L, X); for (V, c) in ((K.Fv, Fc), (K.Bv, Bc)); @cuda threads=NL blocks=(cld(length(c), NL), N) BG.gather_kernel!(V, L, c); end; end; t)
        go(zeros(2)); t = median(reduce(hcat, [go(zeros(2)) for _ in 1:5]); dims=2); run_() = ms(() -> @cuda threads=NL blocks=N shmem=8 * (nx + NL + 1) one_solve!(x, b, S, K, nx)); run_(); y = median([run_() for _ in 1:15])
        worst = maximum(filter(k -> Array(bad)[k] == 0, [1, 2, N])) do k; v = Array(M[:, k]); w = Array(x[:, k]); r = -ones(nx); for j in 1:nx, p in s.Lp[j]:s.Lp[j+1]-1; i = s.Li[p]; r[i] += v[p] * w[j]; i == j || (r[j] += v[p] * w[i]); end; maximum(abs, r); end
        @printf("batch %d, dense blocks %s: %d and %d passes; factorisation %.1f ms, blocks and tables %.1f ms, one solve %.2f ms; factors along the lanes %.2f GB (by position %.2f GB); residual %.0e; steps that need caps %d\n", N, length.(lists), length(F), length(B), t..., y, BG.bytes(K) / 1e9, sizeof(L) / 1e9, worst, sum(Array(bad))); flush(stdout)
    end
end
abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS)
