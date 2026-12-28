# X45, step 4: milliseconds per iteration on the GPU, by parts and as a whole.   run.sh 16 time.jl FILE [versions=1,2,...] [its=80] [profile=true]
# By parts: the GPU synchronised around every part, medians over the iterations of a solve. Whole: the same iterations without a synchronisation but the two sums that the CPU needs. The first solve (compilation) is not counted.
include("solver.jl")
const VERSIONS = [("own kernels, triangular solves", (; inverse=false)), ("own kernels, inverses", (;)), ("chains by cuBLAS trsm and gemv", (; inverse=false, blocks=:cublas, coarse=:cublas)), ("chains by cuBLAS gemv with inverses", (; blocks=:cublas, coarse=:cublas)),
    ("libraries for all parts: cuSPARSE, cuDSS, cuBLAS gemv with inverses", (; blocks=:cublas, coarse=:cublas, steps=:cudss, products=:cusparse)), ("coarse chain by cuBLAS gemv, the rest own kernels", (; coarse=:cublas)), ("cuDSS, coarse chain by cuBLAS gemv, the rest own kernels", (; coarse=:cublas, steps=:cudss))]
const NAMES = ["product", "vectors", "steps 1", "steps 2", "steps 3", "steps, solves", "steps, around the solves", "blocks", "coarse chain"]
"n iterations from the start of the solve; clocks: one Dict per iteration, or nothing"
function iterate!(P, n, clocks)
    W = P.work; W.f .= 2 .* P.ref; fresh!(P); precondition!(W.z, P, W.R; start=true); W.f .+= W.z ./ P.c; fresh!(P); W.p .= 0; rz = 0.0; CUDA.synchronize(); t0 = time_ns()
    for i in 1:n; k = clocks === nothing ? nothing : clocks[i]; precondition!(W.z, P, W.R; clock=k); new = Ref(0.0); part(k, "vectors") do; new[] = total(W) / P.c; end; advance!(P, new[], rz; clock=k); rz = new[]; end
    CUDA.synchronize(); return 1e-6 * (time_ns() - t0) / n
end
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[2:end]); d = deserialize(a[1]); n = parse(Int, get(o, "its", "80")); which = parse.(Int, split(get(o, "versions", "1,2,3,4,5,6,7"), ",")); c = d.cpu
    println(CUDA.name(CUDA.device()), " on ", gethostname(), ", ", Threads.nthreads(), " threads; ", basename(a[1])); CUDA.versioninfo()
    @printf("CPU %s, %d threads: %.2f ms per iteration (product and vectors %.2f, preconditioner %.2f, of this the coarse chain with steps 2 %.2f), %d iterations\n", c.node, c.threads, c.ms_iteration, c.ms_product, c.ms_preconditioner, c.ms_correct, c.its)
    for v in which
        name, how = VERSIONS[v]; GC.gc(); CUDA.reclaim(); free0 = CUDA.free_memory(); P, vec_, cpu, lim, s = load(d; how...); r = solve!(P); X = Array(P.work.f); D = [Dict{String,Float64}() for _ in 1:n]; iterate!(P, n, D); D = [Dict{String,Float64}() for _ in 1:n]; iterate!(P, n, D); names = filter(k -> haskey(D[1], k), NAMES); ms = [median(getindex.(D, k)) for k in names]
        whole = [iterate!(P, n, nothing) for _ in 1:5]; t = [(CUDA.@sync(P.work.f); @elapsed solve!(P)) for _ in 1:3]; f = vec_(d.f)
        @printf("\nversion %d, %s: set-up on the CPU (order of the solves, inverses) %.2f s, copy %.2f s; %d iterations, f differs from the CPU's by %.1e of its norm\n", v, name, s.setup, s.copy, r.its, norm(X .- f) / norm(f)); println("   ", join([@sprintf("%s %.3f", k, m) for (k, m) in zip(names, ms)], " | "), @sprintf(" | sum %.3f", sum(ms)))
        @printf("   whole iteration, median of 5: %.3f ms (%.3f to %.3f); solve %.4f s, %.3f ms per iteration; factor %.1f (product and vectors %.1f, preconditioner %.1f)\n", median(whole), extrema(whole)..., median(t), 1e3median(t) / r.its, c.ms_iteration / median(whole), c.ms_product / sum(ms[1:2]), c.ms_preconditioner / sum(ms[3:end]))
        @printf("   GPU memory: arrays %.2f GB, in use %.2f GB, pool %.2f GB, taken from the device %.2f GB; MB %s\n", sum(s.bytes) / 1e9, CUDA.used_memory() / 1e9, CUDA.cached_memory() / 1e9, (free0 - CUDA.free_memory()) / 1e9, string(map(b -> round(b / 1e6; digits=1), s.bytes))); flush(stdout)
        if get(o, "profile", "false") == "true"; show(stdout, CUDA.@profile iterate!(P, 10, nothing)); println(); end
        P.K === nothing || @printf("   cuDSS, batch %d: analysis %.3f s, factorisation %.4f s, again with new values %.4f s\n", d.dims.T, P.K.times.analysis, P.K.times.factorization, P.K.times.again); P = nothing
    end
end
main(ARGS)
