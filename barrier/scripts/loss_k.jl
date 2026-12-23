# What makes a linear observable f = g.x slow on a grid of one step (theory/17_choice_of_k.md §17.3), from the kept states of a run (any k):
#   c_f = Var f / E g'G^-1 g, G = sum a a'/u^2: the spread against the room the limits leave; no k in it. Also its largest value over all linear f:
#         the function is found on one start and judged on the other (X2 of theory/NEXT_EXPERIMENTS.md, first term of D only).
#   L_k = E N / E A along the prototype's own directions for k = 1, 2, 4, 8, 16 (fresh Gamma variables): what the choice of k costs.
#   bound: Var f E N / (E A)^2 >= Var f / sum_j E Var(f | line j) (Prop. 16, step 1), in passes of independent draws.
#   nice -n 19 julia --project=. -t 4 barrier/scripts/loss_k.jl N SEED DIR/snapshot_<name of the run> [STATES=200]
include(joinpath(@__DIR__, "..", "src", "Barrier.jl")); const BR = Barrier
using LinearAlgebra, SparseArrays, Statistics, Printf, Random
include(joinpath(@__DIR__, "systems.jl")); BLAS.set_num_threads(1)
let N = parse(Int, ARGS[1]), seed = parse(Int, ARGS[2]), ns = parse(Int, get(ARGS, 4, "200"))
    sys = make("grid:$N", seed); P = sys.P; n = BR.ncoord(P); pl = BR.Plan(BR.weigh(sys, "zero"); order=sys.order); A = P.A; At = sparse(A')
    X = [Float64.(reshape(reinterpret(Float32, read("$(ARGS[3]).$s.states.f32")), n, :)) for s in "AB"]
    # Float32 rounds the smallest distances away: a state is moved by a thousandth towards the mean, then 5 rounds of the sampler (k = 4) restore the law
    pick = map(1:2) do s
        m = vec(mean(X[s]; dims=2)); ids = round.(Int, range(1, size(X[s], 2); length=ns ÷ 2)); out = Vector{Vector{Float64}}(undef, length(ids))
        Threads.@threads :dynamic for q in eachindex(ids)
            x = 0.999 .* X[s][:, ids[q]] .+ 0.001 .* m; minimum(A * x .+ P.a0) > 0 || (x = 0.99 .* X[s][:, ids[q]] .+ 0.01 .* m)
            c = BR.Chain(pl, x; k=4.0, seed=77 + 1000s + q, ntask=1); for _ in 1:5; BR.step!(c, 1); end; out[q] = BR.coordinates(c)
        end
        out
    end
    named = [k => BR.dense(a, n) for (k, a) in sys.obs]; pushfirst!(named, "cost" => P.c ./ 1e6); g = reduce(hcat, last.(named)); perm = pl.S.perm; gp = g[perm, :]
    # E G^-1 per start, dense
    Ginv = map(pick) do S
        parts = [zeros(n, n) for _ in 1:Threads.nthreads()]
        Threads.@threads :static for t in 1:length(parts); for i in t:length(parts):length(S); u = A * S[i] .+ P.a0; parts[t] .+= inv(cholesky(Symmetric(Matrix(At * Diagonal(1 ./ u .^ 2) * A)))); end; end
        Symmetric(sum(parts) ./ length(S))
    end
    C = [Symmetric(cov(x; dims=2)) for x in X]; q(M, v) = dot(v, M, v)
    ks = (1.0, 2.0, 4.0, 8.0, 16.0); EA = zeros(size(g, 2), length(ks)); EN = copy(EA)
    all_ = vcat(pick...); locks = ReentrantLock()
    Threads.@threads :dynamic for i in eachindex(all_)
        for (ik, k) in enumerate(ks)
            c = BR.Chain(pl, all_[i]; k, seed=1000seed + i, store=true, ntask=1); BR.new_round!(c); a_ = zeros(size(g, 2)); n_ = copy(a_)
            for j in 1:n
                f, la, lb, ow, od = pl.S.first[j], pl.la[j], pl.lb[j], pl.offw[j], pl.offd[j]; h = k * sum((c.D[od+1+a-la] / c.u[a])^2 for a in la:lb)
                for z in axes(g, 2); s = 0.0; for b in f:j; s += gp[b, z] * c.W[ow+1+b-f]; end; a_[z] += s^2; n_[z] += s^2 * h; end
            end
            lock(locks) do; EA[:, ik] .+= a_; EN[:, ik] .+= n_; end
        end
    end
    EA ./= length(all_); EN ./= length(all_)
    println("N $N seed $seed: n $n, $(length(all_)) states; c_f from both starts; loss L_k and the bound Var f EN / EA^2 (passes) for k = ", join(Int.(ks), ", "))
    for (z, (nm, v)) in enumerate(named)
        cf = [q(C[s], v) / q(Ginv[s], v) for s in 1:2]; V = mean(q(C[s], v) for s in 1:2)
        @printf("  %-24s c_f %6.1f %6.1f | L %s | bound %s\n", nm, cf..., join((@sprintf("%6.2f", EN[z, i] / EA[z, i]) for i in eachindex(ks)), " "), join((@sprintf("%6.1f", V * EN[z, i] / EA[z, i]^2) for i in eachindex(ks)), " "))
    end
    for s in 1:2                                                                                                          # worst linear function, found on start s, judged on the other
        F = cholesky(Ginv[s]); W = inv(F.U); T = eigen(Symmetric(W' * C[s] * W)); vs = [W * T.vectors[:, end+1-i] for i in 1:3]
        println("  worst linear function of start $("AB"[s]): ", join((@sprintf("%.0f there, %.0f on the other start", q(C[s], v) / q(Ginv[s], v), q(C[3-s], v) / q(Ginv[3-s], v)) for v in vs), "; "))
    end
end
