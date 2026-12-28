# The energies of the coarse vectors from the stores' answers (`coarse_sums!`) against those from answers of their own, step by step, and what they do to the solve.   run.sh 4 test/coarse_sums.jl DIR|FILE [rounds=3]
# DIR: what scripts/rounds.jl wrote (rounds with the chain's own random numbers), FILE: scripts/export.jl. Unit: sqrt(e_ii e_jj) of the energies e of a step.
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, LinearAlgebra, Serialization, Printf, Statistics, Test; const BG = BarrierGPU
function main(a)
    dir = isdir(a[1]); d = deserialize(dir ? joinpath(a[1], "fixed.jls") : a[1]); N = dir && length(a) > 1 ? parse(Int, split(a[2], "=")[2]) : dir ? 3 : 1; P = BG.Problem(d); Q = BG.Problem(P.dims, P.S, P.M, P.C, P.G, P.V, P.host, merge(P.opts, (; sums=false))); S = BG.Solver(P); (; T, r) = P.dims; mk = S.mk
    C = dir ? (q = deserialize(joinpath(a[1], "round001.jls")); BG.Chain(S, d; q.x, q.z, q.u, d.seed)) : nothing; ok = true
    @testset "$(basename(a[1]))" begin for i in 1:N
        if dir; K = BG.Keys(d.seed, i); BG.refresh!(C); BG.shift!(C, K); BG.auxiliaries!(C, K); st = BG.inputs(C, K); else; st = BG.round_state(P, d); end
        E = map((Q, P)) do X; S.P = X; BG.factor_steps!(S, st.w); BG.block_energies!(S, st.w); BG.coarse_matrix!(S); (Array(mk.K), Array(mk.g), Array(mk.C), Array(S.Z), S.notes[:stiff], count(S.notes[:made]), Array(mk.diag)); end; (A, B) = E
        s(k) = sqrt.(A[7][:, k, :]); s0, s1 = s(1), s(3); s2 = s0 .+ s1; rel(k, u, v) = [maximum(abs(B[k][i, j, t] - A[k][i, j, t]) / max(u[i, t] * v[j, t], 1e-300) for i in 1:r, j in 1:r) for t in 1:T]; e = rel(1, s0, s0), rel(2, s0, s1), rel(3, s2, s1)
        println("round $i: steps from the stores' answers $(B[6]) of $T; stiff steps $(A[5]) and $(B[5])"); for (n, x) in zip(("Z'F Z", "Z'F D", "(D - Z)'F D"), e); @printf("   %s: largest per step: median %.1e, 99 %% %.1e, largest %.1e in step %d\n", n, median(x), quantile(x, 0.99), findmax(x)...); end
        o = sortperm([maximum(@view s0[:, t]) for t in 1:T]; rev=true)[1:5]; println("   the stiffest steps: ", join([@sprintf("%d (energy %.1e, %.1e)", t, maximum(s0[:, t])^2, e[1][t]) for t in o], ", ")); @test A[4] == B[4] && A[5] == B[5]; @test maximum(maximum.(e)) < 1e-3
        w = map((Q, P)) do X; S.P = X; BG.setup!(S, st.w); BG.solve!(S, st); end; println("   solve: $(w[1].its) iterations, $(w[1].why), first gain $(w[1].gains[1]); from the stores' answers $(w[2].its), $(w[2].why), $(w[2].gains[1])"); @test w[1].why === w[2].why && abs(w[1].its - w[2].its) <= max(2, 0.05w[1].its); S.P = P
        dir && (C.round = i; BG.test!(C, K, w[2].why !== :number) && BG.take!(C)); flush(stdout)
    end; end
end
main(ARGS)
