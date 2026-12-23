# The equilibrium identity where b_a < 1 (b_a = 2/T on level limits, or b = 0).
#   beta E[c.(x - x*)] = n + sum_a (b_a - u_a(x*) Q_a),   Q_a = b_a E[1/u_a]  for b_a > 0,   Q_a = density of u_a at 0 for b_a = 0.
# For b_a << 1 the mean of 1/u comes from u ~ exp(-1/b_a), which no run visits, so the sampled mean is too small. Here, for b_a < 1, the part
# u < 2 eps is taken from the density C u^b (1 + s u) there, with C and s from the shares of u < eps and u < 2 eps (no other information). Error: second
# order in eps over the decay length; printed for eps and eps/2.
#   julia --project=. -t 4 barrier/scripts/identity_b.jl SYSTEM WEIGHTS K PASSES       (K: k for weights zero, kappa otherwise)
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Statistics
const BR = Barrier
Base.include(Main, joinpath(@__DIR__, "systems.jl"))
"Q = coef1 * share(u < eps) + coef2 * share(u < 2 eps) + mean of b/u over u > 2 eps"
function near(b, e)
    m(z) = (z^(b + 1) / (b + 1), z^(b + 2) / (b + 2)); a1, a2 = m(e); b1, b2 = m(2e); t = ((2e)^b, b * (2e)^(b + 1) / (b + 1))
    d = a1 * b2 - a2 * b1; return ((t[1] * b2 - t[2] * b1) / d, (a1 * t[2] - a2 * t[1]) / d)
end
let spec = ARGS[1], w = ARGS[2], k = parse(Float64, ARGS[3]), n = parse(Int, ARGS[4])
    sys = make(spec); ref = BR.references(sys); P = BR.weigh(sys, w); pl = BR.Plan(P; order=sys.order); zero_ = w == "zero"; us = ref.ustar[pl.lperm]; cs = P.beta * sum(P.c .* ref.xstar)
    kind = sys.kind[pl.lperm]; eps0 = [kd == :shed ? 0.2 / (P.beta * 24 * 3000) : 0.2 / (P.beta * 24 * 120.5) for kd in kind]
    cf = [[near(pl.b[a], f * eps0[a]) for a in eachindex(us)] for f in (1.0, 0.5)]
    res = map(1:2) do s
        C = BR.Chain(pl, ref.starts[s]; k=zero_ ? k : k .* P.b, seed=700 + s, shifts=zero_ ? BR.level_shifts(sys) : Vector{Float64}[]); Z = zeros(4, n)
        for i in 1:n
            BR.step!(C, 1); l = sum(pl.bc .* C.x) - cs; Z[1, i] = l
            Z[2, i] = length(C.x) + sum(pl.b[a] == 0 ? 0.0 : pl.b[a] * (1 - us[a] / C.u[a]) for a in eachindex(us))
            for (h, f) in enumerate((1.0, 0.5))
                r = float(length(C.x))
                for a in eachindex(us)
                    u, b = C.u[a], pl.b[a]; r += b; us[a] == 0 && continue
                    b >= 1 && (r -= us[a] * b / u; continue)
                    e = f * eps0[a]; r -= us[a] * ((u < e ? cf[h][a][1] : 0.0) + (u < 2e ? cf[h][a][2] : b / u))
                end
                Z[2+h, i] = r
            end
        end
        Z[:, 1001:end]
    end
    for (h, nm) in ((2, "sampled 1/u"), (3, "wall law, eps"), (4, "wall law, eps/2"))
        zero_ && h == 2 && continue
        out = map(res) do Z; z = Z[1, :] .- Z[h, :]; t = BR.tau_of([z]); se = std(z) * sqrt(max(t.τ, 1) / length(z)); (mean(Z[1, :]), mean(Z[h, :]), se, mean(z) / se); end
        @printf("%-14s %-5s k %4.1f  %-16s lhs %.1f %.1f  rhs %.1f %.1f  se %.1f %.1f  z %+.1f %+.1f\n", sys.name, w, k, nm, out[1][1], out[2][1], out[1][2], out[2][2], out[1][3], out[2][3], out[1][4], out[2][4])
    end
end
