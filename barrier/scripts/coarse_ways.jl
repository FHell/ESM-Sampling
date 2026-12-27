# H82: the coarse space of the levels in the capacity solver, added to the blocks or projected (theory/28 par. 28.7: deflation also takes the large eigenvalues away), at a kept state.
#   julia --project=. -t 32 barrier/scripts/coarse_ways.jl data=FILE from=near_NAME.jls factor=F [region=4] [few=4] [zones=4,16,64] [its=600] [hold=none|capacities]
# hold=capacities: every capacity gets a limit 1e6 times as stiff as itself (as in slow_vectors.jl): do the capacities keep the largest eigenvalue up? (Lemma 87)
# P: blocks, C: coarse part. added: P + C. projected: start C b, then z = P r + C (r - M P r); symmetric because the residual then never has a part in the coarse space. A product more per iteration here (test only;
# C is had as the difference of the preconditioner with and without it). Random right-hand side A'sqrt(h)z. Iterations by the solver's rule for 1e-2 and 1e-3, to a true error of 0.1, 1e-2, 1e-3 (norm of the
# matrix, against the last iterate), extreme Ritz values.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, LinearAlgebra, Random
const BR = Barrier
BLAS.set_num_threads(1)
function main(args)
    o = Dict(split(z, "="; limit=2) for z in args); opt(k, v) = String(get(o, k, v)); int(k, v) = parse(Int, opt(k, v)); d = deserialize(o["data"]); F = BR.free_system(d; start=0.5, factor=parse(Float64, o["factor"])); P = F.P; its = int("its", "600"); region = int("region", "4")
    V0 = BR.Joint(F; region, tiny=true); perm, lperm = V0.pl.S.perm, V0.pl.lperm; q = deserialize(o["from"]); h = (q.p ./ (P.A * q.x .+ P.a0))[lperm]; nt, m, n = V0.n, length(h), length(perm); hold = opt("hold", "none"); hold in ("none", "capacities") || error("hold"); rng = Xoshiro(1); psum(a, b) = BR.psum(j -> a[j] * b[j], nt, length(a))
    b = zeros(n); BR.columns!(b, V0.B, sqrt.(h) .* randn(rng, m), nt); Aq = zeros(m); product!(z, x) = (BR.rows!(Aq, V0.B, x, nt); Aq .*= h; BR.columns!(z, V0.B, Aq, nt); z)      # b: from the weights before anything is held
    k_ = length(F.caps); hold == "none" || (dg = ((P.A .^ 2)' * h[invperm(lperm)])[perm]; for c in 1:k_; h[m-2k_+c] += 1e6 * dg[n-k_+c]; end); BR.matrix!(V0, h); w1, w2 = zeros(n), zeros(n)
    function cg(name, pre!, start)
        R = copy(b); z, y, My = zeros(n), zeros(n), zeros(n); al, be, gains = Float64[], Float64[], Float64[]; rz = 0.0; start === nothing || (x0 = start(b); R .-= product!(My, x0))
        for i in 1:its
            pre!(z, R); new = psum(z, R); new > 0 || (println("   not positive at $i"); break); b_ = rz == 0 ? 0.0 : new / rz; rz = new; y .= z .+ b_ .* y; product!(My, y); a = rz / psum(y, My); push!(al, a); push!(be, b_); push!(gains, a * rz); R .-= a .* My
        end
        r = length(al); rule(e) = something(findfirst(i -> i >= 5 && sum(@view gains[i-4:i]) < e^2 * sum(@view gains[1:i]), 1:r), r); left = reverse(cumsum(reverse(gains))); true_(e) = something(findfirst(<(e^2 * left[1]), left), r)
        v = LAPACK.stev!('N', [1 / al[i] + (i > 1 ? be[i] / al[i-1] : 0.0) for i in 1:r], [sqrt(be[i+1]) / al[i] for i in 1:r-1])[1]
        @printf("%-26s rule 1e-2: %4d, 1e-3: %4d | error 0.1, 1e-2, 1e-3 after %4d %4d %4d | eigenvalues %.1e to %.1f, above 5: %d\n", name, rule(1e-2), rule(1e-3), true_(0.1), true_(1e-2), true_(1e-3), v[1], v[end], count(>(5), v)); flush(stdout)
    end
    @printf("%d coordinates, %d blocks, held: %s\n", n, length(V0.blocks), hold); cg("blocks", (z, R) -> BR.approx!(z, V0, R), nothing)
    for zones in parse.(Int, split(opt("zones", "4,16,64"), ","))
        V = BR.Joint(F; region, tiny=true, zones, split=true, few=int("few", "4")); BR.matrix!(V, h); C!(z, R) = (BR.approx!(z, V, R); BR.approx!(w1, V0, R); z .-= w1; z); k = V.K.coarse.r
        cg("zones=$zones ($k) added", (z, R) -> BR.approx!(z, V, R), nothing); r1, c1 = zeros(n), zeros(n)
        cg("zones=$zones ($k) projected", (z, R) -> (BR.approx!(z, V0, R); product!(w2, z); r1 .= R .- w2; C!(c1, r1); z .+= c1), b -> copy(C!(c1, b)))
    end
end
main(ARGS)
