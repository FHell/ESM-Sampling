# Rounds in a share of the capacity steps on the card (src/shares.jl in `force!`, `side_check!`). Deterministic.   run.sh 4 test/shares_steps.jl FIXED.jls RECORD.jls
# A share of 1: the steps of today to round-off, the first one from the same rounds. One step with a share just above and one just below its coin, from the same state: weighted with the chances their forces give today's, at any learned correction. A side check changes nothing after it, with rounds or without.
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, Random, Serialization, Test, Printf; const BG = BarrierGPU
function main(a)
    d, s = deserialize.(a[1:2]); S = BG.Solver(BG.Problem(d)); set = merge(s.set, (; calm=6, relax=3)); n = length(s.caps); rel(a, b) = maximum(abs, a .- b) / maximum(abs, b); eps_ = s.set.eps
    make(z, shares) = (L = BG.LongSteps(S, d, z; set, s.law.w, W=BG.Widths(s.state.sig, s.law.q, s.law.rho), correctors=4, short=true, patience=30, shares); L.eps = eps_; L); step!(z, shares) = (L = make(z, shares); BG.capacity_step!(L); L); z0 = s.state
    @testset "shares on the card" begin
        L = step!(z0, nothing); f, s1, z1 = copy(L.force), copy(L.info.s), BG.state(L); @test L.info.share === nothing
        g = -expm1.(-L.kap ./ s.law.w); unit = L.W.D .* L.r .* g; place = (L.kap .+ s.law.w .* log.(g)) ./ L.W.D; M = step!(z0, BG.Shares(1.0, 0, z0.step, n)); e = rel(M.force, f); println("share 1: force apart by $e of the largest"); @test e < 1e-12 && M.info.s == s1 && M.info.its == L.info.its && M.info.share.ran && M.shares.n == 1 && BG.expected(M.shares, place) ≈ unit .* (s1 .- M.info.share.centre)
        u = rand(BG.CpuSums.keyed(L.seed, L.step, (1 << 25) + 1, 1)); rng = Xoshiro(4); q(p) = (Q = BG.Shares(p, 0, z0.step, n); Q.n = 3; z = place .+ randn(rng, n, 3); y = 0.1 .* unit .* M.info.share.centre .* randn(rng, n, 3); Q.early .= hcat((sum(x; dims=2) for x in (y, z, z .^ 2, z .* y))...); Q); A = q(min(1.0, u + 1e-9)); p = A.p; B = q(u); B.early .= A.early
        d0 = BG.expected(A, place) ./ unit; A = step!(z0, A); B = step!(z0, B); i, j = A.info.share, B.info.share; @test i.ran && !j.ran && isempty(B.info.its) && B.shares.n == 3 && A.shares.n == 4 && i.centre == j.centre && B.info.s ≈ j.centre .+ d0 && isequal(B.kap, L.kap)
        e = rel(p .* A.force .+ (1 - p) .* B.force, f); println("share $p: the mean of both forces from today's by $e; each by ", rel(A.force, f), " and ", rel(B.force, f)); @test e < 1e-11
        for N in (A, B); y0, z = BG.state(N), Array(N.R.z); c = BG.side_check!(N, d.steps.cost; rounds=20); @test isequal(BG.state(N), y0) && Array(N.R.z) == z && c.ran == N.info.share.ran && size(c.tens) == (n, 2) && maximum(abs, c.tens[:, 2]) < 1e-9; end
    end
end
main(ARGS)
