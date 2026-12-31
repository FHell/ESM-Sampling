# Rounds in a share of the capacity steps on the card (src/shares.jl in `force!`, `side_check!`). Deterministic.   run.sh 4 test/shares_steps.jl FIXED.jls RECORD.jls
# A share of 1: the steps of today to round-off, the first one from the same rounds. One step with a share just above and one just below its coin, from the same state: weighted with the chances their forces give today's, at any learned correction. A side check changes nothing after it, with rounds or without.
# Income by week (`income_of`): over the weeks the sums of kap times the price sums, of rounds, centre and side check; every week of the centre against plain loops on the CPU over its prices; the weeks of hourly, 3-hour, daily and mixed years.
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, Random, Serialization, Test, Printf; const BG = BarrierGPU
"kinds x weeks from the limits' prices p (limits, step), by plain loops; the hour a step begins in says its week"
function plain_income(L, p, hours)
    H, q = map(Array, (; L.H.prof)), map(Array, L.H.parts); kinds = unique(L.kind); I = zeros(length(kinds), cld(sum(hours), 168)); before = cumsum(hours) .- hours
    for n in eachindex(q.cap), t in eachindex(hours); j = q.cap[n]; h = H.prof[q.prof[n], t]; top = max(L.big, L.small / (L.kap[j] * h)); I[findfirst(==(L.kind[j]), kinds), before[t] ÷ 168 + 1] += L.kap[j] * h * clamp(sum(p[q.row[z], t] for z in q.p[n]:q.p[n+1]-1; init=0.0), -top, top); end; return I
end
"the largest difference between the sum over the weeks and that of kap s over the capacities of a kind, relative"
off(L, I, s) = maximum(k -> (i = findall(==(L.weeks.kinds[k]), L.kind); abs(sum(I[k, :]) / sum(L.kap[i] .* s[i]) - 1)), eachindex(L.weeks.kinds))
function main(a)
    d, s = deserialize.(a[1:2]); S = BG.Solver(BG.Problem(d)); set = merge(s.set, (; calm=6, relax=3)); n = length(s.caps); rel(a, b) = maximum(abs, a .- b) / maximum(abs, b); eps_ = s.set.eps
    make(z, shares) = (L = BG.LongSteps(S, d, z; set, s.law.w, W=BG.Widths(s.state.sig, s.law.q, s.law.rho), correctors=4, short=true, patience=30, shares); L.eps = eps_; L); step!(z, shares) = (L = make(z, shares); BG.capacity_step!(L); L); z0 = s.state
    @testset "weeks" begin
        for (long, n, w) in ((ones(1, 8760), 53, 168), (ones(1, 2920), 53, 56), (ones(1, 365), 53, 7), (ones(1, 8784), 53, 168)); W = BG.parts_by_kind(["b", "a"], [1, 2, 2], long); @test W.kinds == ["b", "a"] && length(W.steps) == n && all(==(w), length.(W.steps[1:end-1])) && reduce(vcat, W.steps) == 1:length(long) && Array(W.lists.from) == [1:w:length(long); length(long) + 1]; end
        long = BG.lengths_of(8760, 3, [2, 50]); W = BG.parts_by_kind(["b", "a"], [1, 2, 1], long); @test [sum(long[r]) for r in W.steps] == [fill(168, 52); 24] && Array(W.lists.part) == [1, 3, 2] && Array(W.lists.first) == [1, 3, 4]
    end
    @testset "shares on the card" begin
        L = step!(z0, nothing); f, s1, z1 = copy(L.force), copy(L.info.s), BG.state(L); @test L.info.share === nothing
        g = -expm1.(-L.kap ./ s.law.w); unit = L.W.D .* L.r .* g; place = (L.kap .+ s.law.w .* log.(g)) ./ L.W.D; M = step!(z0, BG.Shares(1.0, 0, z0.step, n)); e = rel(M.force, f); println("share 1: force apart by $e of the largest"); @test e < 1e-12 && M.info.s == s1 && M.info.its == L.info.its && M.info.share.ran && M.shares.n == 1 && BG.expected(M.shares, place) ≈ unit .* (s1 .- M.info.share.centre)
        u = rand(BG.CpuSums.keyed(L.seed, L.step, (1 << 25) + 1, 1)); rng = Xoshiro(4); q(p) = (Q = BG.Shares(p, 0, z0.step, n); Q.n = 3; z = place .+ randn(rng, n, 3); y = 0.1 .* unit .* M.info.share.centre .* randn(rng, n, 3); Q.early .= hcat((sum(x; dims=2) for x in (y, z, z .^ 2, z .* y))...); Q); A = q(min(1.0, u + 1e-9)); p = A.p; B = q(u); B.early .= A.early
        d0 = BG.expected(A, place) ./ unit; A = step!(z0, A); B = step!(z0, B); i, j = A.info.share, B.info.share; @test i.ran && !j.ran && isempty(B.info.its) && B.shares.n == 3 && A.shares.n == 4 && i.centre == j.centre && B.info.s ≈ j.centre .+ d0 && isequal(B.kap, L.kap)
        e = rel(p .* A.force .+ (1 - p) .* B.force, f); println("share $p: the mean of both forces from today's by $e; each by ", rel(A.force, f), " and ", rel(B.force, f)); @test e < 1e-11
        for N in (A, B); y0, z = BG.state(N), Array(N.R.z); c = BG.side_check!(N, d.steps.cost; rounds=20); m = N.info.share.base .- c.base .* L.host.beta .* d.steps.cost; o = (off(N, c.income.rounds, m), off(N, c.income.centre, N.info.share.centre), off(N, c.income.tens[:, :, 1], m .+ c.tens[:, 1] .* L.host.beta .* d.steps.cost)); println("income by week in a side check, summed, from kap s by ", o); @test maximum(o) < 1e-11 && c.income.kinds == unique(d.steps.kind); @test isequal(BG.state(N), y0) && Array(N.R.z) == z && c.ran == N.info.share.ran && size(c.tens) == (n, 2) && maximum(abs, c.tens[:, 2]) < 1e-9; end
        @test B.info.income === nothing; I, p = A.info.income, Array(A.C.p); e = maximum(abs, I.centre .- plain_income(A, p, ones(Int, size(p, 2)))) / maximum(abs, I.centre); o = (off(A, I.rounds, A.info.s), off(A, I.centre, A.info.share.centre)); println("income by week, summed, from kap s by $o; every week of the centre from plain loops by $e of the largest"); @test maximum(o) < 1e-11 && e < 1e-11
        t = [@elapsed((f(); CUDA.synchronize())) for f in (() -> BG.centre_sums(A), () -> BG.centre_income(A)), _ in 1:5]; println("ms for the price sums of the centre and for its income by week: ", round.(1000 .* minimum(t; dims=2)[:]; digits=2))
    end
end
main(ARGS)
