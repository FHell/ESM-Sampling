# The short way to a new centre (`short_way!`): it arrives where the long way does, and every way of giving up leaves nothing behind: the long way after it ends in the bits of the long way alone. Deterministic.
#   run.sh 4 test/short_way.jl FIXED.jls RECORD.jls [CPU.jls]        RECORD: with at least two steps; CPU: of scripts/curve_side.jl for the same RECORD with even=0.3 guard=0.25: the same way there
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, Random, Serialization, Test; const BG = BarrierGPU
function main(a)
    d, s = deserialize.(a[1:2]); P = BG.Problem(d); L = BG.LongSteps(BG.Solver(P), d, s.state; s.set, s.law.w, W=BG.Widths(s.state.sig, s.law.q, s.law.rho), correctors=4); C = L.C; k0, y0, c = copy(L.kap), deepcopy(L.centre), s.kap[:, end-1]
    start!() = (BG.at_centre!(L, k0, y0); C.s .= C.u; C.g .= 1; L.short_most = 60); ends() = (; L.kap, deepcopy(L.centre)...)
    @testset "short way" begin
        start!(); q = BG.jump!(L, c; short=false); long = ends(); sl = BG.centre_sums(L)[1]; @test q.fell === nothing
        start!(); q = BG.jump!(L, c; short=true); println("short $(q.steps) steps"); @test q.fell === nothing && q.steps < 60 && maximum(abs, L.centre.u .* L.centre.p .- 1) < 0.0101 && isapprox(BG.centre_sums(L)[1], sl; rtol=1e-2)
        L.short_even = 0.3; start!(); q = BG.jump!(L, c; short=true); println("solves by the gain: short $(q.steps) steps, $(q.its) iterations"); @test q.fell === nothing && q.steps < 60 && q.gave == 0 && maximum(abs, L.centre.u .* L.centre.p .- 1) < 0.0101 && isapprox(BG.centre_sums(L)[1], sl; rtol=1e-2); L.short_even = 0.0
        # its two sums, and the answer it looks at within the descent: the last one before the end is off the final one by no more than the repair step
        start!(); C.S.P = L.Pc; view(C.h, size(C.s, 1)+1:size(C.h, 1), :) .= 0; BG.constants!(L, c); BG.distances!(C); BG.prices!(C); n = BG.numbers(C; mu=1.0); BG.direction!(C, C.d1, n, Val(:given); warm=false, even=0.3); r = abs.(Array(C.d1 ./ C.s)); f = C.S.v.f; g = BG.gain!(C, n, f); @test g ≈ sum(r .^ 2 ./ (1 .+ r))^2 / sum(abs2, r) rtol = 1e-9; @test C.gain ≈ sum(r .^ 2 ./ (1 .+ r))
        y = C.y1 .- f; e = BG.energy(C.S, y, C.h); println("last look off by $(sqrt(e / g)) of the gain, whole step $(sqrt(BG.energy(C.S, f, C.h) / g))"); @test 0 < e < 4.1 * 0.3^2 * g; BG.last_centre!(L)
        # guard and early end: no way of it longer than without, W as defined, a step shortened exactly where W rises, the prices those of the full end; both off: the same steps
        far(f) = clamp.(k0 .* exp.(f .* randn(Xoshiro(3), length(k0))), L.lo, L.hi); acted = 0      # so far that W rises on the way, or that it does not arrive: with a reason, not an error
        way(; c=c, more...) = (start!(); C.S.P = L.Pc; view(C.h, size(C.s, 1)+1:size(C.h, 1), :) .= 0; BG.constants!(L, c); seen = []; C.rel = 0.05; q = BG.short_way!(C; on=x -> push!(seen, x), more...); C.rel = s.set.acc; sums = q.ok ? L.r .* L.W.D .* BG.sums_of(L, (; C.p), Val(:centre); kap=c)[1] : nothing; BG.last_centre!(L); (; q, seen, sums))
        full = way(; even=0.3); off_ = way(; even=0.3, guard=0.0, early=0.0); @test full.q == off_.q && isequal(full.seen, off_.seen) && full.q.shortened == 0
        for (c, guard) in ((c, 0.25), (far(0.2), 0.25), (far(0.5), 0.25), (far(0.5), 0.9), (far(1.5), 0.25)); base = way(; c, even=0.3, patience=0, most=80); y = way(; c, even=0.3, guard, patience=0, most=80); W = [x.gain for x in y.seen]; len = [1.0; [W[i] > W[i-1] ? max(guard, W[i-1] / W[i]) : 1.0 for i in 2:length(W)]]; acted += y.q.ok && y.q.shortened > 0; println("guard $guard: $(y.q.steps) steps ($(y.q.why)) in place of $(base.q.steps) ($(base.q.why)), $(y.q.shortened) shortened; W ", join(round.(W; sigdigits=2), " ")); @test [x.length for x in y.seen] == len[1:length(y.seen)] && y.q.shortened >= count(<(1), len[1:length(y.seen)]) && (!y.q.ok || !base.q.ok || maximum(abs, y.sums .- base.sums) < 0.2); end; @test acted > 0
        forced = way(; even=0.0, guard=0.25, most=3); @test all(x -> isfinite(x.gain), forced.seen)      # the guard needs no `even`
        sums() = L.r .* L.W.D .* BG.sums_of(L, (; C.p), Val(:centre); kap=c)[1]; y = way(; even=0.3, early=0.02, sums); println("early end: $(y.q.steps) of $(full.q.steps) steps, price sums off by at most $(maximum(abs, y.sums .- full.sums)) widths"); @test y.q.ok && y.q.steps <= full.q.steps && maximum(abs, y.sums .- full.sums) < 0.2
        y = way(; patience=0, worst=0.0, even=0.3); @test y.q == full.q      # 0: no giving up on the balance
        start!(); L.short_most = 1; q = BG.jump!(L, c; short=true); @test q.fell == (; steps=1, why=:steps) && isequal(ends(), long) && C.rel == s.set.acc
        for (why, spoil!, more) in ((:balance, () -> nothing, (; patience=1, worst=0.0)), (:numbers, () -> CUDA.@allowscalar(C.p[1, 1] = NaN), (;)), (:numbers, () -> CUDA.@allowscalar(C.p[1, 1] = Inf), (;)))
            start!(); C.S.P = L.Pc; view(C.h, size(C.s, 1)+1:size(C.h, 1), :) .= 0; BG.constants!(L, c); spoil!(); q = BG.short_way!(C; more...); println(q); @test !q.ok && q.why in (why, why === :numbers ? :setup : why); BG.last_centre!(L); BG.jump!(L, c; short=false); @test isequal(ends(), long)
        end
    end
    length(a) > 2 && @testset "against the CPU" begin
        worst = zeros(3)
        for (i, z) in enumerate(deserialize(a[3]).ways)
            C.S.P = L.Pc; BG.at_centre!(L, z.kap, (; x=BG.to_here(P, z.x), u=BG.limits_here(P, z.u), p=BG.limits_here(P, z.p))); view(C.h, size(C.s, 1)+1:size(C.h, 1), :) .= 0; C.g .= 1; C.s .= C.u; BG.constants!(L, z.c); seen = []; C.rel = 0.05; q = BG.short_way!(C; even=0.3, guard=0.25, on=x -> push!(seen, x)); C.rel = s.set.acc
            off = maximum(abs, L.r .* L.W.D .* (BG.sums_of(L, (; C.p), Val(:centre); kap=z.c)[1] .- z.curve.s)); m = min(length(seen), length(z.curve.seen)); W = [abs(seen[j].gain / z.curve.seen[j].W - 1) for j in 1:m]; worst = max.(worst, (W[1], maximum(W[1:min(3, m)]), off))
            println("way $i: steps $(q.steps), CPU $(z.curve.steps); shortened $(q.shortened), CPU $(count(x -> x.l < 1, z.curve.seen)); W off by ", join(round.(W; sigdigits=1), " "), "; price sums by $(round(off; sigdigits=2)) widths"); @test q.ok && abs(q.steps - z.curve.steps) <= 3 && W[1] < 0.02 && off < 0.2
        end; println("largest: W of the first step $(worst[1]), of the first three $(worst[2]), price sums $(worst[3]) widths")
    end
end
main(ARGS)
