# The short way to a new centre (`short_way!`): it arrives where the long way does, and every way of giving up leaves nothing behind: the long way after it ends in the bits of the long way alone. Deterministic.
#   run.sh 4 test/short_way.jl FIXED.jls RECORD.jls        RECORD: with at least two steps
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, Serialization, Test; const BG = BarrierGPU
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
        start!(); L.short_most = 1; q = BG.jump!(L, c; short=true); @test q.fell == (; steps=1, why=:steps) && isequal(ends(), long) && C.rel == s.set.acc
        for (why, spoil!, more) in ((:balance, () -> nothing, (; patience=1, worst=0.0)), (:numbers, () -> CUDA.@allowscalar(C.p[1, 1] = NaN), (;)), (:numbers, () -> CUDA.@allowscalar(C.p[1, 1] = Inf), (;)))
            start!(); C.S.P = L.Pc; view(C.h, size(C.s, 1)+1:size(C.h, 1), :) .= 0; BG.constants!(L, c); spoil!(); q = BG.short_way!(C; more...); println(q); @test !q.ok && q.why in (why, why === :numbers ? :setup : why); BG.last_centre!(L); BG.jump!(L, c; short=false); @test isequal(ends(), long)
        end
    end
end
main(ARGS)
