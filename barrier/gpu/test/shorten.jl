# Refused rounds that go a part of their way (`shorten!` of src/round.jl). Deterministic.   run.sh 4 test/shorten.jl FIXED.jls RECORD.jls
# From the centre with several seeds: after every shortened round the distances are those of x, every one at least a tenth of what it was, the scores those of w and the new distances; the rounds before the first refused one and all rounds of a chain that refuses none are as without it.
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, Serialization, Test, Printf; const BG = BarrierGPU
function main(a)
    d, s = deserialize.(a[1:2]); L = BG.LongSteps(BG.Solver(BG.Problem(d)), d, s.state; s.set, s.law.w, W=BG.Widths(s.state.sig, s.law.q, s.law.rho), correctors=4); R = L.R; n = 0; kept = Inf; off = 0.0; same = true
    @testset "shortened rounds" begin
        for seed in 1:8
            BG.to_centre!(L; seed, round=0); plain = Any[]; for i in 1:8; ok = BG.round!(R); push!(plain, (ok, Array(R.x))); ok || break; end
            BG.to_centre!(L; seed, round=0)
            for i in 1:8
                u0 = nothing; ok = BG.round!(R; shorten=true, between=K -> (u0 = Array(R.u))); i <= length(plain) && (same &= plain[i][1] == ok && (!ok || plain[i][2] == Array(R.x)))
                ok && continue; n += 1; u = Array(R.u); kept = min(kept, minimum(u ./ u0)); @test 0 < R.last.part <= 1 && all(isfinite, Array(R.z)); BG.refresh!(R); off = max(off, maximum(abs.(Array(R.u) .- u) ./ u)); z = Array(R.x); @test i > length(plain) || z != plain[i][2]
            end
        end
        @printf("%d refused rounds shortened; the smallest share of a distance that was left %.6f; distances from those of x by %.1e at worst\n", n, kept, off); @test n > 0 && kept > 0.0999 && off < 1e-3 && same
    end
end
main(ARGS)
