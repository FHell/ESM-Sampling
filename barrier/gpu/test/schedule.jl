# The rounds with alpha = 0 at the start of a chain (`schedule!` in src/round.jl; deterministic): N of them are to the bit those of a chain whose fixed data have alpha = 0 and kap = 1 throughout, those after them to the bit the rounds of a chain with the data's own alpha from the same state. The restart in the middle: test/chain.sh with quiet=.
#   run.sh 4 test/schedule.jl FIXED.jls RECORD.jls [N=3]
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, Serialization, Test; const BG = BarrierGPU
function main(a)
    d, s = deserialize(a[1]), deserialize(a[2]); n = length(a) > 2 ? parse(Int, a[3]) : 3; seed = 7; new(d, x, z, u, round; k...) = BG.Chain(BG.Solver(BG.Problem(d)), d; x, z, u, seed, round, k...)
    run(C, m) = (l = [(BG.round!(C); (C.last, C.solved.its, C.solved.gains)) for _ in 1:m]; (l, BG.state(C))); same(p, q) = isequal(p[1], q[1]) && all(k -> p[2][k] == q[2][k], (:x, :u, :z, :round))
    C = new(d, s.x, s.gauss.z, s.u, 40; quiet=40 + n); first_ = run(C, n); half = (C.F.alpha, C.F.kap, C.S.P.opts.kap, C.S.P.opts.c); then_ = run(C, n); whole = (C.F.alpha, C.F.kap, C.S.P.opts.kap, C.S.P.opts.c); C = nothing; GC.gc(); CUDA.reclaim()
    zero_ = run(new(merge(d, (; alpha=0.0, kap=1.0)), s.x, s.gauss.z, s.u, 40), n); GC.gc(); CUDA.reclaim(); y = first_[2]; own = run(new(d, y.x, y.z, y.u, 40 + n), n); GC.gc(); CUDA.reclaim(); plain = run(new(d, s.x, s.gauss.z, s.u, 40), n)
    println("alpha, kap, kap and c of the solve: ", half, ", then ", whole)
    @testset "alpha by round" begin; @test half == (0.0, 1.0, 1.0, 2.0); @test whole == (d.alpha, d.kap, d.kap, 1 + 1 / d.kap); @test same(first_, zero_); @test same(then_, own); @test !same(first_, plain); end
end
main(ARGS)
