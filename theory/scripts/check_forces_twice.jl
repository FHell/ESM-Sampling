# 33 §33.7: the energies of the coarse chain by the forces of the stores (cheap) or as full squares (dear). How many steps pass the check of the cheap ones if the step's answers get a second solve? `setup!` of the coarse chain is taken from
# barrier/src/cg.jl as text and its solves put into a loop of PASSES; the second pass solves for what the first has left. One real state, one round.
#   julia --project=. -t 32 theory/scripts/check_forces_twice.jl PROBLEM.jls RECORD.jls [zones=16] [thin=Z,KW]
include(joinpath(@__DIR__, "..", "..", "barrier", "src", "Barrier.jl")); using Serialization, LinearAlgebra, Printf, Statistics; const BR = Barrier; BLAS.set_num_threads(1)
let text = read(joinpath(@__DIR__, "..", "..", "barrier", "src", "cg.jl"), String)
    i = findfirst("function setup!(B::Coarse, K::Cheap", text)[1]; j = findnext("\nend\n", text, i)[end]; f = text[i:j]
    a = "        @inbounds for j0 in 0:NB:2r-1\n"; b = "        if few_\n            E00, E11, E01 = energies(B, t); by_forces!"; count(a, f) == 1 && count(b, f) == 1 || error("the text of setup! has changed")
    f = replace(f, a => "        for pass_ in 1:(few_ ? PASSES[] : 1)\n" * a, b => "        end\n" * b); Core.eval(BR, :(const PASSES = Ref(1))); Base.include_string(BR, f)
end
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[3:end]); d, s = deserialize(a[1]), deserialize(a[2]); g = s.gauss; q = g.cg; R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); PM = BR.PairMoves(lp.pl, sys.lines); x0 = similar(s.x); x0[lp.pl.S.perm] .= s.x
    thin, kw = haskey(o, "thin") ? parse.(Float64, split(o["thin"], ",")) : (0.0, 50.0); C = BR.Chain(lp, x0; k=s.k, seed=5, ntask=Threads.nthreads(), shifts=BR.level_shifts(sys))
    G = BR.Gauss(C; alpha=g.alpha, lines=reduce(vcat, PM.groups), sys, thin, kw, cg=(; q.tol, region=haskey(q, :chosen) ? q.chosen.blocks : q.region, zones=parse(Int, get(o, "zones", "16")), tiny=true, anew=5, soft=true, sums=true, zsums=true, forces=true, split=true, few=16, levels=true))
    G.z .= g.z; G.cg.ref .= q.ref; keep() = (; x=copy(C.x), u=copy(C.u), z=copy(G.z), C.round, r=copy(C.r), t=copy(G.t), G.done); back!(b) = (C.x .= b.x; C.u .= b.u; G.z .= b.z; C.round = b.round; C.r .= b.r; G.t .= b.t; G.done = b.done); b = keep(); B = G.cg.P.coarse
    for p in (1, 1, 2, 3)
        BR.PASSES[] = p; back!(b); BR.step!(G); @printf("%s, %d coarse vectors, %d solve(s) per answer: full products in %d of %d steps, set-up of the coarse chain %.2f s, %d iterations; block energies: %d blocks times steps from full answers of %d, steps with full answers for all %d, factored again %d\n", basename(a[1]), B.r, p, B.lost[3], lp.T, B.time[1], G.cg.its, G.cg.P.again[4], length(G.cg.P.regions) * lp.T, G.cg.P.again[3], G.cg.P.again[1]); flush(stdout)
    end
end
main(ARGS)
