# X26, first part (E71): iterations per solve of the Gaussian rounds from arrived states, with blocks of several numbers of store nodes, everything else equal (same states, same random numbers).
#   nice -n 19 julia --project=. -t 4 barrier/scripts/regions_test.jl DATA.jls REGIONS(4,8,16) C_A_....jls [C_B_....jls ...] [rounds=8] [tol=0.1] [code=DIR of the package, default: this one]
# States: the last ones of records of stage_c.jl (double precision; the kept states are in single precision and break narrow limits). The first round of a setting is not counted.
code = something(findfirst(startswith("code="), ARGS), 0); include(joinpath(code == 0 ? joinpath(@__DIR__, "..") : joinpath(ARGS[code][6:end], "barrier"), "src", "Barrier.jl"))
using Printf, Serialization, Statistics, LinearAlgebra
const BR = Barrier
BLAS.set_num_threads(1)
function main(args)
    a = filter(!contains("="), args); o = Dict(split(z, "="; limit=2) for z in args if contains(z, "=")); num(k, v) = parse(Float64, get(o, k, v))
    d = deserialize(a[1]); R = BR.real_system(d; burn=false); sys = R.sys; P = BR.weigh(sys, "zero"); lp = BR.LocalPlan(sys, P); PM = BR.PairMoves(lp.pl, sys.lines); nr = Int(num("rounds", "8")); S = deserialize.(a[3:end])
    println("$(a[1]): $(BR.ncoord(P)) coordinates, beta $(P.beta), $(length(S)) states, $nr rounds each, k $(S[1].k), tol $(num("tol", "0.1")), threads $(Threads.nthreads())")
    for reg in parse.(Int, split(a[2], ","))
        its = Int[]; ok = Bool[]; fix = Float64[]; sec = zeros(4); t = 0.0; lost = 0
        for (i, s) in enumerate(S)
            y = similar(s.x); y[lp.pl.S.perm] .= s.x; C = BR.Chain(lp, y; k=s.k, seed=900 + i, shifts=BR.level_shifts(sys))
            G = BR.Gauss(C; alpha=0.85, lines=reduce(vcat, PM.groups), walls=true, thin=0, kw=50, sys, cg=(; tol=num("tol", "0.1"), region=reg)); BR.step!(G); G.cg.time .= 0
            for _ in 1:nr; t += @elapsed BR.step!(G); push!(its, G.cg.its); push!(ok, G.last.ok); push!(fix, G.last.fix); end; sec .+= G.cg.time; lost += C.lost
        end
        m = length(its); @printf("region %3d: iterations %.1f (%d to %d), accepted %.2f, largest |log fix| %.2g, pivots lost %d; seconds per round %.2f: set-up %.2f, products %.2f, preconditioner %.2f, noise and test %.2f\n", reg, mean(its), extrema(its)..., mean(ok), maximum(abs, fix), lost, t / m, (sec ./ m)...); flush(stdout)
    end
end
main(ARGS)
