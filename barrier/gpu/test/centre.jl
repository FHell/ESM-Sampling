# The steps of the search for the centre against the CPU's from the same x, s, p, with tight solves on both sides (theory/33_gpu.md §33.12).
#   run.sh 16 test/centre.jl PROBLEM.jls STEPS.jls [zones=4] [acc=1e-9] [digits=1]       STEPS: of scripts/centre_steps.jl
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, LinearAlgebra, Serialization, Printf, Statistics, Test; const BG = BarrierGPU; include("../scripts/centre_host.jl")
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[3:end]); d = centre_data(deserialize(a[1]), 1; zones=parse(Int, get(o, "zones", "4"))); q = deserialize(a[2]); acc = parse(Float64, get(o, "acc", "1e-9")); P = BG.Problem(d; digits=parse(Float64, get(o, "digits", "1"))); C = BG.Centre(BG.Solver(P), d; d.x, tol=acc, rel=acc); weighted = false; pass = 0; put(v) = CuArray(BG.limits_here(P, v))
    @printf("T %d, %d coordinates, %d limits\n", d.dims.T, length(d.x), length(d.a0)); s0 = BG.limits_back(P, C.u); @test maximum(abs.(s0 ./ q.steps[1].before.s .- 1)) < 1e-9; worst = zeros(3)
    if q.steps[1].before.p === nothing; BG.first_prices!(C); end
    for (n, z) in enumerate(q.steps)
        b = z.before; C.x .= CuArray(BG.to_here(P, b.x)); C.s .= put(b.s); b.p === nothing || (C.p .= put(b.p)); z.pass > pass && (pass = z.pass; C.g .= put(q.w); weighted = true); BG.distances!(C); s1, p1 = Array(C.s), Array(C.p)
        r = weighted ? BG.weighted_step!(C) : BG.plain_step!(C); weighted |= r.mu == 1; ds, dp = Array(C.s) .- s1, Array(C.p) .- p1; s2, p2 = BG.limits_here(P, z.after.s), BG.limits_here(P, z.after.p)
        e = (norm((Array(C.s) .- s2) ./ s1) / norm(ds ./ s1), norm((Array(C.p) .- p2) ./ p1) / norm(dp ./ p1), abs(r.ap - z.ap) + abs(r.ad - z.ad)); worst .= max.(worst, e); g = extrema(p1 ./ s1); c = C.S.notes
        @printf("step %3d pass %d: mu %.3g, lengths %.5f %.5f, off by %.1e; ds / s off by %.1e, dp / p by %.1e of itself; dual %.3g (CPU %.3g); weights %.1e to %.1e, iterations %s (CPU %s); capped %d in %d steps, dropped %d, need %.1e, stiff %d, bins from full answers %d, coarse %s\n", n, z.pass, r.mu, r.ap, r.ad, e[3], e[1], e[2], r.dual, z.dual, g..., join(C.its[end-1:end], " "), join(z.its, " "), c[:capped].limits, c[:capped].steps, c[:capped].dropped, c[:need], c[:stiff], c[:full], get(c, :coarse, "")); flush(stdout)
    end
    @printf("largest: lengths %.1e, ds %.1e, dp %.1e; %d further starts, %d solves given up, largest error of a solve %.2g of what was asked\n", worst[3], worst[1], worst[2], C.more, C.gave, sqrt(C.error))
    # the leverages with the CPU's random numbers, at the plain centre: the weights of pass 1
    C.x .= CuArray(BG.to_here(P, q.plain.x)); BG.distances!(C); C.g .= 1; w = Array(BG.leverages!(C; e=0.35, probes=8, draw=j -> (; noise=put(cpu_normals(d, 1, 1, j))))); w = max.(w, 1e-3); v = BG.limits_here(P, q.w); @printf("leverages with the CPU's random numbers: off by %.1e, largest %.1e; sum %.6g of %d coordinates\n", norm(w .- v) / norm(v), maximum(abs.(w .- v) ./ v), sum(w), length(d.x))
    @testset "steps" begin; @test worst[1] < 1e-5; @test worst[2] < 1e-5; @test worst[3] < 1e-5; @test norm(w .- v) < 1e-6 * norm(v); @test C.gave == 0; end
    # labels and blocks as the CPU's functions make them
    A = rand(60, 60); A = A + A'; block = zeros(Int, 60); l = BG.merge_blocks(A, 16; least=0.002); @test l == Host.merge_blocks(A, 16; least=0.002); nd = rand(1:20, 60); @test BG.merge_blocks(A, 16; least=0.002, nodes=nd) == Host.merge_blocks(A, 16; least=0.002, nodes=nd); for (i, I) in enumerate(l); block[I] .= i; end; base = rand(1:4, 60); @test BG.labels(block, base, 16, [3, 9]) == Host.split_labels(block, base, 16, [3, 9])
end
main(ARGS)
