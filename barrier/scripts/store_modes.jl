# E76 (X29) (root environment): what is left of the coupling of the stores after the blocks of the preconditioner, on the last state of a stage_c.jl run by conjugate gradients.
#   julia --project=. -t 16 barrier/scripts/store_modes.jl PROBLEM.jls RECORD.jls OUT.jls [steps=5,72,100:110,...] [most=300] [raw=DIR] [groups=16,32,64 least=0.002] [zones=0,16,32] [repeat=1]
# Through hpc/run.sh (script mode) the config.toml before the files is ignored. 1. The spectrum of the whole preconditioned system from one solve of `most` iterations (Lanczos): its ends, and how many lie outside.
# 2. Per step t: F, the energy of all stores' level changes (walls included), against its diagonal blocks: all eigenvalues; for the outermost ones how many stores carry the vector (1 / sum of its squared shares).
# raw=DIR: per step F_<t>.f32 (stores x stores, Float32, without the walls), and for all steps limits.f64, walls.f64 (stores x steps: energy of the own level limits, of the kinks' walls), stores.txt (node, kind, MW, MWh, block), README.txt.
# groups, least: blocks chosen anew from the couplings in the run's own steps with this threshold, and the iterations of the same round with them; zones: each with so many parts of the grid as a coarse space (`Coarse`) as well. steps=none: only this.
# OUT: (; lanczos, stores (node, carrier, MW), blocks, modes = [(; t, F, own, values, vectors: the 40 lowest and the 40 highest, l: energy of the own level limits)]).
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, Statistics, LinearAlgebra
const BR = Barrier
function main(args)
    files = filter(z -> endswith(z, ".jls") && !occursin("=", z), args); d, s = deserialize(files[1]), deserialize(files[2]); o = Dict(split(z, "="; limit=2) for z in args if occursin("=", z)); BLAS.set_num_threads(1)
    R = BR.real_system(d; burn=false); sys = R.sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); PM = BR.PairMoves(lp.pl, sys.lines); cg = s.gauss.cg; lists = cg.chosen.blocks
    x0 = similar(s.x); x0[lp.pl.S.perm] .= s.x; C = BR.Chain(lp, x0; k=s.k, seed=7, shifts=BR.level_shifts(sys)); G = BR.Gauss(C; alpha=s.gauss.alpha, lines=reduce(vcat, PM.groups), sys, cg=(; cg.tol, region=lists)); S = G.cg; S.ref .= cg.ref; K = S.P
    C.x .= s.x; C.u .= s.u; C.round = s.round + 1; G.z .= s.gauss.z; BR.refresh!(C); BR.auxiliaries!(G); BR.wall_energies!(S, C, G.W, G.S.k); lost = BR.setup!(K, C, S.walls); BR.right_side!(G); println("pivots lost $lost; $(length(K.stores)) stores, $(length(K.regions)) blocks"); flush(stdout)
    kap = (1 + G.alpha) / (1 - G.alpha); c = 1 + 1 / kap; al, be, rz = Float64[], Float64[], Float64[]; BR.solve!(S, C, G.W, G.S.k, kap); println("this round as the run makes it: $(S.its) iterations, the run's last ones ", Int.(cg.its[end-4:end])); flush(stdout); S.fixed = parse(Int, get(o, "most", "300")); BR.solve!(S, C, G.W, G.S.k, kap; watch=(z, new, b, a) -> (push!(al, a); push!(be, b); push!(rz, new))); n = length(al)
    i0 = something(findlast(==(0.0), be), 1); i0 > 1 && println("begun anew at iteration $i0"); J = 1:something(findfirst(<(1e-14 * rz[1]), rz), n + 1)-1; i0 > 1 && (J = 1:min(last(J), i0 - 1)); a, b = al[J], be[J]; m = length(a)
    w = eigvals(SymTridiagonal([1 / a[i] + (i > 1 ? b[i] / a[i-1] : 0.0) for i in 1:m], [sqrt(b[i+1]) / a[i] for i in 1:m-1])) ./ c
    println("Lanczos, $m iterations; lowest ", round.(w[1:min(12, m)]; sigdigits=3), "; highest ", round.(w[max(1, m - 11):m]; sigdigits=3)); println("  outside: below 0.05 $(count(<(0.05), w)), 0.2 $(count(<(0.2), w)), 0.5 $(count(<(0.5), w)); above 2 $(count(>(2), w)), 5 $(count(>(5), w)), 10 $(count(>(10), w))")
    println("  squared residual (norm of the preconditioner) after 1, 50, 100, ...: ", [@sprintf("%.2g", rz[i]) for i in [1; 50:50:n]]); flush(stdout)
    info = [(; node=d.snode[q], car=d.scar[q], MW=d.ks[q], MWh=d.ks[q] * d.h[q]) for q in R.stores]; inf = info[K.stores]; steps = get(o, "steps", "") == "none" ? Int[] : reduce(vcat, [(v = parse.(Int, split(z, ":")); v[1]:v[end]) for z in split(get(o, "steps", "5,72,100,180,259,288,348"), ",")]); raw = get(o, "raw", ""); isempty(raw) || mkpath(raw); Ls, Ws = zeros(length(K.stores), length(steps)), zeros(length(K.stores), length(steps)); out = Vector{Any}(undef, length(steps)); BLAS.set_num_threads(Threads.nthreads())
    for (j, t) in enumerate(steps)
        Z = BR.answers!(K.Z[1], K.V[1], K, C, t); F = Matrix(Z'Z); isempty(raw) || write(joinpath(raw, "F_$t.f32"), Float32.(F)); wall = isempty(S.walls) ? zeros(length(K.stores)) : S.walls[K.stores, t]; F += Diagonal(wall); Ws[:, j] .= wall; B = zeros(size(F)); for r in K.regions; i = r.o+1:r.o+r.tree.b; B[i, i] .= F[i, i]; end
        l = [(q = BR.limit_at(K.lp, i, t); C.r[q]^2 / C.q[q] + C.r[q+1]^2 / C.q[q+1]) for i in K.stores]; Ls[:, j] .= l; h = 1 ./ sqrt.(diag(F)); e = eigen(Symmetric(h .* F .* h'), Symmetric(h .* B .* h')); v = e.values; ns = length(v)
        p = [(x = abs2.(e.vectors[:, i]); x ./= sum(x); (count(<(0.9), cumsum(sort(x; rev=true))) + 1, argmax(x), (q = sum(x[e.vectors[:, i] .> 0]); max(q, 1 - q)))) for i in 1:ns]; say(i) = @sprintf("%.3g (90 %% on %.0f stores, one sign %.2f, first %s n%d %.0f MW)", v[i], p[i][1], p[i][3], inf[p[i][2]].car, inf[p[i][2]].node, inf[p[i][2]].MW)
        println("step $t: below 0.05 $(count(<(0.05), v)), 0.2 $(count(<(0.2), v)), 1/3 $(count(<(1 / 3), v)); above 2 $(count(>(2), v)), 3 $(count(>(3), v)), 5 $(count(>(5), v)), 10 $(count(>(10), v)); share of the own level limits in the diagonal, median $(round(median(l ./ (l .+ diag(F))); sigdigits=2))")
        println("   lowest  ", join(say.(1:5), "; ")); println("   highest ", join(say.(ns:-1:ns-4), "; ")); flush(stdout); out[j] = (; t, l, values=v, low=Float32.(e.vectors[:, 1:40]), high=Float32.(e.vectors[:, ns-39:ns]))
    end
    serialize(files[3], (; lanczos=(; al, be, rz, w), stores=inf, blocks=[r.o+1:r.o+r.tree.b for r in K.regions], modes=out))
    if !isempty(raw)
        write(joinpath(raw, "limits.f64"), Ls); write(joinpath(raw, "walls.f64"), Ws); bl = zeros(Int, length(inf)); for (i, r) in enumerate(K.regions); bl[r.o+1:r.o+r.tree.b] .= i; end
        open(io -> (println(io, "node kind MW MWh block"); for (q, i) in zip(inf, bl); println(io, "$(q.node) $(q.car) $(q.MW) $(q.MWh) $i"); end), joinpath(raw, "stores.txt"), "w")
        write(joinpath(raw, "README.txt"), "$(files[2]), after round $(s.round). F_<t>.f32: $(length(inf)) x $(length(inf)), Float32, energy of the stores' level changes e(t) - e(t+1) in step t (Schur complement, WITHOUT the walls of the kinks and without the level limits). limits.f64, walls.f64: stores x steps, Float64, columns = steps $(join(steps, " ")); limits: r^2/q of the two level limits at the start of step t, on e(t) alone. walls: to be added to the diagonal of F. Order of the stores: stores.txt.\n")
    end
    for g in filter(!isempty, split(get(o, "groups", ""), ","))
        least = parse(Float64, get(o, "least", "0.002")); BLAS.set_num_threads(1); ls = BR.merge_blocks(BR.coupling(K, C, S.walls, cg.chosen.steps; half=true), parse(Int, g); least); b = length.(ls); println("groups of $g, threshold $least: $(length(b)) blocks, largest $(maximum(b)), alone $(count(==(1), b))"); base = NaN
        for r in parse.(Int, split(get(o, "zones", "0"), ",")), i in 1:parse(Int, get(o, "repeat", "1"))
            S.P = BR.Cheap(C, sys, ls; like=K, zones=r); ts = @elapsed lost = BR.setup!(S.P, C, S.walls); S.fixed = 0; S.time .= 0; f0 = S.fails; tm = @elapsed BR.solve!(S, C, G.W, G.S.k, kap)
            @printf("  %2d zones: %3d iterations%s; set-up %.2f s (coarse space %.2f), solve %.2f s (products %.2f, preconditioner %.2f), together %.2f s; pivots lost %d, coarse %d\n", r, S.its, S.fails > f0 ? ", GIVEN UP" : "", ts, r == 0 ? 0.0 : S.P.coarse.time[1], tm, S.time[2], S.time[3], ts + tm, lost, r == 0 ? 0 : S.P.coarse.lost[1]); flush(stdout)
        end
        S.P = K; BR.setup!(K, C, S.walls)
    end
end
main(ARGS)
