# The ways to the centres of a chain once more, without its rounds: the short way from the record's start through its capacities, one capacity step a way, with other labels of the coarse space or with W per time step written down. They need nothing of the rounds, so they are the chain's own ways up to round-off.
#   run.sh 16 scripts/ways.jl FIXED.jls START.jls RECORD.jls [ways=3] [labels=own,0,-2] [gains=FILE] [rough=0]
# RECORD: of capacity_chain.jl from START, for its options, capacities and labels. labels, one round of the ways for each: own: the record's labels of single stores beside the zones'; N: the first N of them; -Z: none, and every Z zones made one (by number). gains: as capacity_chain.jl, of the first of them.
# rough: after them all once more with the first labels, every way ended as soon as the forces stand to so many widths (`stands!` of src/capacity.jl) and the next one going on from there: how far the forces are off those of the first ones: root mean square, largest, largest along the sum of a kind.
# Every way starts at the last centre of the ways before; the first is made twice and counted the second time (compiler).
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, Serialization, Printf; const BG = BarrierGPU
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[4:end]); all(in(("ways", "labels", "gains", "rough")), keys(o)) || error("options"); d, s, q = deserialize.(a[1:3]); b = q.gpu.asked; b.way == "short" || error("a chain with short ways"); n = min(parse(Int, get(o, "ways", "3")), q.state.step - s.state.step); j0 = s.state.step + 1; q.kap[:, j0] == s.state.kap || error("RECORD does not begin at START")
    wall = BG.walls(s.law.w, q.widths[end][2], b.wall); W = BG.Widths(q.widths[end][2], q.law.q, q.law.rho); set = q.set; per = Vector{Float64}[]
    names = String.(split(get(o, "labels", "own"), ",")); tol = parse(Float64, get(o, "rough", "0")); arms = [(z, 0.0) for z in names]; tol > 0 && push!(arms, (names[1], tol))
    for (turn, (name, rough)) in enumerate(arms)
        P = BG.Problem(d; room=4.0, b.digits); v = name == "own" ? length(q.gpu.alone) : parse(Int, name); alone = v > 0 ? q.gpu.alone[1:v] : Int[]; e = v < 0 ? merge(d, (; base=cld.(d.base, -v))) : d; P = BG.Problem(P, d.lists, BG.zones_of(e, alone)); BG.fits(P, BG.needs_steps(P, d.steps; b.correctors))
        L = BG.LongSteps(BG.Solver(P), d, s.state; set, w=wall, W, digits=b.cdigits, b.lag, b.correctors, b.most, short=true, short_most=b.shortmost, short_acc=b.shortacc, short_even=b.shorteta, short_guard=b.shortguard, short_early=b.shortearly, b.patience, b.quiet, b.shorten, rough); C = L.C
        z = (; kap=copy(L.kap), y=(; x=copy(L.centre.x), u=copy(L.centre.u), p=copy(L.centre.p))); BG.jump!(L, q.kap[:, j0+1]); BG.at_centre!(L, z.kap, z.y); gains = Tuple{Int,Matrix{Float64}}[]; turn == 1 && haskey(o, "gains") && (BG.GAINS[] = Vector{Float64}[]); all_ = Dict{String,Float64}(); steps = its = 0; sec = 0.0
        println("== labels $name: $(P.dims.r) in all", rough > 0 ? "; ways ended early at $rough" : ""); flush(stdout)
        for i in 1:n
            empty!(C.S.time); CUDA.synchronize(); t = @elapsed (r = BG.jump!(L, q.kap[:, j0+i]; rough=rough > 0); CUDA.synchronize()); steps += r.steps; its += r.its; sec += t; mergewith!(+, all_, C.S.time); y = L.r .* W.D .* BG.centre_sums(L)[1]; turn == 1 && push!(per, y); off = maximum(abs, y .- per[i])
            @printf("way %2d: %2d steps, %4d iterations, %.1f s%s; price sums off those of the first labels by at most %.4f widths; the chain took %d and %d\n", i, r.steps, r.its, t, r.fell === nothing ? "" : ", FELL BACK ($(r.fell.why))", off, q.drag[1, j0+i], q.drag[2, j0+i]); flush(stdout)
            rough > 0 && (e = BG.pulls(L, L.kap) ./ (L.r .* W.D) .* (y .- per[i]); @printf("        %s; forces off by %.4f (root mean square), %.3f (largest), %.3f (along a kind)\n", r.ended ? "ended early" : "went all the way", sqrt(sum(abs2, e) / length(e)), maximum(abs, e), maximum(abs(sum(e[L.kind.==k])) / sqrt(count(==(k), L.kind)) for k in unique(L.kind))); flush(stdout))
            BG.GAINS[] === nothing || (push!(gains, (j0 - 1 + i, reduce(hcat, BG.GAINS[]; init=zeros(P.dims.T, 0)))); empty!(BG.GAINS[]); serialize(o["gains"], gains))
        end; BG.GAINS[] = nothing
        @printf("sum: %d steps, %d iterations, %.1f s; seconds a step of the way: %s\n", steps, its, sec, join((@sprintf("%s %.3f", k, all_[k] / steps) for k in sort!(collect(keys(all_)); by=k -> -all_[k])), ", ")); flush(stdout); BG.free!(L); GC.gc(); CUDA.reclaim()
    end
end
main(ARGS)
