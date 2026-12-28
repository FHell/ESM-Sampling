# The energies of the coarse vectors from half solves with probes (src/energies.jl) against full products, in every step of real states: errors in parts of what the CPU's `allowed` says for them, sqrt(own_i own_j) for a pair of labels; seconds and iterations of the solve with both.
#   run.sh 16 test/coarse.jl DIR [states=6] [room=4] [years=1]      (DIR: what scripts/rounds.jl wrote; the variables of a round from the chain's own random numbers)
# The measure: full products from five solves, without the stores' own energies, which are added last (where they are 1e10 times a label's own energy, the last digits of the sum are more than is allowed, in every way of making the rest); so the third line says what the full products of one solve, today's way, are off.
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, LinearAlgebra, Serialization, Printf, Statistics, Test; const BG = BarrierGPU; include("../scripts/tiled.jl")
largest(v) = [maximum(getindex.(v, t)) for t in eachindex(v[1])]
seconds(f) = (CUDA.synchronize(); t = @elapsed (f(); CUDA.synchronize()); t)
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[2:end]); d = deserialize(joinpath(a[1], "fixed.jls")); m = parse(Int, get(o, "years", "1")); d0 = d; m == 1 || (d = tiled(d, m)); P = BG.Problem(d; room=parse(Float64, get(o, "room", "4"))); S = BG.Solver(P); (; T, r) = P.dims; mk = S.mk; C = nothing; its = Int[]; ts = Float64[]
    N = min(parse(Int, get(o, "states", "6")), count(startswith("round"), readdir(a[1])) - 1); G = P.S.G; println(CUDA.name(CUDA.device()), " on ", gethostname(), "; ", join(a, " "), "; $r coarse vectors, $(G.n) groups of columns (widths ", join([count(==(w), Array(G.w)) for w in (1, 2, 4, 8)], " "), "), numbers $(length(G.code)) of $(P.S.nnz), rows $(length(G.row))")
    @testset "coarse energies, $(basename(a[1]))" begin for i in 1:N
        q = deserialize(joinpath(a[1], "round$(lpad(i, 3, '0')).jls")); q = (; q.x, q.u, q.z, q.round); m == 1 || (q = (; x=tiled_x(q.x, m, d0.dims), u=tiled_u(q.u, m, d0.dims), z=tiled_u(q.z, m, d0.dims), q.round)); C === nothing ? (C = BG.Chain(S, d; q.x, q.z, q.u, d.seed, q.round)) : (BG.put_state!(C; q.x, q.z, q.u); C.round = q.round)
        K = BG.Keys(C.seed, C.round); BG.refresh!(C); BG.shift!(C, K); BG.auxiliaries!(C, K); n = map((false, true)) do half; BG.setup!(S, C.w; half); BG.solve!(S, BG.inputs(C, K)).its; end; append!(its, n); n_ = copy(S.notes[:coarse])
        own = BG.usual(mk.glam); all_ = collect(1:T); t = [(BG.coarse_energies!(S, all_, own; half); seconds(() -> BG.coarse_energies!(S, all_, own; half))) for half in (false, true)]; append!(ts, t); S.own .= 0; BG.coarse_squares!(S, all_, 5); BG.coarse_caps!(S, all_); E = copy.((mk.K, mk.g, mk.C)); z = CuArray(1 ./ sqrt.(own)); on = CuArray(own .> 0)
        off() = largest([vec(Array(maximum(ifelse.(on .& on', abs.(X .- Y) .* z .* z', 0.0); dims=(1, 2)))) for (X, Y) in zip((mk.K, mk.g, mk.C), E)]) ./ min(0.01, 1 / 2r); worst(e) = [quantile(e, x) for x in (0.5, 0.9, 0.99, 1.0)];
        BG.coarse_energies!(S, all_, own; half=true); e = off(); BG.coarse_energies!(S, all_, own; half=false); f = off()
        @printf("state %d: steps %d: round-off too large %d, full answers %d, of them after three solves %d; all full %.1f ms, half %.1f ms; iterations %d and %d; labels without own energy %d, steps with capped limits %d\n   error in parts of the allowed (median, 90 %%, 99 %%, largest): half %s, in step %d; full answers of one solve %s\n", i, n_..., 1e3 .* t..., n..., count(==(0), own), S.notes[:capped].steps, join((@sprintf("%.2g", x) for x in worst(e)), " "), argmax(e), join((@sprintf("%.2g", x) for x in worst(f)), " ")); flush(stdout)
        @test all(<=(1), e)
    end; println("iterations: full $(sum(its[1:2:end])), half $(sum(its[2:2:end])); ms: full $(round(1e3median(ts[1:2:end]); digits=1)), half $(round(1e3median(ts[2:2:end]); digits=1))"); @test sum(its[2:2:end]) <= 1.02sum(its[1:2:end]); end
end
main(ARGS)
