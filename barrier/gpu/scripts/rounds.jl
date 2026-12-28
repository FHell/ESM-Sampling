# Rounds of the CPU's sampler from a saved record, for the comparison with the GPU's (test/rounds.jl): DIR/fixed.jls (cpu_side.jl) and per round the state before it, what the parts made of it, and the test; the last file has the state after them.
#   ESM_REACTANT_VARIANT=cpu; julia --project=. -t 32 barrier/gpu/scripts/rounds.jl PROBLEM.jls RECORD.jls DIR ROUNDS [zones=64] [blocks=new|record|FILE] [most=N: with blocks=new] [thin=Z,KW] [walls=1] [alone=N,N,... | single=M: as in export.jl]
include("cpu_side.jl")
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[5:end]); all(in(("zones", "blocks", "most", "thin", "walls", "alone", "single")), keys(o)) || error("options"); d, s = deserialize(a[1]), deserialize(a[2]); dir = a[3]; N = parse(Int, a[4]); mkpath(dir); sys = BR.real_system(d; burn=false).sys; lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); PM = BR.PairMoves(lp.pl, sys.lines)
    th = haskey(o, "thin") ? parse.(Float64, split(o["thin"], ",")) : (nothing, nothing); G = gauss(lp, sys, PM, s, parse(Int, get(o, "zones", "64")), get(o, "blocks", "new"); most=haskey(o, "most") ? parse(Int, o["most"]) : nothing, thin=th[1], kw=th[2], walls=get(o, "walls", "1") == "1", single=parse(Int, get(o, "single", "0")), alone=haskey(o, "alone") ? parse.(Int, split(o["alone"], ",")) : nothing); C = G.C; S = G.cg; W = G.W; k = G.S.k; F = fixed(G); serialize(joinpath(dir, "fixed.jls"), F)
    @printf("T %d, nx %d, mx %d, stores %d, coarse vectors %d, %s; thin %s; %d threads, %s\n", F.dims.T, F.dims.nx, F.dims.mx, F.dims.ns, F.dims.r, BR.block_line([1:b for b in F.blocks]), F.thin === nothing ? "off" : "$(F.thin.z) kw $(F.kw)", C.ntask, gethostname()); flush(stdout)
    for i in 1:N                                           # `step!`, with copies on the way
        x, u, z = copy(C.x), copy(C.u), copy(G.z); t0 = time_ns(); C.round += 1; C.pass = 1; C.round > 1 && BR.refresh!(C); foreach(i -> BR.shift!(C, i), eachindex(C.shifts)); BR.auxiliaries!(G); e1 = 1e-9 * (time_ns() - t0); xs, us, zs, r = copy(C.x), copy(C.u), copy(G.z), copy(C.r)
        sec = @elapsed (BR.wall_energies!(S, C, W, k); lost = BR.setup!(S.P, C, S.walls); BR.draw_cg!(G, lost)); L = S.levels
        serialize(joinpath(dir, "round$(lpad(i, 3, '0')).jls"), (; C.round, x, u, z, xs, us, zs, r, s=S.s[1:length(r)], walls=wall_arrays(G), wt=copy(W.t), f=copy(S.f), G.last, S.its, why=L.why, L.error, threshold=S.P.need[], count=G.thin === nothing ? Int[] : copy(G.thin.count), seconds=e1 + sec))
        l = G.last; @printf("round %d: %.2f s, iterations %d, %s, accepted %d, log w %.6g, kinks %.6g, residual %.4g, below 0 %d, walls %d%s\n", i, e1 + sec, S.its, L.why, l.ok, l.logw, l.kink, l.fix, l.outside, l.walls, G.thin === nothing ? "" : @sprintf(", level limits with a variable %.3f", sum(G.thin.count) / (2F.dims.ns * F.dims.T))); flush(stdout)
    end
    serialize(joinpath(dir, "round$(lpad(N + 1, 3, '0')).jls"), (; round=C.round + 1, x=copy(C.x), u=copy(C.u), z=copy(G.z)))
end
main(ARGS)
