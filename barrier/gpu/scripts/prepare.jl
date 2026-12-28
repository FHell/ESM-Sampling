# What a chain on the GPU needs beside its record: the fixed data of the problem with the record's blocks (`fixed`), and what its observables are made of. Once per start, on the CPU; no factors, no state.
#   ESM_REACTANT_VARIANT=cpu; julia --project=. -t 32 barrier/gpu/scripts/prepare.jl PROBLEM.jls RECORD.jls OUT.jls [zones=N]       RECORD: of barrier/scripts/stage_c.jl (form=net, solver=cg, blocks=coupling, pairs=off); zones: default as in its name
include("cpu_side.jl"); using SparseArrays
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[4:end]); all(==("zones"), keys(o)) || error("options"); t0 = time(); d, s = deserialize(a[1]), deserialize(a[2]); g = s.gauss
    s.accepted !== nothing || error("form=net only"); s.pairs && error("pairs in time are not made on the GPU: pairs=off"); (g.solver, haskey(g.cg, :chosen)) == ("cg", true) || error("solver=cg, blocks=coupling only"); m = match(r"Q(\d+)", basename(a[2]))
    zones = haskey(o, "zones") ? parse(Int, o["zones"]) : m === nothing ? error("no zones in the record's name: zones=N") : parse(Int, m[1]); zones > 0 || error("zones")
    R = BR.real_system(d; burn=false); sys = R.sys; nc = BR.ncoord(sys.P); lp = BR.LocalPlan(sys, BR.weigh(sys, "zero")); G = gauss(lp, sys, BR.PairMoves(lp.pl, sys.lines), s, zones, "record"); F = fixed(G)
    kinds = G.thin === nothing ? String[] : (k = fill("", F.dims.ns); for (i, q) in enumerate(F.thin.order); k[q] = String(sys.kind[lp.pl.lperm[G.thin.stores[i].lev[1, 1]]])[7:end-3]; end; k)      # level_<kind>_lo, by store of the polytope
    push = get(get(g, :centre, (;)), :push, nothing); names = vcat([q.first for q in sys.obs], ["random $q" for q in 1:20], collect(BR.EXTRA), isempty(s.spread) ? String[] : ["scaled $q" for q in 1:20]); pushG = spzeros(nc, 0)
    if push !== nothing; pn, M = BR.contrasts(R, [parse(Int, m[1]) for m in match.(r"^gas(\d+)$", push.names) if m !== nothing]); pn == push.names || error("contrasts"); pushG = sparse(M); append!(names, ["push $q" for q in pn]); end; names == s.names || error("other observables than the record's")
    u, v = R.stores, R.units; observables = (; place=Int32.(lp.pl.S.perm), F=BR.obs_matrix(sys, nc), f0=[q.second.c for q in sys.obs], push=pushG, scale=copy(sys.scale), spread=Float32.(s.spread), R.Q, R.q0, R.block, names,
        cost=(; smc=d.smc[u], etain=d.etain[u], etaout=d.etaout[u], kind=d.scar[u], node=d.snode[u], mc=d.mc[v], dt=Float64(d.dt), c_shed=Float64(d.c_shed), c_dump=Float64(d.c_dump), cren=Float64(d.cren[1]), d.N))
    serialize(a[3] * ".tmp", (; F..., zones, alone=own_labels(s), kinds, observables)); mv(a[3] * ".tmp", a[3]; force=true)
    @printf("%s: T %d, coordinates %d, limits %d, stores %d, zones %d (coarse vectors %d, %d of single stores), %s; %.2f GB, process %.1f GB, %.0f s\n", a[3], d.T, nc, length(F.a0), F.dims.ns, zones, F.dims.r, length(own_labels(s)), BR.block_line(g.cg.chosen.blocks), filesize(a[3]) / 1e9, Sys.maxrss() / 1e9, time() - t0)
end
main(ARGS)
