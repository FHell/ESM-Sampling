# Writes what the move certificate (theory/03_certificate.md) needs from the 76- or 40-node model: transfer templates, gas units,
# line ratings, the node tree and the pair laws, and the gas and flow states at the end of every exchange arm of move_ladder.md §13.
#   nice -n 19 julia --project=device -t 4 theory/scripts/extract_grid.jl CONFIG|ctrl START OUT.h5 DIR...
include(joinpath(@__DIR__, "..", "..", "device", "scripts", "gcomb_check.jl"))
const h5open = ML.HDF5.h5open
function extract(cfgfile, start, out, dirs)
    if cfgfile == "ctrl"
        V = upair_setup("ctrl")
    else
        cfg = ML.load_config(cfgfile)
        cfg.cache_dir = get(ENV, "UPAIR_CACHE", "results/upair/cache"); cfg.cache_mirror = ""
        V = upair_setup("far"; cfg)
    end
    G_ = gpair_setup(V); G, GN = G_.G, G_.GN
    N = V.M.N
    ea, ek = collect(zip(G.bus0, G.bus1)), collect(zip(G.lbus0, G.lbus1))
    merges = DV.gas_merges(N, ea, ek, V.P.E.parts[1:end-1])
    h5open(out, "w") do f
        f["Df"] = G.Df; f["Du"] = G.Du; f["Dtheta"] = G.Dθ
        f["cols_ptr"] = cumsum([1; length.(G.cols)]); f["cols"] = reduce(vcat, G.cols)
        f["bus0"] = G.bus0; f["bus1"] = G.bus1; f["lb"] = G.lb; f["ls"] = G.ls
        f["cap"] = G.cap; f["lbus0"] = G.lbus0; f["lbus1"] = G.lbus1
        f["nodes"] = GN.nodes; f["g"] = GN.g; f["kappa"] = [GN.p[c, n].κ for c in 1:V.C, n in 1:N]
        f["phi"] = Float64.(V.φ); f["beta"] = V.P.βv; f["dt"] = Float64(V.M.Δt); f["T"] = V.M.T; f["N"] = N
        f["merge_ptrA"] = cumsum([1; [length(m[1]) for m in merges]]); f["mergeA"] = reduce(vcat, [m[1] for m in merges])
        f["merge_ptrB"] = cumsum([1; [length(m[2]) for m in merges]]); f["mergeB"] = reduce(vcat, [m[2] for m in merges])
        names = String[]
        for d in dirs
            p = isdir(d) ? joinpath(d, "state.h5") : d
            isfile(p) || continue
            S = deepcopy(V.S); read_opmix_snapshot!(p, S) === nothing && continue
            r, parts = DV.cost_parts(V.M, S)
            nm = isdir(d) ? basename(rstrip(d, '/')) : "start"
            f["states/$nm/y"] = Float32[GN.g[n] > 0 ? GN.p[c, n].κ * S.ω[c, t, GN.g[n]] : 0.0 for c in 1:V.C, t in 1:V.M.T, n in 1:N]
            f["states/$nm/f"] = Float32[G.lb[e] * (S.θ[c, t, G.bus0[e]] - S.θ[c, t, G.bus1[e]]) for c in 1:V.C, t in 1:V.M.T, e in eachindex(G.lb)]
            f["states/$nm/u"] = Float32.(S.u); f["states/$nm/r"] = Float32.(r)
            push!(names, nm)
        end
        f["names"] = names
    end
    println("wrote $out: N = $N, lines $(length(G.lb)), links $(length(G.cap)), templates $(size(G.Df, 2)), states $(length(dirs))")
end
extract(ARGS[1], ARGS[2], ARGS[3], ARGS[4:end])
