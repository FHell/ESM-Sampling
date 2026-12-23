# Is the value `:upair` settles at the conditional given the rest of the state? Take the hydro trajectories of one state
# into the rest of another (each unit's invariant c = y − j/κ_g kept: the same conditional), run upair-only sweeps, and
# compare with where the target state's own trajectories settle. Needs the states written by upair_check.jl.
#   nice -n 19 julia --project=device -t 4 device/scripts/upair_transplant.jl [SWEEPS]
include(joinpath(@__DIR__, "upair_check.jl"))

function transplant!(S, Src, V, chains)             # chains: source chain of each target chain
    M = V.M; T = M.T
    for u in V.units
        V.scar[u.q] == "hydro" || continue
        ps = DV.upair_params(M, V.ks, V.kg, u.q, u.g, u.n)
        esrc = Src.e[:, :, u.q]
        for c in 1:V.C
            p = ps[c]
            jold = [DV.upair_load(p, S.e[c, t, u.q], S.e[c, mod1(t + 1, T), u.q]) for t in 1:T]
            jnew = [DV.upair_load(p, esrc[chains[c], t], esrc[chains[c], mod1(t + 1, T)]) for t in 1:T]
            S.ω[c, :, u.g] .+= (jnew .- jold) ./ p.κg
            S.e[c, :, u.q] .= esrc[chains[c], :]
        end
    end
end

function run_case(V, name, target, source, chains, nsw)
    S = deepcopy(V.S); read_opmix_snapshot!(target, S)
    Src = deepcopy(V.S); read_opmix_snapshot!(source, Src)
    transplant!(S, Src, V, chains)
    rngs = [MersenneTwister(77 + n) for n in 1:V.M.N]
    hy = [q for q in V.obsq if V.scar[q] == "hydro"]; i104 = findfirst(==(104), hy)
    r = DV.cost_parts(V.M, S)[1]
    hist = Vector{Vector{Float64}}()
    println("== $name")
    for sw in 0:nsw
        if sw > 0
            r = copy(r)
            DV.upair_sweep!(S.e, S.ω, r, V.M, V.ks, V.kg, V.units, V.P.βv, rngs; ndraw=V.M.T)
        end
        parts = DV.cost_parts(V.M, S)[2]
        _, K, _ = observe_upair(V, S, parts)
        cols = [findfirst(==(q), V.obsq) for q in hy]
        if sw in (0, 1, 2, 3, 5, 10, 20, 50, nsw)
            @printf("  sw %3d | Khyd %s | K104 %s\n", sw, join((@sprintf("%6.3f", sum(K[c, cols])) for c in 1:V.C), " "),
                    join((@sprintf("%6.3f", K[c, cols[i104]]) for c in 1:V.C), " "))
        end
    end
    write_opmix_snapshot("results/upair/transplant_$(name)_state.h5", S, Dict("sweeps" => nsw))
end

let nsw = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 100
    V = upair_setup("ctrl")
    st(n) = "results/upair/$(n)_state.h5"
    run_case(V, "ctrlrest_trajhydro", SNAPS["ctrl"], SNAPS["traj"], 1:4, nsw)
    run_case(V, "trajrest_ctrlhydro", SNAPS["traj"], SNAPS["ctrl"], 1:4, nsw)
    run_case(V, "ctrlUrest_trajhydro", st("ctrl_U"), SNAPS["traj"], 1:4, nsw)
    run_case(V, "farUrest_swappedAB", st("far_U"), st("far_U"), [3, 4, 1, 2], nsw)
end
