# Rung R3r: one real node of the 40-node model (files made by scripts/extract_nodes.jl from the H23 control state).
# Slots are energies per step (MWh); costs EUR/MWh, so beta * cost is the sampler's. The store is the node's hydro
# reservoir (release 0 .. P dt, energy box, constant inflow); the units are the node's dispatchable tranches, shedding
# and dumping (the last two); everything else at the node is inside the load.

const NODE_DIR = joinpath("results", "ladder", "nodes")

function rung3r(T; variant="q104", seed=1, dir=NODE_DIR)
    d = TOML.parsefile(joinpath(dir, "node_$(variant)_T$(T).toml"))
    dt = Float64(d["dt_h"])
    load = d["load_MW"] .* dt
    caps = Float64[]
    costs = Float64[]
    for u in d["units"]
        c, o = u["cap_MW"] * dt, u["old_cap_MW"] * dt
        if o > 0 && u["mc_old"] != u["mc"]
            push!(caps, o); push!(costs, u["mc_old"])
            c - o > 1e-6 && (push!(caps, c - o); push!(costs, u["mc"]))
        else
            push!(caps, c); push!(costs, u["mc"])
        end
    end
    P = d["hydro_power_MW"] * dt
    shed = max(0.0, maximum(load)) + 1.0
    dump = max(0.0, -minimum(load)) + sum(caps) + P
    nd = length(caps)
    nu = nd + 2
    ulo = zeros(nu, T)
    uhi = zeros(nu, T)
    for j in 1:nd
        uhi[j, :] .= caps[j]
    end
    uhi[nd+1, :] .= shed
    ulo[nd+2, :] .= -dump
    s = System(1, T, fill(1, nu), ulo, uhi, vcat(costs, d["c_shed"], -d["c_dump"]), reshape(load, 1, T);
               snode=[1], splo=[0.0], sphi=[P], Emax=[d["hydro_energy_MWh"]], inflow=fill(d["hydro_inflow_MW"] * dt, 1, T))
    return Rung(s, "R3r", variant, T, d["beta"], ["energy half contrast (GWh)", "mean stored energy (GWh)", "cost"])
end

"Lattice steps of the real trajectory move (device/scripts/valley_check.jl: 2, 8, 32 GWh at 24 h), scaled with the step."
real_traj_hs(s::System) = [[2e3, 8e3, 32e3] .* (24 / (8760 / s.T))]
