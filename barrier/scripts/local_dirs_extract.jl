# Input of barrier/scripts/local_dirs.py (experiments X3, X4 of theory/NEXT_EXPERIMENTS.md): sampled states of one problem as plain arrays.
#   source hpc/env.sh; esm_load_julia
#   ESM_LP_THREADS=1 nice -n 19 julia --project=device -t 4 barrier/scripts/local_dirs_extract.jl CONFIG OUT.h5 LABEL=STATE.h5 [...]
# Problem set-up as in extract_c.jl; per state and chain: outputs, flows, residuals, levels; prices of the one-step optima of chain 1
# (device/scripts/step_lp.jl), from which the price regions of rule 3 follow. Arrays are written (chain, step, item), h5py shows the reverse.
ENV["ESM_LP_THREADS"] = "1"
include(joinpath(@__DIR__, "..", "..", "device", "scripts", "ladder_real.jl"))
const JP = ML.JuMP
let src = read(joinpath(@__DIR__, "..", "..", "device", "scripts", "step_lp.jl"), String)
    i = findfirst("\"Fixed data of a problem", src)[1]; j = findfirst("status(x, lo, hi, tol)", src)[1]      # problem, storage_step, sampled_step, copper_step, step_lp
    include_string(Main, src[i:j-1], "step_lp.jl (part)")
end
function extract(args)
    cfg = ML.load_config(args[1]); isempty(cfg.cache_dir) && (cfg.cache_dir = get(ENV, "UPAIR_CACHE", "results/upair/cache"))
    V = upair_setup("far"; cfg); p = problem(V); M = V.M
    ML.HDF5.h5open(args[2], "w") do f
        for (k, v) in ("line_b" => p.b, "line_bus0" => p.bus0, "line_bus1" => p.bus1, "line_limit_MW" => p.lim, "link_bus0" => p.lbus0, "link_bus1" => p.lbus1,
                       "link_limit_MW" => p.kcap, "unit_node" => p.unode, "unit_carrier" => String.(p.ucar), "unit_marginal_cost" => p.mc, "unit_capacity_MW" => p.Acap,
                       "storage_node" => p.snode, "storage_carrier" => String.(p.scar), "storage_k_MW" => p.ks, "hours" => collect(M.sh), "eta_in" => collect(M.sηin),
                       "eta_out" => collect(M.sηout), "inflow" => collect(M.sqt), "beta" => collect(p.βv), "dt_h" => M.Δt, "shed" => M.c_shed, "dump" => M.c_dump, "viol" => M.c_viol)
            f[k] = v
        end
        for a in args[3:end]
            label, file = split(a, "="; limit=2); S = deepcopy(V.S)
            c0 = read_opmix_snapshot!(String(file), S); c0 === nothing && error("no state $file")
            th, om, u, e, dnet = Array(S.θ), Array(S.ω), Array(S.u), Array(S.e), Array(S.dnet)
            R = DV.cost_parts(M, S)[1]; g = ML.HDF5.create_group(f, String(label))
            out, fl, lf = zeros(p.C, p.T, length(p.mc)), zeros(p.C, p.T, length(p.b)), zeros(p.C, p.T, length(p.kcap))
            r, inj, worst = zeros(p.C, p.T, p.N), zeros(p.C, p.T, p.N), 0.0
            price, t0 = zeros(p.T, p.N), time()
            for c in 1:p.C, t in 1:p.T
                q = storage_step(p, e, c, t)[1]; a = sampled_step(p, th, om, u, dnet, q, c, t)
                out[c, t, :] .= a.out; fl[c, t, :] .= a.f; lf[c, t, :] .= a.lf; r[c, t, :] .= a.r; inj[c, t, :] .= q
                worst = max(worst, maximum(abs.(a.r .- R[c, t, :])))
                c == 1 && (price[t, :] .= step_lp(p, dnet, q, c, t).price)
            end
            for (k, v) in ("e" => e, "theta" => th, "output_MW" => out, "line_flow_MW" => fl, "link_flow_MW" => lf, "residual_MW" => r, "injection_MW" => inj, "price_chain1" => price); g[k] = v; end
            ML.HDF5.attributes(g)["file"] = String(file); ML.HDF5.attributes(g)["sweep"] = Int(get(c0, "sweeps", -1))
            println("$label: sweep $(get(c0, "sweeps", -1)), N $(p.N), residual against cost_parts up to $worst MW, $(round(time() - t0)) s"); flush(stdout)
        end
    end
end
extract(ARGS)
