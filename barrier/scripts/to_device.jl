# States of stage_c.jl (form=net) as a snapshot of the device sampler, for ladder_real.jl start=FILE and extract_c.jl (campaign H37).
#   nice -n 19 julia --project=. -t 1 barrier/scripts/to_device.jl DATA.jls OUT.h5 RUN_1.jls ... RUN_4.jls      one run per chain: its last state
# DATA is the problem (extract_c.jl). Shed, dump, charge and release are functions of what is written (the device has them so). Stores and units without
# capacity and the commitment keep the values of the far start. Prints the means that the device must find in the first row of its history.
include(joinpath(@__DIR__, "..", "src", "Barrier.jl"))
using Printf, Serialization, HDF5
const BR = Barrier
let d = deserialize(ARGS[1]), out = ARGS[2], files = ARGS[3:end]
    length(files) == d.C || error("$(d.C) chains need as many runs"); R = BR.real_system(d; burn=false); ix = R.idx; s = d.states[1]; T = d.T
    th, om, e, u, uc = (fill!(similar(s.theta, Float64), 0.0), Float64.(s.omega), Float64.(s.e), Float64.(s.u), Float64.(s.uc))
    for (c, f) in enumerate(files)
        r = deserialize(f); occursin("net", basename(f)) || error("$f: not the form without burning")
        x = r.x; length(x) == BR.ncoord(R.sys.P) || error("$f: another problem"); ip = zeros(length(x)); ip[BR.LocalPlan(R.sys, BR.weigh(R.sys, "zero")).pl.S.perm] .= x; x = ip
        low = minimum(BR.slacks(R.sys.P, x) ./ R.sys.width); low > -1e-9 || error("$f: state outside its limits ($low)")
        for t in 1:T
            for n in 1:d.N; ix.theta[n, t] > 0 && (th[c, t, n] = x[ix.theta[n, t]]); end
            for k in eachindex(d.kcap); u[c, t, k] = x[ix.link[k, t]] / d.kcap[k]; end
            for (i, g) in enumerate(R.units); om[c, t, g] = x[ix.unit[i, t]] / d.Acap[g]; end
            for (i, q) in enumerate(R.stores); e[c, t, q] = x[ix.lev[i, t]] / (d.ks[q] * d.h[q] / d.dt); end
        end
        ex = Dict(zip(BR.EXTRA, BR.extras(R, x))); v(nm) = BR.value(R.sys.obs[findfirst(q -> q.first == nm, R.sys.obs)].second, x)
        @printf("chain %d (%s, round %d): op %.8g, gas %.6f, dump %.6f, shed %.6f, Khyd %.6f, Kphs %.6f; smallest distance over width %.1e\n", c, basename(f), r.passes, ex["op"], v("gas_TWh"), ex["dump_TWh"], ex["shed_TWh"], v("Khyd"), v("Kphs"), low)
    end
    mkpath(dirname(out)); h5open(out, "w") do f; for (k, A) in ("theta" => th, "omega" => om, "uc" => uc, "e" => e, "u" => u); f[k] = A; end; create_group(f, "counters"); end
end
