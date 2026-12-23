# Series and autocorrelation times of gpair_check.jl outputs (docs/move_ladder.md §10, §11).
#   julia --project=device -t 1 device/scripts/series_tau.jl series RUN...   4-chain means at chosen sweeps; RUN: out.h5[,continuation.h5...]
#   julia --project=device -t 1 device/scripts/series_tau.jl tau FILE.h5...  first sweep at the hydro level, Sokal tau per chain (late part)
# The equilibrium values in `series` are those of 40 nodes x 24 h.
using ESMSampling, Statistics, Printf
const H = ESMSampling.HDF5

function load4(p)
    H.h5open(p, "r") do f
        K = read(f["K"]); sc = read(f["scalars"]); nm = read(f["scalar_names"]); car = read(f["unit_carrier"])
        agg(c) = vec(mean(dropdims(sum(K[:, car .== c, :]; dims=2); dims=2); dims=1))
        col(n) = vec(mean(sc[:, findfirst(==(n), nm), :]; dims=1))
        Any[agg("hydro"), agg("PHS"), col("op") ./ 1e10, col("dump_MWh") ./ 1e6, col("gas_TWh")]
    end
end
function series(a)
    ps = split(a, ",")
    Y = load4(ps[1]); for p in ps[2:end]; y = load4(p); Y = [vcat(Y[i], y[i][2:end]) for i in eachindex(Y)]; end
    Y
end
function sokal(x)
    n = length(x); y = x .- mean(x); v = sum(abs2, y) / n; t = 1.0; W = 0
    for k in 1:n÷3
        t += 2 * sum(@view(y[1:n-k]) .* @view(y[1+k:n])) / n / v; W = k
        k >= 5t && break
    end
    t
end
function series_table(runs)
    println("eq: Khyd -10.13 Kphs -0.955 (sd .027) op 5.9596 (sd .0006) dump 35.46 (sd .16) gas 487.74 (sd .05)")
    for a in runs
        Y = series(a); n = length(Y[1]) - 1
        println("== ", a, "  sweeps ", n, "   sw: Khyd Kphs op/1e10 dump gas (4-chain means over the 5 sweeps ending there)")
        for k in (5, 10, 20, 30, 40, 50, 75, 100, 125, 150, 200, n)
            k <= n || continue
            w = max(1, k - 3):k+1
            @printf("  %4d: %8.3f %7.3f %7.4f %7.2f %8.2f\n", k, (mean(Y[i][w]) for i in 1:5)...)
        end
        ok(k) = let w = k-3:k+1; (abs(mean(Y[2][w]) + 0.955) < 0.027, abs(mean(Y[3][w]) - 5.9596) < 0.0006, abs(mean(Y[4][w]) - 35.46) < 0.16) end
        for (i, nm) in enumerate(("PHS", "op", "dump"))
            k = findfirst(k -> ok(k)[i], 5:n)
            println("  first 5-sweep window within eq sd, ", nm, ": ", k === nothing ? "never" : k + 4)
        end
    end
end

function tau_table(files)
    for p in files
        H.h5open(p, "r") do f
            K = read(f["K"]); sc = read(f["scalars"]); nm = read(f["scalar_names"]); car = read(f["unit_carrier"])
            n = size(K, 3); kh = dropdims(sum(K[:, car .== "hydro", :]; dims=2); dims=2)
            ex = sc[:, findfirst(==("export_plus_halves_TWh"), nm), :]
            m4 = vec(mean(kh; dims=1))
            first_ = findfirst(<=(-10.0), m4)
            each = [findfirst(<=(-10.0), kh[c, :]) for c in 1:4]
            burn = min(n ÷ 5, 1000); late = max(burn, 200):n
            th = [sokal(kh[c, late]) for c in 1:4]; te = [sokal(ex[c, late]) for c in 1:4]
            # pooled variance check: chain means against tau-based errors
            @printf("%-22s sweeps %d | first sweep Khyd<=-10.0: 4-chain mean %s, per chain %s | late %d..%d: Khyd %.3f sd %.3f tau %.1f (chains %s), n/tau %.0f | exph sd %.2f tau %.1f (chains %s), n/tau %.0f\n",
                basename(p), n - 1, first_ === nothing ? "never" : string(first_ - 1), join((e === nothing ? "-" : string(e - 1) for e in each), " "),
                first(late) - 1, n - 1, mean(kh[:, late]), mean(std(kh[c, late]) for c in 1:4), mean(th), join((@sprintf("%.0f", x) for x in th), " "),
                length(late) / mean(th), mean(std(ex[c, late]) for c in 1:4), mean(te), join((@sprintf("%.0f", x) for x in te), " "), length(late) / mean(te))
        end
    end
end

if length(ARGS) >= 2 && ARGS[1] == "series"
    series_table(ARGS[2:end])
elseif length(ARGS) >= 2 && ARGS[1] == "tau"
    tau_table(ARGS[2:end])
else
    println("usage: series_tau.jl series|tau FILE... (see the header)")
end
