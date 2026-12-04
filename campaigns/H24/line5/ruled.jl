# Rule (d) of campaigns/H24: production means per carrier, arm vs H21 line 2, both over the first 1500 production steps.
# Per chain: production records (after the warm-up, the first 1500 steps), mean over them; SE_c from NB=10 equal
# blocks of those records (sd of block means / sqrt(NB)). Arm mean = mean of the 4 chains, SE_arm = sqrt(sum SE_c^2)/4;
# combined SE = sqrt(SE_arm^2 + SE_base^2); reported |difference| / combined SE.
using Statistics, Printf
import ESMSampling
const ML = ESMSampling
include(joinpath(@__DIR__, "..", "..", "scripts", "replicas", "criterion.jl"))
const A = "/p/projects/coen/esm/archive"
function stats(dir; NB=10)
    R = window_run(read_run(dir), 1500)
    nw = R.cfg.mlda_warmup ÷ R.spc
    out = Dict{String,Tuple{Float64,Float64,Float64}}()
    for (i, nm) in enumerate(R.carriers)
        ms = Float64[]; ses = Float64[]
        for c in R.chains
            x = c.ktot[i, nw+1:end]; n = length(x) ÷ NB
            bm = [mean(x[(b-1)*n+1:b*n]) for b in 1:NB]
            push!(ms, mean(x[1:n*NB])); push!(ses, std(bm) / sqrt(NB))
        end
        out[nm] = (mean(ms), sqrt(sum(abs2, ses)) / length(ms), std(ms))
    end
    return out, R
end
base, Rb = stats("$A/H21/H21-rep76_24h-3658849_2")
println("records per chain in production: ", size(Rb.chains[1].ktot, 2) - Rb.cfg.mlda_warmup ÷ Rb.spc)
for arm in ("traj76-3661063_1", "sparse76-3661063_2", "both76-3661063_3")
    s, R = stats("$A/H24/H24-$arm")
    println("== H24-$arm (production records ", size(R.chains[1].ktot, 2) - R.cfg.mlda_warmup ÷ R.spc, ")")
    for nm in Rb.carriers
        m, se, sdc = s[nm]; mb, seb, _ = base[nm]
        d = m - mb; cse = sqrt(se^2 + seb^2)
        @printf("%-8s arm %.5g (SE %.3g)  base %.5g (SE %.3g)  diff %+.3g  = %.2f combined SE   [%s]\n", nm, m, se, mb, seb, d, abs(d) / cse, abs(d) / cse <= 3 ? "agree" : "BEYOND 3")
    end
end
