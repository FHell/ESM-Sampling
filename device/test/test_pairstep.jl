# The capacity pair-exchange step of the replica sampler (device/src/pairstep.jl; docs/system/sampler.md
# §11.2 item 5b, docs/system/testing.md). Deterministic checks only, in the device order:
#   (a) the θ-drift = the derivative of log ρ(k(θ)) + log φ(1 − φ) for an analytic density
#       (independent Gamma densities in k), against a high-precision finite difference;
#   (b) pair totals conserved, unpaired and frozen units untouched;
#   (c) the floors and the box: constructed reflections (floor, the upper bound crossed from inside,
#       none from above, box off), and every pair inside its bounds on random interior starts;
#   (d) the matching: a perfect matching within every field (one odd unit out), from the sort keys;
#   (e) η_p = 0 is bitwise the plain Langevin step (given noise and the RNG form, the same stream);
#   (f) the real Langevin program of the replica driver at 40 nodes × 24 h with the pair step,
#       compiled by Reactant (CPU backend unless REACTANT_BACKEND) = the arrays to round-off.
# The CPU form (`langevin_pair_update`, `langevin_capacities` with pair_eta) against the device
# arrays with the same matching and normals: device/test/test_langevin_dev.jl.
#   nice -n 19 julia --project=device -t 4 device/test/test_pairstep.jl
using ESMDevice, ESMSampling, Random, Test, Printf, Reactant
const ML = ESMSampling
const D = ESMDevice

rng = MersenneTwister(11)
κmin = 1.0

# ---------------------------------------------------------------- (a) drift = d/dθ log target
@testset "(a) θ-drift = finite difference of log ρ(k(θ)) + log φ(1 − φ)" begin
    worst = 0.0
    for case in 1:20
        κ = rand(rng, (100.0, 500.0, 1000.0))
        αa, αb, βa, βb = 1 + 3rand(rng), 1 + 3rand(rng), 1e-4 * (1 + rand(rng)), 1e-4 * (1 + rand(rng))
        ka, kb = 100.0 + 2e4 * rand(rng), 100.0 + 2e4 * rand(rng)
        S = ka + kb + 2κ
        logρ(a, b) = (αa - 1) * log(a) - βa * a + (αb - 1) * log(b) - βb * b
        g(a, α, β) = (α - 1) / a - β                                 # d log ρ / dk
        function F(θ)                                               # log ρ(k(θ)) + log φ(1 − φ), BigFloat
            φ = 1 / (1 + exp(-θ))
            return logρ(φ * S - κ, (1 - φ) * S - κ) + log(φ) + log(1 - φ)
        end
        θ0 = big(log(ka + κ) - log(kb + κ))
        h = big"1e-6"
        fd = Float64((8 * (F(θ0 + h) - F(θ0 - h)) - (F(θ0 + 2h) - F(θ0 - 2h))) / (12h))
        # the drift at the (rounded) state of θ0
        φ = Float64(1 / (1 + exp(-θ0)))
        a1, b1 = Float64(φ * big(S) - κ), Float64((1 - φ) * big(S) - κ)
        d = D.pair_drift([a1 + κ], [b1 + κ], [g(a1, αa, βa)], [g(b1, αb, βb)])[1]
        worst = max(worst, abs(d - fd) / max(1.0, abs(fd)))
    end
    @printf("  drift against the finite difference: max relative error %.2e\n", worst)
    @test worst < 1e-9
    # pair_core moves θ by η d with ξ = 0 and no clip or bound in reach
    uA, uB, gA, gB = [5000.0], [8000.0], [2e-4], [-1e-4]
    η = 1e-3
    a1, b1, S, ncl, ok = D.pair_core(uA .- 500, uB .- 500, gA, gB, [1e6], [1e6], [0.0], 500.0; ηp=η, clip_sd=1e6, κmin, box=true)
    @test log(a1[1]) - log(b1[1]) - (log(uA[1]) - log(uB[1])) ≈ η * D.pair_drift(uA, uB, gA, gB)[1] rtol = 1e-9
    @test a1[1] + b1[1] ≈ S[1] rtol = 1e-14
    @test ok[1] && !ncl[1]
end

# ---------------------------------------------------------------- (b), (d) the matching and the totals
"Partner unit of every unit of row b, from the plan and the uniforms (the sort of `pair_step`)."
function partners(pl, u, b)
    U = length(pl.slot)
    perm = sortperm(pl.slot .+ u[b, :])
    par = collect(1:U)
    for j in 1:U
        par[perm[j]] = perm[pl.pp[j]]
    end
    return par
end
@testset "(b, d) matching per field, pair totals, unpaired and frozen units" begin
    kf = [1, 1, 3, 1, 3, 0, 1, 3, 3, 1, 1, 3, 0, 1]                  # field 1: 7 units (odd), field 3: 5 units, two units of none
    pl = D.pair_plan(kf)
    U, B = length(kf), 4
    @test [bl[1] for bl in pl.blocks] == [1, 3] && [bl[3] for bl in pl.blocks] == [7, 5]
    κu = [f == 3 ? 200.0 : 1000.0 for f in kf]
    hi = 1e3 .+ 9e4 .* rand(rng, U)
    k = κmin .+ (hi .- κmin)' .* rand(rng, B, U)
    g = 1e-3 .* randn(rng, B, U)
    η = ones(B, U); η[2, kf .== 3] .= 0.0                           # field 3 frozen in row 2
    u, ξ = rand(rng, B, U), randn(rng, B, U)
    kn, nclip = D.pair_step(k, g, hi, κu, η, u, ξ, pl; ηp=0.05, clip_sd=3.0, κmin, box=true)
    @test size(kn) == size(k) && length(nclip) == B
    for b in 1:B
        par = partners(pl, u, b)
        @test all(par[par[q]] == q for q in 1:U)                      # an involution
        @test all(kf[par[q]] == kf[q] for q in 1:U)                   # within the field
        @test all(par[q] == q for q in 1:U if kf[q] == 0)             # units of no field unpaired
        for f in (1, 3)
            qs = findall(==(f), kf)
            @test count(q -> par[q] == q, qs) == isodd(length(qs))     # perfect: one out when the count is odd
        end
        for q in 1:U
            p = par[q]
            if p == q || η[b, q] == 0
                @test kn[b, q] === k[b, q]                            # unpaired or frozen: bitwise kept
            elseif q < p
                @test kn[b, q] + kn[b, p] ≈ k[b, q] + k[b, p] rtol = 1e-14   # the pair total
                @test kn[b, q] != k[b, q]
            end
        end
    end
end

# ---------------------------------------------------------------- (c) floors, box, reflection
@testset "(c) floors and box: reflections in θ" begin
    κ, η = 1000.0, 0.01
    s2 = sqrt(2η)
    core(ka, kb, ha, hb, ξ; box=true) = D.pair_core([ka], [kb], [0.0], [0.0], [ha], [hb], [ξ], κ; ηp=η, clip_sd=3.0, κmin, box)
    θof(a, b) = log(a[1]) - log(b[1])
    # floor of a: a step below u_a = κmin + κ lands as far above
    ka, kb = 50.0, 20000.0
    S = ka + kb + 2κ
    θ0 = log(ka + κ) - log(kb + κ)
    a1, b1 = core(ka, kb, 1e6, 1e6, -40.0)
    raw = θ0 + η * (S - 2(ka + κ)) / S - 40s2
    tlo = log(κmin + κ) - log(S - κmin - κ)
    @test raw < tlo
    @test θof(a1, b1) ≈ 2tlo - raw rtol = 1e-10
    # floor of b (the mirror)
    a1, b1 = core(kb, ka, 1e6, 1e6, 40.0)
    @test θof(a1, b1) ≈ -(2tlo - raw) rtol = 1e-10
    # the upper bound of a crossed from inside: reflected (and kept above the floor)
    ka, kb, ha = 10000.0, 10000.0, 10500.0
    S = ka + kb + 2κ
    a1, b1 = core(ka, kb, ha, 1e6, 3.0)
    raw = 0.0 + 3s2
    bhi = log(ha + κ) - log(S - ha - κ)
    @test raw > bhi && a1[1] - κ <= ha
    @test θof(a1, b1) ≈ 2bhi - raw rtol = 1e-10
    # ... none when the box is off
    a1, b1 = core(ka, kb, ha, 1e6, 3.0; box=false)
    @test θof(a1, b1) ≈ raw rtol = 1e-10
    # ... none from above (a started above its bound)
    a1, b1 = core(11000.0, 9000.0, ha, 1e6, 0.5)
    θ0 = log(12000.0) - log(10000.0)
    @test θof(a1, b1) ≈ θ0 + η * (10000.0 - 12000.0) / 22000.0 + 0.5s2 rtol = 1e-10
    # the upper bound of b crossed from inside (θ falls below its lower box bound)
    a1, b1 = core(ka, kb, 1e6, ha, -3.0)
    @test b1[1] - κ <= ha
    @test θof(a1, b1) ≈ -(2bhi - raw) rtol = 1e-10
    # the drift clip: |η d| > c counted and clamped
    _, _, _, ncl, _ = D.pair_core([100.0], [50000.0], [1.0], [0.0], [1e6], [1e6], [0.0], κ; ηp=η, clip_sd=3.0, κmin, box=true)
    @test ncl[1]
    # random interior starts: every pair stays within [κmin, hi] (both units)
    n = 2000
    hA, hB = 500 .+ 1e5 .* rand(rng, n), 500 .+ 1e5 .* rand(rng, n)
    kA, kB = κmin .+ (hA .- κmin) .* rand(rng, n), κmin .+ (hB .- κmin) .* rand(rng, n)
    for ηp in (1e-3, 0.05, 1.0)
        a1, b1, S, _, ok = D.pair_core(kA, kB, 1e-3 .* randn(rng, n), 1e-3 .* randn(rng, n), hA, hB, 3 .* randn(rng, n), κ;
                                       ηp, clip_sd=3.0, κmin, box=true)
        a1, b1 = a1 .- κ, b1 .- κ
        @test all(ok)
        @test all(a1 .>= κmin - 1e-6) && all(b1 .>= κmin - 1e-6)
        inside = (a1 .<= max.(hA, κmin + 1) .+ 1e-6) .& (b1 .<= max.(hB, κmin + 1) .+ 1e-6)
        @printf("  η_p = %g: %d of %d pairs inside both boxes after one step\n", ηp, count(inside), n)
        @test count(inside) == n
    end
end

# ---------------------------------------------------------------- the real program at 40 nodes × 24 h
const ROOT = joinpath(@__DIR__, "..", "..")
cfg = ML.load_config(joinpath(ROOT, "hpc", "configs", "device_smoke.toml"))
cfg.data = joinpath(ROOT, "data", "processed", "model.h5")
cfg.out = joinpath(ROOT, "results", "test_pairstep", "out.h5"); mkpath(dirname(cfg.out))
cfg.checkpoint = ""; cfg.stop_file = ""; cfg.verbose = false
cfg.mlda_warmup, cfg.nsamples, cfg.device_sweeps = 4, 4, 1
t0 = time()
RD = D.replica_device_setup(cfg; families=(:gen0, :gen, :pair0, :soc), compile=false)
@printf("replica set-up (arrays): %.0f s; levels %s, rows %d\n", time() - t0, string(cfg.levels), RD.nch * RD.Mp)
dev, P = RD.dev, RD.P
nch, C, dims = RD.nch, RD.nch * RD.Mp, RD.dims
ph = Val(P.E.measure == :physical)
plans = D.pair_plans(P, RD.ix)
@test any(plans.r.paired) && any(plans.g.paired)
kw = (; rr=P.βk / P.βv, βk=P.βk, clip=RD.ctl.clip, clip_sd=RD.ctl.clip_sd, κmin=RD.ctl.κmin, box=RD.ctl.box)
W = zeros(C); W[[D.slotrow(RD, c, j) for c in 1:nch for j in 1:RD.Mr]] .= 1 / RD.Mr
acc = D.score_acc(dev[:st], dev[:kg], dev[:ks], dev[:RS], dev[:KP], dev[:RP], dev[:acc0], 1.0, dims, ph; βv=P.βv, βk=P.βk)
Ug, Us, Ur = size(dev[:kg], 2), size(dev[:ks], 2), size(dev[:RS].kr, 2)
ξ = (randn(rng, nch, Ug), randn(rng, nch, Us), randn(rng, nch, Ur))
pn = (rand(rng, nch, Ug), rand(rng, nch, Us), rand(rng, nch, Ur), randn(rng, nch, Ug), randn(rng, nch, Us), randn(rng, nch, Ur))
base() = (dev[:st], dev[:kg], dev[:ks], dev[:RS], dev[:dn], dev[:cr], dev[:cap], dev[:KP], dev[:RP], dev[:LP], acc, W)
tail() = (dev[:wsh], dev[:rg], dev[:sg])
"Largest absolute difference of two outputs (arrays and structs of arrays)."
function maxdiff(a, b)
    a isa Union{Number,AbstractArray} && return maximum(abs.(Array(a) .- Array(b)); init=0.0)
    a isa Union{Tuple,NamedTuple} && return maximum(maxdiff(x, y) for (x, y) in zip(values(a), values(b)); init=0.0)
    return maximum(maxdiff(getfield(a, f), getfield(b, f)) for f in fieldnames(typeof(a)); init=0.0)
end
"Largest relative difference of two outputs (|a − b| / max(1, |b|), as test_replica_compiled.jl)."
function maxrel(a, b)
    a isa AbstractArray && return maximum(abs.(Array(a) .- Array(b)) ./ max.(1.0, abs.(Array(b))); init=0.0)
    a isa Number && return abs(a - b) / max(1.0, abs(b))
    a isa Union{Tuple,NamedTuple} && return maximum(maxrel(x, y) for (x, y) in zip(values(a), values(b)); init=0.0)
    return maximum(maxrel(getfield(a, f), getfield(b, f)) for f in fieldnames(typeof(a)); init=0.0)
end
"Every array of two outputs bitwise equal."
function bitwise(a, b)
    a isa AbstractArray && return Array(a) == Array(b)
    a isa Number && return a === b
    a isa Union{Tuple,NamedTuple} && return keys(a) == keys(b) && all(bitwise(x, y) for (x, y) in zip(values(a), values(b)))
    return all(bitwise(getfield(a, f), getfield(b, f)) for f in fieldnames(typeof(a)))
end

@testset "(e) η_p = 0 is the plain step, bitwise" begin
    o0 = D.lgv_pass(base()..., ξ..., tail()..., dims; kw...)
    o1 = D.lgv_pass(base()..., ξ..., tail()..., dims; kw..., pair=(; ηp=0.0, clip_sd=3.0, plans), pnoise=pn)
    @test bitwise(o0, o1)
    @test !D.pair_on(nothing) && !D.pair_on((; ηp=0.0, clip_sd=3.0, plans)) && D.pair_on((; ηp=0.01, clip_sd=3.0, plans))
    r0, r1 = MersenneTwister(5), MersenneTwister(5)
    q0 = D.lgv_pass_rng(base()..., r0, tail()..., dims; kw...)
    q1 = D.lgv_pass_rng(base()..., r1, tail()..., dims; kw..., pair=(; ηp=0.0, clip_sd=3.0, plans))
    @test bitwise(q0, q1) && rand(r0) === rand(r1)                   # the same stream, nothing more drawn
    # the driver's keyword set: no pair entry with langevin_pair_eta = 0
    @test RD.ctl.pair_eta == 0.0
end

pk = (; ηp=0.02, clip_sd=3.0, plans)
lgp(st, kg, ks, RS, dn, cr, cap, KP, RP, LP, acc, W, ξg, ξs, ξr, ug, us, ur, zg, zs, zr, wsh, rg, sg) =
    D.lgv_pass(st, kg, ks, RS, dn, cr, cap, KP, RP, LP, acc, W, ξg, ξs, ξr, wsh, rg, sg, dims; kw..., pair=pk, pnoise=(ug, us, ur, zg, zs, zr))
args_p = (base()..., ξ..., pn..., tail()...)
out_p = lgp(deepcopy(args_p)...)
@testset "(b) in the step: the pair step on the Langevin step's result, pair totals kept" begin
    out_0 = D.lgv_pass(base()..., ξ..., tail()..., dims; kw...)
    @test haskey(out_p[9], :npclip) && !haskey(out_0[9], :npclip)
    for (cls, k0, k1, pl, u) in ((:r, out_0[5].kr, out_p[5].kr, plans.r, pn[3]), (:g, out_0[2], out_p[2], plans.g, pn[1]))
        nmv, worst = 0, 0.0
        for c in 1:nch
            row = D.slotrow(RD, c, 1)
            par = partners(pl, u, c)
            for q in eachindex(par)
                p = par[q]
                p > q || continue
                worst = max(worst, abs((k1[row, q] + k1[row, p]) - (k0[row, q] + k0[row, p])) / (k0[row, q] + k0[row, p] + 1.0))
                nmv += k1[row, q] != k0[row, q]
            end
            @test all(k1[row, q] == k0[row, q] for q in eachindex(par) if par[q] == q)
        end
        @printf("  class %s: %d pairs moved, max relative change of a pair total %.1e\n", cls, nmv, worst)
        @test nmv > 0 && worst < 1e-13
    end
end

@testset "(f) compiled by Reactant = arrays (the Langevin program with the pair step, 40 × 24 h)" begin
    Reactant.set_default_backend(get(ENV, "REACTANT_BACKEND", "cpu"))
    a = map(Reactant.to_rarray, deepcopy(args_p))
    tc = @elapsed f = @compile lgp(a...)
    oc = f(a...)
    d, da = maxrel(oc, out_p), maxdiff(oc, out_p)
    dk = max(maxdiff(oc[2], out_p[2]), maxdiff(oc[3], out_p[3]), maxdiff(oc[5].kr, out_p[5].kr))
    rk = dk / maximum(abs.(Array(out_p[5].kr)))
    @printf("  compile %.0f s; max relative |compiled − arrays| %.2e (absolute %.2e); capacities %.2e MW, relative %.1e\n", tc, d, da, dk, rk)
    @test rk < 1e-12
    @test d < 1e-9
    # the pair step alone, compiled (renewable class)
    pr(k, g, hi, κu, η, u, z) = D.pair_step(k, g, hi, κu, η, u, z, plans.r; ηp=0.02, clip_sd=3.0, κmin, box=true)
    kr = Array(dev[:RS].kr)[[D.slotrow(RD, c, 1) for c in 1:nch], :]
    gr = 1e-3 .* randn(rng, nch, Ur)
    ap = (kr, gr, Array(dev[:LP].hr), Array(dev[:LP].κr), Array(dev[:LP].ηr), pn[3], pn[6])
    o_a = pr(ap...)
    fp = @compile pr(map(Reactant.to_rarray, ap)...)
    o_c = fp(map(Reactant.to_rarray, ap)...)
    @printf("  pair_step alone: max |compiled − arrays| %.2e MW\n", maxdiff(o_c, o_a))
    @test maxdiff(o_c[1], o_a[1]) <= 1e-9 * maximum(abs.(kr)) && Array(o_c[2]) == o_a[2]
    # the RNG form compiles and runs (Reactant's RNG; the stream advances between calls)
    rngd = Reactant.ReactantRNG(Reactant.to_rarray(UInt64[7, 0x9e3779b9]))
    g(st, kg, ks, RS, dn, cr, cap, KP, RP, LP, acc, W, rng, wsh, rg, sg) =
        D.lgv_pass_rng(st, kg, ks, RS, dn, cr, cap, KP, RP, LP, acc, W, rng, wsh, rg, sg, dims; kw..., pair=pk)
    a2 = map(Reactant.to_rarray, deepcopy(base()))
    a3 = map(Reactant.to_rarray, tail())
    fr = @compile g(a2..., rngd, a3...)
    o1 = fr(a2..., rngd, a3...)
    k1 = Array(o1[5].kr)
    o2 = fr(a2..., rngd, a3...)
    @test Array(o2[5].kr) != k1 && all(isfinite, k1) && all(isfinite, Array(o2[1].r))
end
