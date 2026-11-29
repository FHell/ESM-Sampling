# The operation sweep as several compiled programs (device/src/groups.jl; docs/system/device.md §4.1).
#   1. Arrays: the grouped run (every grouping) gives bitwise the state, the guard counter and the random
#      stream of the single program `run_sweeps_g`, for several sweeps; the grouping helpers.
#   2. Reactant (CPU backend, COMPILE=1 default; COMPILE=0 skips): the grouped compiled programs
#      against the single compiled program from the same state and seed, to round-off, guard counts
#      equal; compile seconds of both (the single program traces every family's body in one module,
#      whose names the compiler looks up linearly: the split also shortens the trace);
#      with FAMTIME=1 the per-family timing program of `opmix_device.jl` (`run_sweeps` of one family).
# Configuration: configs/device40.toml (40 nodes daily, 4 chains), the plan's fast families (GFAMS=all:
# every device family: compile is long). Run from the repository root:
#   nice -n 19 julia --project=device -t 4 device/test/test_groups.jl
using ESMDevice, ESMSampling, Random, Test, Printf, Reactant
const ML = ESMSampling
const D = ESMDevice
get(ENV, "COMPILE", "1") != "0" && Reactant.set_default_backend("cpu")

cfg = ML.load_config(joinpath(@__DIR__, "..", "..", "configs", "device40.toml")); cfg.verbose = false
cfg.out = joinpath(@__DIR__, "..", "..", "results", "test_groups.h5")
cfg.device_backend = "cpu"
X = D.device_setup(cfg; families=get(ENV, "GFAMS", "fast") == "all" ? :all : D.FAMILIES_FAST)
pl = X.pl
fams = pl.fams
nf = length(fams)
println("families ($nf): ", join(fams, ", "))
C = size(pl.st.θ, 1)
nsw = 3
mkg() = D.guard_zeros(C, nf)
same(a, b) = all(getfield(a, f) == getfield(b, f) for f in (:θ, :ω, :uc, :e, :u, :r))

@testset "grouping helpers" begin
    @test D.sweep_groups(fams, 0) == [1:nf]
    @test D.sweep_groups(fams, nf) == [1:nf]
    @test D.sweep_groups(fams, 1) == [i:i for i in 1:nf]
    g3 = D.sweep_groups(fams, 3)
    @test vcat(collect.(g3)...) == collect(1:nf) && all(length.(g3) .<= 3)
    gw = D.sweep_groups(1:7, 0; weights=[5, 5, 5, 20, 1, 1, 1], maxweight=10)
    @test gw == [1:2, 3:3, 4:4, 5:7]                           # an overweight family stands alone
    ga = D.plan_groups(fams, -1)
    @test vcat(collect.(ga)...) == collect(1:nf)
    @test D.plan_groups(fams, 0) == [1:nf]
end

@testset "arrays: grouped = single program, bitwise" begin
    cp, sp, k, tabs = pl.cp, pl.sp, pl.k, pl.dev
    fv = Val(fams)
    st1, g1 = D.run_sweeps_g(deepcopy(pl.st), mkg(), cp, sp, k, tabs, nsw, MersenneTwister(5), fv)
    moved = count(st1.ω .!= pl.st.ω) + count(st1.θ .!= pl.st.θ) + count(st1.e .!= pl.st.e)
    @test moved > 0
    for sg in (1, 2, 3, nf - 1, nf)
        groups = D.sweep_groups(fams, sg)
        sp_ = D.sweep_programs(fams, groups, nothing; compile=false)
        r2 = MersenneTwister(5)
        st2, g2 = sp_(deepcopy(pl.st), mkg(), cp, sp, k, tabs, nsw, r2)
        @test same(st1, st2)
        @test g1 == g2
        r1b = MersenneTwister(5); D.run_sweeps_g(deepcopy(pl.st), mkg(), cp, sp, k, tabs, nsw, r1b, fv)
        @test rand(r1b) == rand(r2)                              # the same stream consumed
        @test length(sp_.groups) == length(groups) && sp_.calls == 1 && sp_.sweeps == (length(groups) == 1 ? 0 : nsw)
    end
    # the group programs one by one, with their places in the plan: the counter's columns
    st, g = deepcopy(pl.st), mkg(); rr = MersenneTwister(5)
    for s in 1:nsw, r in D.sweep_groups(fams, 2)
        st, g = D.run_group_g(st, g, cp, sp, k, tabs, rr, Val(Tuple(fams[r])), Val(Tuple(r)), Val(nf))
    end
    @test same(st, st1) && g == g1
end

if get(ENV, "COMPILE", "1") != "0"
    @testset "name counts of the traced module" begin
        R = Reactant.to_rarray
        args = (R(deepcopy(pl.st)), R(mkg()), R(pl.cp), R(pl.sp), R(pl.k), R(pl.dev), Reactant.ReactantRNG(R(UInt64[11, 3])))
        cnt(r) = D.count_names(Tuple(fams[r]), args; fams_all=fams, idx=Tuple(r))
        top(d, nm) = get(d, nm, 0)
        single = [cnt(i:i) for i in 1:nf]
        for i in 1:nf
            m = maximum(values(single[i]))
            @printf("  %-10s most frequent name %-26s %4d (table %d)\n", fams[i], first(sort(collect(single[i]); by=x -> -x[2]))[1], m,
                    D.family_names(fams[i]))
            @test m <= D.family_names(fams[i])                  # the table is an upper bound
        end
        grp = cnt(1:min(3, nf))
        for nm in ("+_broadcast_scalar", "ifelse_broadcast_scalar")   # additive over the families of a group
            @test top(grp, nm) == sum(top(single[i], nm) for i in 1:min(3, nf))
        end
    end
    @testset "compiled (Reactant CPU backend): grouped = single program" begin
        R = Reactant.to_rarray
        nsd = Reactant.ConcreteRNumber(2)
        seed = UInt64[11, 3]
        fresh() = (R(deepcopy(pl.st)), R(mkg()), Reactant.ReactantRNG(R(copy(seed))))
        cpd, spd, kd, tabsd = R(pl.cp), R(pl.sp), R(pl.k), R(pl.dev)
        run(groups) = begin
            st, g, rng = fresh()
            P = D.sweep_programs(fams, groups, (st, g, cpd, spd, kd, tabsd, nsd, rng); compile=true)
            st, g, rng = fresh()
            o = P(st, g, cpd, spd, kd, tabsd, nsd, rng)
            (D.FlatState(map(Array, (o[1].θ, o[1].ω, o[1].uc, o[1].e, o[1].u, o[1].r))...), Array(o[2]), P)
        end
        a = run([1:nf])
        b = run(D.sweep_groups(fams, 3))
        @printf("  compile: single program %.0f s; %d programs %s s (total %.0f s)\n", D.compile_seconds(a[3]), length(b[3].groups),
                join((@sprintf("%.0f", x) for x in b[3].compile_s), "+"), D.compile_seconds(b[3]))
        for f in (:θ, :ω, :uc, :e, :u, :r)
            x, y = getfield(a[1], f), getfield(b[1], f)
            sc = max(maximum(abs.(y); init=0.0), 1.0)
            d = maximum(abs.(x .- y); init=0.0)
            @printf("  %-2s max |single − grouped| = %.2e (relative %.1e)\n", f, d, d / sc)
            @test d <= 1e-8 * sc
        end
        @test a[2] == b[2]
        # the compiled group programs against the arrays form on the same uniforms (one sweep, the
        # given draws of `run_group_g`; the programs compile with U as an argument)
        weyl(n, off) = [mod(0.5 + (off + k) * 0.6180339887498949, 1.0) for k in 1:n]
        U = NamedTuple{fams}(Tuple(let (B, Rr) = size(pl.dev[f].on); reshape(weyl(C * B * 3 * Rr, 17 * i), C, B, 3, Rr); end
                                   for (i, f) in enumerate(fams)))
        Ud = R(U)
        stA, gA = deepcopy(pl.st), mkg()
        stC, gC = R(deepcopy(pl.st)), R(mkg())
        for r in D.sweep_groups(fams, 3)
            gv, iv, nv = Val(Tuple(fams[r])), Val(Tuple(r)), Val(nf)
            stA, gA = D.run_group_g(stA, gA, pl.cp, pl.sp, pl.k, pl.dev, nothing, U, gv, iv, nv)
            gpU(st, g, cp, sp, k, tabs, U) = D.run_group_g(st, g, cp, sp, k, tabs, nothing, U, gv, iv, nv)
            f = D.ftcompile(() -> @compile gpU(stC, gC, cpd, spd, kd, tabsd, Ud))
            stC, gC = f(stC, gC, cpd, spd, kd, tabsd, Ud)
        end
        hostC = D.FlatState(map(Array, (stC.θ, stC.ω, stC.uc, stC.e, stC.u, stC.r))...)
        for f in (:θ, :ω, :uc, :e, :u, :r)
            x, y = getfield(hostC, f), getfield(stA, f)
            sc = max(maximum(abs.(y); init=0.0), 1.0)
            d = maximum(abs.(x .- y); init=0.0)
            @printf("  %-2s max |compiled groups − arrays| = %.2e (relative %.1e)\n", f, d, d / sc)
            @test d <= 1e-8 * sc
        end
        @test Array(gC) == gA
    end
end
