# Several years on one card (src/years.jl). Deterministic. The second year is the first one turned round by TURN steps: the year is a ring, so it is a copy of the same year with the same force, but every array that depends on the year holds other numbers, and one that was forgotten in the change of turns shows.
#   run.sh 16 test/years.jl FIXED.jls RECORD.jls [TURN=1000] [STEPS=4] [out=DIR]       out: writes the turned year and its record there (DIR/turned.jls, DIR/K_turned.jls) for scripts/capacity_chain.jl, and nothing else
# 1. Which arrays on the card differ between the two years' `LongSteps` as they are made: only `yearly` and the last centre, or work that no step reads before it has written it (that is what 3 shows); none of those called common (addresses of memory aside: they are the solver's). 2. The centres of both have the same price sums, to the accuracy of the ways.
# 3. In turns, with everything on the card that is not common overwritten before each turn (`trash!`), the numbers of each year are those of the year alone, to the bit; so they are with nothing overwritten; the force is their mean. Steps with rounds, without, a side check. 4. Two copies with the same random numbers: the force of STEPS steps of the chain is that of the single year.
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, Serialization, Test, Printf, Statistics; const BG = BarrierGPU
"rows x steps, or the levels' (k, step, store), moved on by n steps"
turned(v, m, k, T, n) = [vec(circshift(reshape(@view(v[1:m*T]), m, T), (0, n))); vec(circshift(reshape(@view(v[m*T+1:end]), k, T, :), (0, n, 0)))]
turned_year(d, n) = ((; T, nx, mx) = d.dims; q = d.steps; on(M) = circshift(M, (0, n)); merge(d, (; bc=turned(d.bc, nx, 1, T, n), ref=turned(d.ref, nx, 1, T, n), a0=turned(d.a0, mx, 2, T, n), steps=merge(q, (; base=on(q.base), prof=on(q.prof))))))
turned_state(d, s, n) = ((; T, nx, mx) = d.dims; x(v) = turned(v, nx, 1, T, n); u(v) = turned(v, mx, 2, T, n); merge(s, (; x=x(s.x), cx=x(s.cx), u=u(s.u), cu=u(s.cu), p=u(s.p))))
function main(a)
    d, s = deserialize.(a[1:2]); o = Dict(split(z, "="; limit=2) for z in a[3:end]); num(k, v) = parse(Int, get(o, k, string(v))); n, steps = num("TURN", 1000), num("STEPS", 4); d2 = turned_year(d, n); s2 = turned_state(d, s.state, n); set = merge(s.set, (; calm=9, relax=20)); W = BG.Widths(s.state.sig, s.law.q, s.law.rho); nk = length(s.caps)
    if haskey(o, "out"); serialize(joinpath(o["out"], "turned.jls"), d2); serialize(joinpath(o["out"], "K_turned.jls"), merge(s, (; state=s2))); return; end
    build(d, st, shares) = (P = BG.Problem(d); L = BG.LongSteps(BG.Solver(P), d, st; set, s.law.w, W, correctors=4, most=200, short=true, short_most=80, short_even=0.3, short_guard=0.25, short_early=0.02, patience=0, shorten=10, rough=0.02, shares); L.eps = s.set.eps; L)
    held(M=2, always=1) = BG.holding(M, always, s.state.step, nk; slope=true, s.law.w); new(ds, states; more...) = BG.Years(ds, states, set.seed; build, shares=[held() for _ in ds], more...)
    @testset "years" begin
        L, M = build(d, s.state, nothing), build(d2, s2, nothing); A, B = BG.on_card(L), BG.on_card(M); @test first.(A) == first.(B); pool = r"\.pool|\.v\.|\.mk\.|\.K\.|\.S\.(L|wc|u)\b"      # memory as the card gave it
        same(x, y) = eltype(x) <: Ptr || isequal(Array(x), Array(y)); of_year = [pointer(x) for x in (values(BG.yearly(L))..., L.C.x, L.C.u, L.C.p)]; kinds = map(zip(A, B)) do ((k, x), (_, y)); (k, BG.common(k) ? :common : pointer(x) in of_year ? :year : occursin(pool, k) ? :memory : :work, same(x, y), sizeof(x) / 1e6); end
        for w in (:year, :work); println(w == :year ? "copied in at a turn" : "work, or made anew in every step", ": ", join([@sprintf("%s %.1f MB%s", k, m, e ? "" : " (differs)") for (k, c, e, m) in kinds if c == w && (w == :year || m > 1 || !e)], ", ")); end; println("common: $(count(q -> q[2] == :common, kinds)) arrays, ", round(sum(q[4] for q in kinds if q[2] == :common); digits=1), " MB")
        bad = [k for (k, c, e, _) in kinds if c == :common && !e]; isempty(bad) || println("called common, but they differ: ", bad); @test isempty(bad); @test length(of_year) == count(q -> q[2] == :year, kinds) + count(isempty, values(BG.yearly(L)))
        path = [clamp.(s.state.kap .* (1 .+ 0.01i .* sin.(i .+ (1:nk))), L.lo, L.hi) for i in 1:steps]; BG.jump!(L, path[1]); BG.jump!(M, path[1]); u = BG.pulls(L, path[1]); e = u .* (BG.centre_sums(L)[1] .- BG.centre_sums(M)[1]); @printf("centres of the year and of the turned one: price sums apart by %.1e widths at most\n", maximum(abs, e)); @test maximum(abs, e) < 0.05
        BG.free!(L); BG.free!(M); L = M = A = B = nothing; GC.gc(); CUDA.reclaim()
        function run_(Z; check=0, late=false)      # along the path of capacities; every number of every year. late: the year alone measures when the second of a list of two does
            R = []; for (i, c) in enumerate(path); A = BG.lead(Z); A.step += 1; BG.force!(Z, c; whole=check > 0, check, d.steps.cost); push!(R, [(; y.force, y.info.s, y.info.its, y.info.ok, y.info.cost, y.info.share, y.info.income, y.round, x=copy(y.centre.x), u=copy(y.centre.u), p=copy(y.centre.p), y.side) for y in Z.years]); push!(R, copy(A.force)); late && i == 1 && BG.staggered!(Z.years[1].shares, 2, 2); end; return R
        end
        seeds = [set.seed, BG.seed_of(set.seed, 2)]; free_!(Z) = (BG.free!(BG.lead(Z)); GC.gc(); CUDA.reclaim())
        function by_itself(y; check=0); Z = BG.Years([(d, d2)[y]], [(s.state, s2)[y]], seeds[y]; build, shares=[held()]); r = run_(Z; check, late=y == 2); println("year $y alone: ", round(BG.taken(Z) / 1e9; digits=2), " GB; steps with rounds: ", [i for i in 1:steps if !isempty(r[2i-1][1].its)]); free_!(Z); return r; end
        alone0 = by_itself.(1:2)
        for (spoil, check) in ((true, 0), (false, 0), (true, 20))
            alone = check == 0 ? alone0 : by_itself.(1:2; check); Z = new([d, d2], [s.state, s2]; spoil); r = run_(Z; check); ok = all(isequal(r[2i-1][y], alone[y][2i-1][1]) for i in 1:steps, y in 1:2); mean_ = all(r[2i] == (alone[1][2i-1][1].force .+ alone[2][2i-1][1].force) ./ 2 for i in 1:steps)
            ok || for i in 1:steps, y in 1:2; bad = [k for k in keys(r[2i-1][y]) if !isequal(r[2i-1][y][k], alone[y][2i-1][1][k])]; isempty(bad) || println("   step $i, year $y: other $bad, force by ", maximum(abs, r[2i-1][y].force .- alone[y][2i-1][1].force)); end
            println("in turns, everything overwritten before a turn: $spoil, side checks: $(check > 0): the bits of each year alone: $ok, the force their mean: $mean_; ", round(BG.taken(Z) / 1e9; digits=2), " GB"); @test ok; @test mean_; free_!(Z)
        end
        F = map(((ds, k),) -> (Z = BG.Years(ds, fill(s.state, length(ds)), set.seed; build, shares=[held() for _ in ds], same=true); f = []; for _ in 1:max(steps, 5); BG.capacity_step!(Z); push!(f, (copy(BG.lead(Z).force), copy(BG.lead(Z).kap))); end; free_!(Z); f), (([d], 1), ([d, d], 2)))
        e = maximum(maximum(abs, W.D .* (x[1] .- y[1])) for (x, y) in zip(F...)); println("two copies, the same random numbers, $(length(F[1])) steps of the chain: force apart by at most $e widths, capacities the same bits: ", all(x[2] == y[2] for (x, y) in zip(F...))); @test e < 1e-6
    end
end
main(ARGS)
