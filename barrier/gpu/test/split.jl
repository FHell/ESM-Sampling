# X78 (a): one year split over several cards (src/split.jl) against the same year on one. On a node with as many cards as the largest P:
#   run.sh 16 test/split.jl FIXED.jls RECORD.jls [parts=2,4] [stage=4] [steps=2] [window=96]       FIXED, RECORD: as for scripts/capacity_chain.jl
# stage 1: one linear solve of a round with the preconditioner of its weights, on one card in the usual order of the elimination and in that of a split year (`ring_rounds(T; parts)`), then split; 2: ways to centres, before that solve and again after it from the same centre (what a round leaves behind must not matter: the same iterations); 3: rounds; 4: steps of the capacities
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, LinearAlgebra, Serialization, Printf, Statistics, Test; const BG = BarrierGPU
largest(a, b) = maximum(abs, a .- b)
function main(a)
    o = Dict(split(z, "="; limit=2) for z in a[3:end]); all(in(("parts", "stage", "steps", "window")), keys(o)) || error("options"); opt(k, v) = parse(Int, get(o, k, string(v))); d, s = deserialize(a[1]), deserialize(a[2]); set = merge(s.set, (; calm=9, relax=8)); stage = opt("stage", 4); parts = parse.(Int, split(get(o, "parts", "2,4"), ",")); nw = opt("window", 0)
    W = BG.Widths(s.state.sig, s.law.q, s.law.rho); wall = BG.walls(s.law.w, W.D, 0.25); state = merge(s.state, (; force=BG.rewalled(get(s.law, :wall, s.law.w), wall, s.state.kap, s.state.force))); nk = length(s.caps); wide(f, g) = W.D .* (f .- g)
    function build(d, state, shares; link=nothing, n=1, more...)
        P = BG.Problem(d; link, room=4.0 / n, window=nw == 0 ? nothing : (; stores=nw, hours=72, least=1.0, most=4), more...); BG.fits(P, BG.needs_steps(P, d.steps; correctors=4)); return BG.LongSteps(BG.Solver(P), d, state; set, w=wall, W, digits=1.0, lag=2, correctors=4, most=200, short=true, short_most=80, short_even=0.3, short_guard=0.25, short_early=0.02, patience=0, shorten=10, rough=0.02, shares)
    end
    shares() = BG.holding(4, 1, state.step, nk; slope=true, w=s.law.w); one_(; more...) = BG.Years([d], [state], set.seed; build=(a...; k...) -> build(a...; k..., more...), shares=[shares()]); several(n) = BG.split_year(d, state, set.seed; build=(a...; k...) -> build(a...; k..., n), shares=shares(), devices=0:n-1)
    all_(f, Z) = BG.is_split(Z) ? BG.in_step(K -> f(K.L), Z)[1] : f(BG.lead(Z)); free_!(Z) = (BG.on_cards(K -> (BG.free!(K.L); K.L = nothing), Z.cards); GC.gc(); BG.on_cards(_ -> CUDA.reclaim(), Z.cards))
    path = [clamp.(state.kap .* (1 .+ 0.01i .* sin.(i .+ (1:nk))), max.(d.steps.lo, 0.1), d.steps.hi) for i in 1:3]
    "a solve of the first round after the centre: its answer, iterations, and pieces of the preconditioner"
    function solve_(L)
        BG.to_centre!(L; quiet=0); C = L.R; S = C.S; C.round += 1; P = S.P; K = BG.Keys(C.seed, C.round, P.dims.from); BG.refresh!(C); BG.shift!(C, K); BG.auxiliaries!(C, K); BG.setup!(S, C.w); q = BG.solve!(S, BG.inputs(C, K)); t = CUDA.@elapsed BG.solve!(S, BG.inputs(C, K))
        return (; q.its, q.why, q.more, q.again, q.gains, seconds=t, f=BG.to_cpu(P, S.v.f), Z=BG.whole(P, S.Z), windows=get(S.notes, :window_seen, (; firsts=Int[])).firsts, linked=length(get(S.notes, :linked, ())), stiff=S.notes[:stiff], coarse=S.notes[:coarse], x=BG.to_cpu(P, C.x))
    end
    "of the last set-up, for the whole year: numbers per step that say what was made and how, and how far the extra column is from the neighbour's; the windows in use"
    function made(S)
        P = S.P; (; T, Ta, from) = P.dims; caps = CuArray(reshape(Float64.(S.notes[:caps]), 1, :)); far = 0.0; A = map((; S.own, S.own2, S.lam, S.Z, caps)) do X
            E = BG.told(P, BG.whole(P, X)); size(X, 2) > T && (y = Array(X[:, end:end]); far = max(far, min(largest(y, E[:, mod1(from + T + 1, Ta)]), largest(y, E[:, mod1(from, Ta)])) / maximum(abs, E))); E; end
        return (; A, far=BG.agreed(max, P, far), windows=length(get(S.notes, :window, ())), linked=length(get(S.notes, :linked, ())), stiff=S.notes[:stiff], capped=S.notes[:capped], coarse=S.notes[:coarse])
    end
    function run_(Z)
        ways_() = [all_(L -> (q = BG.jump!(L, c); p = BG.centre_sums(L)[1]; (; q..., own=copy(L.C.its), p, made=made(L.C.S))), Z) for c in path]
        out = Dict{Symbol,Any}(); L = BG.lead(Z); stage >= 2 && (out[:first] = ways_(); all_(L -> (P = L.R.S.P; BG.at_centre!(L, state.kap, (; x=BG.to_here(P, state.x), u=BG.limits_here(P, state.u), p=BG.limits_here(P, state.p))); nothing), Z))
        out[:solve] = all_(solve_, Z); stage >= 2 && (out[:ways] = ways_())
        stage >= 3 && (out[:rounds] = all_(Z) do L; BG.to_centre!(L; round=1000); [(p = BG.price_round!(L)[1]; R = L.R; (; ok=R.last.ok, margin=R.last.logw + R.last.kink + R.last.fix + BG.test_exp(BG.Keys(R.seed, R.round, 0)), R.last.logw, R.last.fix, R.last.outside, R.solved.its, R.solved.why, p)) for _ in 1:40]; end)
        stage >= 4 && (out[:steps] = map(1:opt("steps", 5)) do i; BG.capacity_step!(Z; whole=i == 2, check=i == 2 ? 20 : 0, cost=d.steps.cost); I = BG.together(Z); (; I.its, I.ok, I.income, I.steps, I.drag, I.cost, ran=I.share.ran, force=copy(L.force), kap=copy(L.kap), side=Z.years[1].side, I.seconds); end; out[:state] = BG.state(Z)[1])
        out[:taken] = BG.on_cards(K -> (K.free - CUDA.free_memory()) / 1e9, Z.cards); free_!(Z); return out
    end
    again_(A) = stage < 2 || (println("  ways again after a round's solve, iterations as before: ", join((p.own == q.own for (p, q) in zip(A[:first], A[:ways])), " ")); @test all(p.own == q.own for (p, q) in zip(A[:first], A[:ways])))
    near(a, b) = abs(a - b) <= max(1, 0.03 * max(a, b)); u = nothing
    function compare(name, A, B; same=false)      # same: the same order of the elimination. With another one round-off decides some rounds differently, so only then decisions and iterations of the rounds are tested
        x, y = A[:solve], B[:solve]; @printf("%s\n  solve: iterations %d and %d (%s, %s), further starts %d %d; answers apart by %.1e at most of %.1e, start states by %.1e, weights of the coarse space by %.1e; %.3f and %.3f s; windows from %s and %s, of these %d over several cards; stiff steps %d %d, coarse energies %s %s\n", name, x.its, y.its, x.why, y.why, x.again, y.again, largest(x.f, y.f), maximum(abs, x.f), largest(x.x, y.x), largest(x.Z, y.Z), x.seconds, y.seconds, x.windows, y.windows, y.linked, x.stiff, y.stiff, x.coarse, y.coarse); m = min(length(x.gains), length(y.gains), 10); @printf("  first gains apart, relative: %s\n", join((@sprintf("%.0e", abs(x.gains[i] / y.gains[i] - 1)) for i in 1:m), " "))
        @test near(x.its, y.its); @test x.windows == y.windows; @test largest(x.Z, y.Z) < 1e-6
        stage >= 2 && for k in (:first, :ways), (i, (p, q)) in enumerate(zip(A[k], B[k])); e = u .* (p.p .- q.p); a, b = p.made, q.made; @printf("  the last set-up of the way below: windows in use %d %d, over several cards %d %d; stiff steps %d %d; capped %s %s; energies of the coarse space %s %s; extra columns off by %.0e; apart, relative: %s\n", a.windows, b.windows, a.linked, b.linked, a.stiff, b.stiff, values(a.capped), values(b.capped), a.coarse, b.coarse, b.far, join((@sprintf("%s %.0e", n, largest(a.A[n], b.A[n]) / max(maximum(abs, a.A[n]), 1e-300)) for n in keys(a.A)), ", ")); @test a.windows == b.windows && b.linked == 0 && a.stiff == b.stiff; @printf("  way %d%s: %d and %d steps, iterations %s and %s; forces apart by %.1e widths at most\n", i, k == :first ? ", before any solve of a round" : "", p.steps, q.steps, join(p.own, " "), join(q.own, " "), maximum(abs, e)); @test p.steps == q.steps; @test length(p.own) == length(q.own) && all(near.(p.own, q.own)); @test maximum(abs, e) < 1e-4; end
        again_(B); if stage >= 3
            R = collect(enumerate(zip(A[:rounds], B[:rounds]))); for (i, (p, q)) in R; (i <= 5 || p.ok != q.ok) && @printf("  round %2d: taken %d %d, by %.2g %.2g; iterations %d %d, outside %d %d, log ratio %.8g %.8g, residual %.1e %.1e; price sums apart by %.1e widths at most\n", i, p.ok, q.ok, p.margin, q.margin, p.its, q.its, p.outside, q.outside, p.logw, q.logw, p.fix, q.fix, maximum(abs, u .* (p.p .- q.p))); end
            @printf("  %d rounds: the same decision in %d, the same iterations in %d; what decides apart by %.1e (root mean square), %.1e at most\n", length(R), count(x -> x[2][1].ok == x[2][2].ok, R), count(x -> x[2][1].its == x[2][2].its, R), sqrt(mean(abs2(p.margin - q.margin) for (_, (p, q)) in R)), maximum(abs(p.margin - q.margin) for (_, (p, q)) in R)); same && @test all(p.ok == q.ok && near(p.its, q.its) for (i, (p, q)) in R if i <= 5)
        end
        stage >= 4 && for (i, (p, q)) in enumerate(zip(A[:steps], B[:steps])); @printf("  capacity step %d: rounds %s, way of %d and %d steps, %d and %d iterations, accepted %d %d; forces apart by %.1e widths (root mean square), %.1e at most, capacities by %.1e; %.2f + %.2f and %.2f + %.2f s\n", i, p.ran, p.steps, q.steps, p.drag, q.drag, count(p.ok), count(q.ok), sqrt(mean(abs2, wide(p.force, q.force))), maximum(abs, wide(p.force, q.force)), maximum(abs, p.kap ./ q.kap .- 1), p.seconds..., q.seconds...); p.side === nothing || @printf("    side check: accepted %d and %d of 20\n", p.side.ok, q.side.ok); @test p.ran == q.ran; p.ran && @printf("    iterations of the rounds %s and %s, decisions %s and %s; iterations the same in %d of %d, decisions in %d; income by week apart by %.1e (rounds), %.1e (centre) of its largest\n", join(p.its, " "), join(q.its, " "), join(Int.(p.ok)), join(Int.(q.ok)), count(p.its .== q.its), length(p.its), count(p.ok .== q.ok), (largest(getfield(p.income, k), getfield(q.income, k)) / maximum(abs, getfield(p.income, k)) for k in (:rounds, :centre))...); end
        @printf("  GB taken from the cards: %s; %s\n", join(round.(A[:taken]; digits=2), " "), join(round.(B[:taken]; digits=2), " ")); flush(stdout)
    end
    L = nothing; Z = one_(); u = BG.pulls(BG.lead(Z), state.kap); ref = run_(Z); @testset "split year" begin
        again_(ref)
        for n in parts; again = run_(one_(; rounds=BG.ring_rounds(d.dims.T; parts=n))); compare("one card, the other order of the elimination for $n stretches", ref, again); B = run_(several(n)); compare("$n cards, against one", ref, B); compare("$n cards, against one with the same order", again, B; same=true); end
    end
end
main(ARGS)
