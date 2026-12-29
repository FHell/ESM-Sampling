# How fast the prices arrive after a capacity step (theory/NEXT_EXPERIMENTS.md, X54): no chain; at some capacity states of a run rounds start many times from one centre, and the price sums of every round are kept. arrival_judge.jl reads the files.
#   run.sh 16 scripts/arrival.jl centres FIXED.jls START.jls RUN.jls DIR [steps=300,550,800,1050,1300]
#   run.sh 16 scripts/arrival.jl rounds FIXED.jls START.jls DIR NUMBER NAME [quiet=0] [way=now|corrected] [seeds=8] [rounds=60]      FIXED: prepare_steps.jl's of START, with alpha=, k= for an arm with others
# centres: for every step n of RUN the centre at the capacities of step n - 1, from START's by as many ways as it takes; from it the way to those of step n, as in a run: once as in H86 (correctors=0), once with correctors=4, both to stop of START; and the second to stop 0.2 and 0.1, for the products alone. DIR/centre_<n>.jls: steps, iterations, products, both centres.
# rounds: an arm. DIR/<NAME>_<n>.jls per state: S (capacity, round, seed), cut, hit, ok, its. Every seed is saved when it is done; a call goes on where the last one ended, more seeds are added. The random numbers of an arm, a state and a seed are their own (NUMBER: of the arm).
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, Serialization, Printf, Statistics; const BG = BarrierGPU
save(out, d) = (tmp = out * ".tmp"; serialize(tmp, d); mv(tmp, out; force=true))
function make(d, s; correctors=0)
    P = BG.Problem(d); BG.fits(P, BG.needs_steps(P, d.steps; correctors)); d.blocks == length.(s.blocks) && d.tol == s.set.tol && d.steps.beta == s.beta || error("FIXED was made of another record")
    return BG.LongSteps(BG.Solver(P), d, s.state; s.set, s.law.w, W=BG.Widths(s.state.sig, s.law.q, s.law.rho), correctors)
end
function centres(a, o)
    d, s, run = deserialize.(a[1:3]); dir = a[4]; mkpath(dir); [(z.carrier, z.node, z.hi) for z in run.caps] == [(z.carrier, z.node, z.hi) for z in s.caps] && run.law.w == s.law.w && run.blocks == s.blocks || error("another problem"); L = make(d, s; correctors=4); C = L.C
    for n in parse.(Int, split(get(o, "steps", "300,550,800,1050,1300"), ","))
        out = joinpath(dir, "centre_$n.jls"); isfile(out) && continue; C.correctors = 0; L.stop = s.set.stop; q = BG.jump!(L, run.kap[:, n]); before_ = map(copy, L.centre); c0, c1 = copy(L.kap), run.kap[:, n+1]; @printf("state %d: to the step before it %d steps, halved %d times, products %.3f to %.3f\n", n, q.steps, q.halved, BG.products(L)...); ways = Dict{Symbol,Any}()
        for (name, m, stop) in ((:now, 0, s.set.stop), (:corrected, 4, s.set.stop), (:corrected02, 4, 0.2), (:corrected01, 4, 0.1))
            BG.at_centre!(L, c0, before_); C.correctors = m; L.stop = stop; t = @elapsed (q = BG.jump!(L, c1)); low, high = BG.products(L); ways[name] = (; q..., correctors=m, stop, low, high, seconds=t, centre=stop == s.set.stop ? map(copy, L.centre) : nothing); @printf("   %-12s stop %.1f: %d steps, %d iterations, halved %d, %.2f s; products %.4f to %.4f\n", name, stop, q.steps, q.its, q.halved, t, low, high); flush(stdout)
        end; save(out, (; step=n, kap=c1, ways))
    end
end
function rounds(a, o)
    d, s = deserialize.(a[1:2]); dir = a[3]; arm, name = parse(Int, a[4]), a[5]; num(k, v) = parse(Int, get(o, k, string(v))); quiet, m, N = num("quiet", 0), num("seeds", 8), num("rounds", 60); way = Symbol(get(o, "way", "now")); m < 100 || error("seeds"); L = make(d, s); R = L.R; nk = length(L.kap)
    for f in filter(f -> occursin(r"^centre_\d+\.jls$", f), readdir(dir))
        z = deserialize(joinpath(dir, f)); y = z.ways[way].centre; out = joinpath(dir, "$(name)_$(z.step).jls"); set = (; arm, name, way, quiet, d.alpha, d.k, d.tol, N); q = isfile(out) ? deserialize(out) : (; set, z.step, z.kap, S=zeros(nk, N, 0), cut=zeros(nk, N, 0), hit=zeros(Int32, nk, N, 0), ok=zeros(Bool, N, 0), its=zeros(Int, N, 0), why=fill(:none, N, 0)); q.set == set || error("$out: another arm")
        BG.at_centre!(L, z.kap, y); t = time()
        for j in size(q.S, 3)+1:m
            S, cut, hit, ok, its, why = zeros(nk, N), zeros(nk, N), zeros(Int32, nk, N), zeros(Bool, N), zeros(Int, N), fill(:none, N); BG.to_centre!(L; seed=10^8 * arm + 10^4 * z.step + j, round=0, quiet)
            for i in 1:N; S[:, i], cut[:, i], hit[:, i] = BG.price_round!(L); ok[i], its[i], why[i] = R.last.ok, R.solved.its, R.solved.why; end
            q = merge(q, (; S=cat(q.S, S; dims=3), cut=cat(q.cut, cut; dims=3), hit=cat(q.hit, hit; dims=3), ok=hcat(q.ok, ok), its=hcat(q.its, its), why=hcat(q.why, why))); save(out, q)
        end; @printf("%s, state %d: %d seeds, %.0f s; accepted %.3f, iterations %.1f, solves not finished %d\n", name, z.step, size(q.S, 3), time() - t, mean(q.ok), mean(q.its), count(!=(:none), q.why)); flush(stdout)
    end
end
function main(a); o = Dict(split(z, "="; limit=2) for z in a if occursin("=", z)); a = filter(z -> !occursin("=", z), a); all(in(("steps", "quiet", "way", "seeds", "rounds")), keys(o)) || error("options"); (a[1] == "centres" ? centres : a[1] == "rounds" ? rounds : error("centres or rounds"))(a[2:end], o); end
main(ARGS)
