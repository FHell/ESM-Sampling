# Runs from two far-apart starts, what they record, and the equilibrium identity (docs/barrier_test.md §4).
include(joinpath(@__DIR__, "..", "..", "device", "scripts", "lagtau.jl"))

"What is recorded every pass, as linear functions of the sampler's coordinates, and the limits whose log distance is recorded."
struct Record
    names::Vector{String}; F::Matrix{Float64}; f0::Vector{Float64}
    tight::Vector{Int}                                    # positions in the sampler's order
    us::Vector{Float64}; cs::Float64                      # u(x*), beta c.x*
end

"cost above the optimum, the system's observables, 50 fixed random functions, up to 4 limits of every kind active at x*."
function Record(sys::System, pl::Plan, ref; nrand=50, perkind=4)
    rng = Xoshiro(77); n = ncoord(pl.P); perm = pl.S.perm
    names = ["cost MEUR"]; rows = [pl.P.c ./ 1e6]; f0 = [-sum(pl.P.c .* ref.xstar) / 1e6]
    for (k, a) in sys.obs; push!(names, k); push!(rows, dense(a, n)); push!(f0, a.c); end
    for q in 1:nrand; push!(names, "random $q"); push!(rows, randn(rng, n) ./ sys.scale ./ sqrt(n)); push!(f0, 0.0); end
    ip = invperm(pl.lperm); tight = Int[]
    for kind in unique(sys.kind)
        act = [a for a in eachindex(sys.kind) if sys.kind[a] == kind && ref.ustar[a] <= 1e-7 * sys.width[a]]
        for a in shuffle(rng, act)[1:min(perkind, length(act))]; push!(names, "log $(kind) $a"); push!(tight, ip[a]); end
    end
    return Record(names, permutedims(reduce(hcat, [r[perm] for r in rows])), f0, tight, ref.ustar[pl.lperm], pl.P.beta * sum(pl.P.c .* ref.xstar))
end

function record!(out, R::Record, C::Chain)
    nf = length(R.f0); @views mul!(out[1:nf], R.F, C.x); @views out[1:nf] .+= R.f0
    for (i, a) in enumerate(R.tight); out[nf+i] = log(C.u[a]); end
    s = 0.0
    @inbounds @simd for a in eachindex(C.u); s += C.pl.b[a] * (1 - R.us[a] / C.u[a]); end
    out[end-1] = dot(C.pl.bc, C.x) - R.cs; out[end] = length(C.x) + s                # both sides of the identity
    return
end

"n passes from x0, a new round every npass passes. shift: one draw per store and round along the shift of its level path. X: (names..., lhs, rhs) x passes."
function run_chain(sys, pl, R, x0; k, npass=1, n, seed=1, ntask=Threads.nthreads(), limit_s=Inf, shift=false)
    C = Chain(pl, x0; k, seed, store=npass > 1, ntask, shifts=shift ? level_shifts(sys) : Vector{Float64}[]); X = zeros(length(R.names) + 2, n)
    step!(C, npass); C.time .= 0; for w in C.work; w.evals = w.draws = w.terms = 0; end       # the first pass compiles
    record!(@view(X[:, 1]), R, C); t0 = time(); done = 1
    for i in 2:n
        step!(C, npass); record!(@view(X[:, i]), R, C); done = i
        time() - t0 > limit_s && break
    end
    cnt = (evals = sum(w.evals for w in C.work) / sum(w.draws for w in C.work), terms = sum(w.terms for w in C.work) / max(done - 1, 1))
    return (; X = X[:, 1:done], time = C.time ./ max(done - 1, 1), cnt, drift = C.drift, kept = C.kept, lost = C.lost, rounds = C.round, C)
end

"What one pass costs: numbers of operations and seconds. Multiply-adds of a round: factorisation, directions; of a pass: limits x evaluations."
function cost_row(pl, r)
    o = op_counts(pl.S)
    return (; n = ncoord(pl.P), m = nlimit(pl.P), height = height(pl.S), nnzL = o.nnzL, factor = o.factor, directions = o.directions + sum(diff(pl.offd)) * mean(diff(pl.Ap)),
            touched = pl.offd[end], terms = r.cnt.terms, evals = r.cnt.evals, s_gamma = r.time[1], s_factor = r.time[2], s_pass = r.time[3])
end

"""
The lag estimate's tau (lagtau.jl: lag differences, variance pooled over both starts): (tau, se, flag, window). Every start is cut into
`blocks` series; the standard error is a jackknife over them which recomputes the pooled variance each time (with a fixed variance the
fluctuation of a block's own variance enters 2K times, although it cancels in the pooled estimate). Window: the first of 25, 50, ... >= 5 tau.
Flags as `lag_flag`: L the sum has not ended, E error above a quarter of tau.
"""
function tau_of(xs; blocks=5)
    X = [x[(i-1)*(length(x)÷blocks)+1:i*(length(x)÷blocks)] for x in xs for i in 1:blocks]; nb = length(X); n = minimum(length, X)
    pool(keep) = lag_var([reshape(reduce(vcat, X[keep]), 1, :)])[1]
    v = pool(1:nb); v > 0 || return (τ=1.0, se=0.0, flag="0", K=0)
    vj = [pool([i for i in 1:nb if i != b]) for b in 1:nb]; Kmax = min(400, (n - 1) ÷ 2)
    Kmax >= 25 || return (τ=NaN, se=NaN, flag="short", K=0)
    D = reduce(hcat, [1 .- lag_rho(x, 0.5, Kmax) for x in X])                 # mean squared differences, lags x blocks
    tot = vec(sum(D; dims=2)); best = nothing
    for K in (25, 50, 100, 200, 400)
        K <= Kmax || break
        ρ(d, w) = 1 - d / (2w); tau(d, w) = 1 + 2sum(ρ(d[k], w) for k in 1:K)
        t = tau(tot ./ nb, v); js = [tau((tot .- @view(D[:, b])) ./ (nb - 1), vj[b]) for b in 1:nb]; jr = [ρ((tot[K] - D[K, b]) / (nb - 1), vj[b]) for b in 1:nb]
        se(j) = sqrt((nb - 1) / nb * sum(abs2, j .- mean(j))); r = ρ(tot[K] / nb, v)
        best = (τ=t, se=se(js), flag=lag_flag((; ρ=r, ρse=se(jr), τ=t, se=se(js))), K)
        K >= 5t && break
    end
    return best
end

"""
All of §4 for one line: X of every start, the first `burn` passes left out. Per observable: tau, its error and flag, mean, sd, the
difference of the starts and of the first and last fifth in standard errors, passes to arrival from each start.
"""
function judge(names, Xs; burn)
    late = [X[:, burn+1:end] for X in Xs]; out = NamedTuple[]
    for (i, nm) in enumerate(names)
        xs = [Y[i, :] for Y in late]; t = tau_of(xs); all_ = reduce(vcat, xs); mu, sd = mean(all_), std(all_)
        se = [sd * sqrt(max(t.τ, 1) / length(x)) for x in xs]
        gap = length(xs) > 1 ? (mean(xs[1]) - mean(xs[2])) / sqrt(se[1]^2 + se[2]^2) : NaN
        st = start_check([reshape(x, 1, :) for x in xs], [sd^2], t.τ, [mu])
        arr = [arrival(X[i, :], mu, sd) for X in Xs]
        push!(out, (; name=nm, t..., mean=mu, sd, gap, fifth=st.fifth, arrive=arr, start=[(X[i, 1] - mu) / sd for X in Xs]))
    end
    return out
end
"first pass from which the mean of the next 10 passes is within one sd of the equilibrium mean"
function arrival(x, mu, sd; w=10)
    for p in 1:length(x)-w+1; abs(mean(@view x[p:p+w-1]) - mu) < sd && return p; end
    return length(x)
end

"The identity (only for b > 0: at b = 0 the density at the limits takes the place of b E 1/u) on late passes: both sides and their difference in standard errors, per start."
function identity(Xs; burn)
    map(Xs) do X
        l, r = X[end-1, burn+1:end], X[end, burn+1:end]; z = l .- r; t = tau_of([z]); se = std(z) * sqrt(max(t.τ, 1) / length(z))
        (lhs=mean(l), rhs=mean(r), se, z=mean(z) / se)
    end
end
