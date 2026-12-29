# What a chain leaves on disk, in the form of barrier/scripts/stage_c.jl: a record (observables X of every round, tests, the state from which it goes on) and beside it the kept states in Float32. Everything here is made on the CPU by a task of its own from
# copies of the state, one round after the other, so that the card goes on meanwhile; it waits only when more than `depth` rounds are open. Saving: states first, then the record under another name, both forced to the disk, then the name: a record on disk is
# always whole, and the states file holds at least what it counts.
"the sums of a dispatch as the CPU makes them (barrier/src/real.jl: `split_net!`, `extras_`)"
module CpuSums
using LinearAlgebra, SparseArrays, Random, Statistics, Printf
for f in ("order", "line", "core", "pairs", "build", "real"); include(joinpath(@__DIR__, "..", "..", "src", f * ".jl")); end
end

const SLICES = 64                                          # parts of a sum over all coordinates: always the same, whatever the number of threads
"rows of random directions over n coordinates, each divided by `scale`: those of stage_c.jl from the same seed"
directions(seed, scale) = (rng = Xoshiro(seed); n = length(scale); V = zeros(20, n); for q in 1:20; V[q, :] .= randn(rng, n) ./ scale ./ sqrt(n); end; V)
"y <- V x"
function along!(y, V, x)
    n = length(x); S = zeros(size(V, 1), SLICES); Threads.@threads for c in 1:SLICES; s = zeros(size(V, 1)); @inbounds for j in (n*(c-1))÷SLICES+1:(n*c)÷SLICES; z = x[j]; @simd for q in eachindex(s); s[q] += V[q, j] * z; end; end; S[:, c] .= s; end; return sum!(y, S)
end
"what the observables are made of (scripts/prepare.jl). place: (row, step) of the GPU's state -> coordinate of the polytope"
struct Observables{N}
    d::N; place::Matrix{Int32}; along::Vector{Matrix{Float64}}; x::Vector{Float64}; y::Vector{Float64}
end
function Observables(P::Problem, d)
    place = Int32.(to_here(P, d.place)); n = length(place); V = [directions(77, d.scale)]; isempty(d.spread) || push!(V, directions(78, d.spread)); return Observables(d, place, V, zeros(n), zeros(length(d.q0)))
end
"out <- the observables of the state X (its coordinates stay in O.x)"
function observe!(out, O::Observables, X)
    (; d, x, y) = O; c = d.cost; @inbounds for i in eachindex(X); x[O.place[i]] = X[i]; end; no = length(d.f0); mul!(view(out, 1:no), d.F', x); @views out[1:no] .+= d.f0; along!(view(out, no+1:no+20), O.along[1], x)
    mul!(y, d.Q, x); y .+= d.q0; b(k) = view(y, d.block[k]); CpuSums.split_net!(b(:charge), b(:release), b(:dump), c.etain, c.etaout, c.node, c.N)
    e = CpuSums.extras_(b(:charge), b(:release), b(:shed), b(:dump), b(:unit), c.smc, c.etain, c.etaout, c.kind, c.mc, c.dt, c.c_shed, c.c_dump, c.cren, NaN); m = no + 20 + length(e); out[no+21:m] .= e
    length(O.along) == 2 && (along!(view(out, m+1:m+20), O.along[2], x); m += 20); m + size(d.push, 2) == length(out) || error("rows of the record"); mul!(view(out, m+1:length(out)), d.push', x); return out
end

"a round on its way to the disk. save: with u and z, the state to go on from"
mutable struct Frame; x::Matrix{Float64}; count::Vector{Int32}; done::Int; round::Int; kept::Int; save::Bool; q::NamedTuple; end
"""
The record of a chain. old: the record it goes on from (its other fields stay as they are). Per round, from the first of the chain: X (column i + 1: after round i), tests, unseen, share, its, fix, time (set-up, 0, solve, test and move), and what only the GPU has: gpu.fails (solves given up before the GPU's first round), again, more
(further starts, repair steps), why (:none: the solve finished), least, slow (smallest Ritz value of the solve, how many below 0.1: `ritz`; NaN and -1: not noted), wall (seconds from round to round; NaN: made on the CPU).
"""
mutable struct Record{P}
    P::P; O::Observables; old::NamedTuple; out::String; states::IOStream; done::Int; first::Int; kept0::Int; gpu::NamedTuple      # first: rounds made before the GPU's first
    X::Matrix{Float64}; tests::Vector{NTuple{3,Int}}; unseen::Vector{Int}; share::Matrix{Float32}; its::Vector{Int32}; fix::Vector{Float32}; time::Matrix{Float32}; again::Vector{Int}; more::Vector{Int}; why::Vector{Symbol}; wall::Vector{Float32}; least::Vector{Float32}; slow::Vector{Int}
    kinds::Vector{Vector{Int}}; tm::Vector{Float64}; tpass::Vector{Float64}; u::Matrix{Float64}; z::Matrix{Float64}; saved::Threads.Atomic{Int}      # saved: rounds in the last record on disk; -1: u and z are on their way
    line::Vector{Float32}; busy::Float64
end
sharekinds(d) = d.thin === nothing ? String[] : unique(d.kinds[d.thin.order])
"out: file of the record; states: that of the kept states, open for appending (it stays open: opening and closing it for every state takes about a second each on the parallel file system)"
function Record(P::Problem, d, old, n, out, states; gpu)
    O = Observables(P, d.observables); g = old.gauss; c = g.cg; p = get(g, :gpu, nothing); m = old.passes; wide(v, x) = (w = fill(x, n); w[1:m] .= v; w); (; T, mx, ns) = P.dims; X = zeros(size(old.X, 1), n + 1); X[:, 1:m+1] .= old.X; sk = sharekinds(d); sk == g.sharekind || error("kinds of the level limits")
    share = zeros(Float32, length(sk), n); share[:, 1:m] .= g.share; tm = zeros(Float32, 4, n); tm[:, 1:m] .= c.time; kinds = Vector{Int}[findall(==(k), d.kinds[P.host.stores]) for k in sk]; same(f, x) = wide(p === nothing ? fill(x, m) : get(p, f, fill(x, m)), x)
    return Record(P, O, old, out, states, m, p === nothing ? m : p.first, old.kept, gpu, X, resize!(copy(g.tests), n), wide(g.unseen, 0), share, wide(c.its, Int32(0)), wide(c.fix, 0f0), tm, same(:again, 0), same(:more, 0), same(:why, :none), same(:wall, NaN32), same(:least, NaN32), same(:slow, -1), kinds, copy(old.tm), copy(old.tpass),
        zeros(mx + 2ns, T), zeros(mx + 2ns, T), Threads.Atomic{Int}(m), zeros(Float32, length(O.x)), 0.0)
end
keptstates(R, i) = max(0, (i - R.old.burn) ÷ R.old.keep)     # states after rounds burn + keep, burn + 2keep, ...
sync_file(io) = (flush(io); ccall(:fsync, Cint, (Cint,), fd(io)) == 0 || error("fsync"))
"the record as it stands, x: the state of its last round (GPU's order)"
function write_record(R::Record, f::Frame)
    i = R.done; P = R.P; o = R.old; g = o.gauss; c = g.cg; bad = R.why[1:i]; k = 1:i
    cg = merge(c, (; tiny=true, anew=5, soft=true, sums=true, zsums=true, forces=true, split=true, few=get(c, :few, 16), its=R.its[k], fix=R.fix[k], time=R.time[:, k], fails=R.gpu.fails + count(!=(:none), bad), levels=true, again=sum(R.again[k]), falls=Dict(q => count(==(q), bad) for q in (:most, :lost, :off, :number))))
    gauss = merge(g, (; z=limits_back(P, R.z), tests=R.tests[k], unseen=R.unseen[k], lam=zeros(Float32, size(g.lam, 1), i), share=R.share[:, k], cg, gpu=(; R.first, R.gpu..., again=R.again[k], more=R.more[k], why=bad, wall=R.wall[k], least=R.least[k], slow=R.slow[k])))
    r = merge(o, (; X=R.X[:, 1:i+1], x=to_cpu(P, f.x), u=limits_back(P, R.u), f.round, tm=copy(R.tm), tpass=copy(R.tpass), passes=i, threads=Threads.nthreads(), rss=Sys.maxrss() / 2^30, kept=R.kept0 + f.kept, gauss))
    sync_file(R.states); tmp = R.out * ".tmp"; open(io -> (serialize(io, r); sync_file(io)), tmp, "w"); mv(tmp, R.out; force=true); return
end
"one round into the record"
function enter!(R::Record, f::Frame, say)
    t0 = time_ns(); i = R.done += 1; i == f.done || error("rounds out of order"); (; test, solved, sec, wall, first_) = f.q; observe!(view(R.X, :, i + 1), R.O, f.x); T = R.P.dims.T
    R.tests[i] = (test.ok, test.outside, test.walls); R.unseen[i] = test.unseen; for (j, s) in enumerate(R.kinds); R.share[j, i] = sum(@view f.count[s]) / (2T * length(s)); end; R.its[i] = solved.its; R.fix[i] = test.fix; R.time[:, i] .= (sec.setup, 0, sec.solve, sec.rest)
    R.again[i] = solved.again; R.more[i] = solved.more; R.why[i] = solved.why; R.wall[i] = wall; (R.least[i], R.slow[i]) = ritz(solved.numbers); first_ || (push!(R.tpass, wall); R.tm .+= (sec.start, sec.setup, sec.solve + sec.rest, 0.0, sec.copy, sec.solve))
    if i > R.old.burn && (i - R.old.burn) % R.old.keep == 0; R.line .= R.O.x; write(R.states, R.line); flush(R.states); end
    say(R, i); if f.save; write_record(R, f); R.saved[] = i; end; R.busy += 1e-9 * (time_ns() - t0); return
end
"The task that writes, and its two queues: empty frames, and rounds to be written. If it fails, so does the next use of a queue."
function writer(R::Record, depth, say)
    (; T, nx, ns) = R.P.dims; empty_ = Channel{Frame}(depth); full = Channel{Frame}(depth); foreach(_ -> Base.put!(empty_, Frame(CUDA.pin(zeros(nx + ns, T)), zeros(Int32, ns), 0, 0, 0, false, (;))), 1:depth); CUDA.pin(R.u); CUDA.pin(R.z)
    task = Threads.@spawn for f in full; enter!(R, f, say); Base.put!(empty_, f); end; bind(empty_, task); bind(full, task); return (; task, empty=empty_, full)
end
"the state of the chain on its way to the disk; save: with all it needs to go on (only when the last one is written)"
function send!(W, R::Record, C::Chain, q, save)
    f = Base.take!(W.empty); t0 = time_ns(); copyto!(f.x, C.x); copyto!(f.count, C.count); f.save = save; if save; R.saved[] = -1; copyto!(R.u, C.u); copyto!(R.z, C.z); end; CUDA.synchronize()
    f.done, f.round, f.kept = q.done, C.round, C.kept; f.q = (; q..., sec=(; q.sec..., copy=1e-9 * (time_ns() - t0))); Base.put!(W.full, f); return
end
