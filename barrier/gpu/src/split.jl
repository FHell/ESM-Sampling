# One weather year split over several cards of a node (theory/38 §38.3 a; X78; docs/gpu_sampler.md, "One year split over several cards"). Stretch k of the year is on card k, with a solver, a search and a chain of its own; a task per card runs the code of one card on it, and the tasks go in step: they meet in the functions of
# this file, which do nothing where the year is whole (`host.link` of the problem is nothing). Every decision is made from numbers that all cards have, so it is the same on all of them.
# Steps: dims.T those of the stretch, dims.Ta those of the year, dims.from those before the stretch. Arrays that are read across a step have dims.Th = T + 1 columns, the last one the neighbours': of levels the first step of the next stretch (`next_level!`), of what a step gives to its two levels the last step of the stretch
# before (`last_step!`). `after(T)` and `before(1)` are that column in the kernels, as they are the other end of the ring for a whole year.
# Everything crosses through main memory: small numbers, and the cards belong to one process.

"what the tasks share: n of them; box: what each has brought to the present meeting; came, turn: those that are there, meetings held; broken: one of them has failed, so nobody waits for it; dead: for good; back, turns: the same two for `recover!`; T: steps of the year"
struct Team; n::Int; T::Int; box::Vector{Any}; came::Threads.Atomic{Int}; turn::Threads.Atomic{Int}; broken::Threads.Atomic{Bool}; dead::Threads.Atomic{Bool}; back::Threads.Atomic{Int}; turns::Threads.Atomic{Int}; end
Team(n, T) = 2 <= n <= T ÷ 2 ? Team(n, T, Any[nothing for _ in 1:n], Threads.Atomic{Int}(0), Threads.Atomic{Int}(0), Threads.Atomic{Bool}(false), Threads.Atomic{Bool}(false), Threads.Atomic{Int}(0), Threads.Atomic{Int}(0)) : error("a year of $T steps in $n stretches")
"the place of a stretch in the team; buffers: main memory for what it brings, by use and type"
struct Link; team::Team; k::Int; buffers::Dict{Any,Any}; end
Link(team::Team, k) = Link(team, k, Dict{Any,Any}())
"thrown where another card has failed"
struct Broken <: Exception; end
Base.showerror(io::IO, ::Broken) = print(io, "another card of the split year has failed")
start_of(t::Team, k) = (t.T * (k - 1)) ÷ t.n                # steps before stretch k: the cuts of `ring_rounds(T; parts=n)`
steps_in(t::Team, k) = start_of(t, k) + 1:start_of(t, k + 1)
"the columns of the stretch in an array of the year; wide: with the next stretch's first one"
columns(K::Link, wide=false) = (r = steps_in(K.team, K.k); mod1.(first(r):last(r)+wide, K.team.T))
sizes_of(::Nothing, T) = (; T, Th=T, Ta=T, from=0)
sizes_of(K::Link, T) = (r = steps_in(K.team, K.k); T == K.team.T || error("another year"); (; T=length(r), Th=length(r) + 1, Ta=T, from=first(r) - 1))
"whether this card speaks for the year (prints, writes)"
first_card(P) = P.host.link === nothing || P.host.link.k == 1

# ---- meetings
"looks at a meeting before a waiting task lets others use its thread, a few milliseconds"
const PATIENCE = 100_000
"""
Waits until all are here; an error where one of them has failed. It keeps its thread meanwhile where there are two threads per card (a thread left for whoever waits for a card): with `yield` at every look three tasks and more made a solve at 40 nodes ten times as long (four on one card: 5.5 s for 0.55), two did not.
"""
function meet!(K::Link)
    t = K.team; t.broken[] && throw(Broken()); turn = t.turn[]
    if Threads.atomic_add!(t.came, 1) == t.n - 1; t.came[] = 0; t.turn[] = turn + 1
    else; own = Threads.nthreads() >= 2t.n; i = 0; while t.turn[] == turn; t.broken[] && throw(Broken()); i += 1; own && i % PATIENCE != 0 ? (ccall(:jl_cpu_pause, Cvoid, ()); GC.safepoint()) : yield(); end; end; return
end
"f(what all have brought), here x; nobody goes on before all have read"
function among(f, K::Link, x); K.team.box[K.k] = x; meet!(K); y = f(K.team.box); meet!(K); return y; end
"a task that fails tells the others; `on_cards` then has its error"
function guarded(f, K::Link); try; return f(); catch; K.team.dead[] = true; K.team.broken[] = true; rethrow(); end; end
guarded(f, ::Nothing) = f()
"After an error that is caught on every card (`short_way!`): the one that failed first breaks the meeting, the others land in the same place with `Broken`; here they wait for each other and start afresh. Returns the first reason that is not `other`"
recover!(::Nothing, why, other) = why
function recover!(K::Link, why, other)
    t = K.team; t.broken[] = true; turn = t.turns[]; t.box[K.k] = why; dead() = t.dead[] && throw(Broken())
    if Threads.atomic_add!(t.back, 1) == t.n - 1; dead(); t.back[] = 0; t.came[] = 0; t.broken[] = false; t.turns[] = turn + 1; else; while t.turns[] == turn; dead(); yield(); end; end
    return among(b -> something(findfirst(!=(other), b), 0) |> i -> i == 0 ? other : b[i], K, why)
end
"n numbers of main memory for what a card brings, kept under the name"
function buffer(K::Link, name, ::Type{F}, n) where F; b = get!(() -> Vector{F}(undef, n), K.buffers, (name, F))::Vector{F}; length(b) < n && resize!(b, n); return b; end

# ---- what the cards tell each other
"f over all cards of the number or array x, always in their order; of an array elementwise"
agreed(f, P, x) = P.host.link === nothing ? x : among(b -> x isa AbstractArray ? reduce((u, v) -> f.(u, v), b) : reduce(f, b), P.host.link, x)
"x of the first card"
told(P, x) = P.host.link === nothing ? x : among(first, P.host.link, x)
"x of the one card that has something"
of_one(K::Link, x) = among(b -> b[findfirst(!isnothing, b)], K, x)
per_column(A) = length(A) ÷ size(A, ndims(A))
"the numbers per step `part` (on the card) of the whole year into `host`"
steps_on_host!(P, host, part) = steps_on_host!(P.host.link, host, part)
steps_on_host!(::Nothing, host, part) = copyto!(host, part)
function steps_on_host!(K::Link, host, part)
    n = length(part); m = per_column(part); own = buffer(K, :steps, eltype(part), n); copyto!(own, 1, part, 1, n)
    among(K, own) do b; for j in 1:K.team.n; copyto!(host, m * start_of(K.team, j) + 1, b[j], 1, m * length(steps_in(K.team, j))); end; end; return host
end
"column Th of the levels A <- the next stretch's first step; o: rows before those of the levels, which are left alone"
next_level!(P, A, o=0) = pass!(P.host.link, A, o, 1, 1)
"column Th of A, numbers of the steps <- the last step of the stretch before"
last_step!(P, A, o=0) = pass!(P.host.link, A, o, size(A, ndims(A)) - 1, -1)
pass!(::Nothing, A, o, column, from) = A
function pass!(K::Link, A, o, column, from)
    m = per_column(A); n = m - o; x = buffer(K, :pass, eltype(A), n); copyto!(x, 1, A, m * (column - 1) + o + 1, n); among(b -> (copyto!(A, length(A) - n + 1, b[mod1(K.k + from, K.team.n)], 1, n); CUDA.synchronize()), K, x); return A
end
"the array X of the stretch (steps last; T or Th columns) for the whole year in main memory, on the first card alone; the others: nothing"
whole(P, X) = whole(P.host.link, X)
whole(::Nothing, X) = Array(X)
function whole(K::Link, X)
    r = steps_in(K.team, K.k); m = per_column(X); own = Array(X); Y = K.k == 1 ? Array{eltype(X)}(undef, size(X)[1:end-1]..., K.team.T) : nothing; Z = among(first, K, Y)
    copyto!(Z, m * (first(r) - 1) + 1, own, 1, m * length(r)); meet!(K); return Y
end

# ---- the chains along the year
"""
The order of the elimination for a stretch of T steps, columns 1 to T + 1: as `ring_rounds`, but the first step and the last column, the first step of the next stretch, stay. What they get stands in their row sums and right sides, and has to be brought together (`tie!`, `close!`); then a ring with one step per card is left, `Knot`.
"""
function stretch_rounds(T)
    gone, keep = Matrix{Int}[], Matrix{Int}[]; ring = collect(1:T+1)
    while length(ring) > 2
        n = length(ring); go = falses(n); for i in 2:n-1; go[i] = !go[i-1]; end; push!(gone, reduce(hcat, [[ring[i], ring[i-1], ring[i+1]] for i in 1:n if go[i]]))
        K = [[ring[i], i > 1 && go[i-1] ? ring[i-1] : 0, i < n && go[i+1] ? ring[i+1] : 0] for i in 1:n if !go[i]]; push!(keep, reduce(hcat, filter(k -> k[2] + k[3] > 0, K))); ring = ring[.!go]
    end
    return (; gone, keep, rest=0)
end
"the ring that is left, on every card: its chain `ring` and, once it is factored for the first time, what that needs (work, couplings and row sums of the single rows)"
mutable struct Knot; link::Link; ring::Any; work::Any; K1::Any; g1::Any; end
"A (.., card) <- column 1 of every card's K; G <- its column 1 of g and the last column of the card before, which is what that one found for this one's first step"
function tie!(N::Knot, A, G, K, g)
    L = N.link; n = L.team.n; m = per_column(K); m == 0 && return; x = buffer(L, :tie, eltype(K), 3m); copyto!(x, 1, K, 1, m); copyto!(x, m + 1, g, 1, m); copyto!(x, 2m + 1, g, m * (size(g, ndims(g)) - 1) + 1, m); a, b = zeros(eltype(K), m, n), zeros(eltype(K), m, n)
    among(L, x) do y; for j in 1:n; p = y[mod1(j - 1, n)]; for i in 1:m; a[i, j] = y[j][i]; b[i, j] = y[j][m+i] + p[2m+i]; end; end; end; copyto!(A, a); copyto!(G, b); return
end
"the right sides of the ring that is left, its solution, and that in the first and the last column of V"
function close!(N::Knot, V)
    L = N.link; n = L.team.n; m = size(V, 1); x = buffer(L, :close, eltype(V), 2m); copyto!(x, 1, V, 1, m); copyto!(x, m + 1, V, m * (size(V, 2) - 1) + 1, m); y = reshape(view(buffer(L, :closed, eltype(V), m * n), 1:m*n), m, n)
    among(b -> (for j in 1:n; p = b[mod1(j - 1, n)]; for i in 1:m; y[i, j] = b[j][i] + p[m+i]; end; end), L, x); copyto!(N.ring.V, 1, buffer(L, :closed, eltype(V), m * n), 1, m * n); W = solve!(N.ring); copyto!(V, 1, W, m * (L.k - 1) + 1, m); copyto!(V, m * (size(V, 2) - 1) + 1, W, m * (mod1(L.k + 1, n) - 1) + 1, m); return
end
