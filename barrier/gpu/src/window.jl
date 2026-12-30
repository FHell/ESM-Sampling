# More blocks of the preconditioner for hours in which every change of the sum of the stores is dear (theory/36 par. 36.11): for each such window of consecutive steps many stores together, solved exactly and added to the answers of the blocks. Off by default (`window` of `Problem`). It changes the iterations, not the answer.
"what the block keeps between rounds: its chain over the steps of the window, the couplings K and row sums g for its set-up, the stores (positions) and the first step"
struct Window{R,W}; ring::R; work::W; stores::CuVector{Int32}; first::Base.RefValue{Int}; bad::Base.RefValue{Int}; end
function Window(S::Solver, n, hours)
    a = ring_rounds(hours); R = Ring{Float64,Float64}(n, 1, 0, hours, (; gone=a.gone, keep=a.keep, rest=a.rest), (F, d...) -> CuArray{F}(undef, d...); library=true)      # double, not the difference form: the ties to the steps outside make large row sums, which that one cannot hold in single precision
    return Window(R, RingWork(R, S.mk.room), CUDA.zeros(Int32, n), Ref(0), Ref(0))
end
"GB of it"
window_gb(n, hours) = 3 * 8 * n^2 * hours / 1e9
"""
The windows and their stores from the energies own2 of the stores alone (stores x steps): the rise of a store is the logarithm of its energy over its own median of the year; the `hours` consecutive steps (the year is a ring) with the largest mean rise, then the best ones that share no step with those before,
while the rise is at least `least`, at most `most` of them; the n stores with the largest mean rise in each. No kind of store is named. S couples neighbouring steps only, so windows apart from each other do not disturb each other (theory/36 par. 36.11).
Returns the list (first step, rise, stores), and the rise of the best window that was left out (-Inf: none is left).
"""
function window_choice(own2::Matrix, n, hours, least, most)
    ns, T = size(own2); E = permutedims(own2); up = similar(E); Threads.@threads for q in 1:ns; e = log.(max.(view(E, :, q), floatmin())); up[:, q] .= e .- median(e); end
    m = vec(mean(up; dims=2)); c = cumsum([0.0; m; m]); v = [(c[i+hours] - c[i]) / hours for i in 1:T]; found = NamedTuple{(:first, :rise, :stores),Tuple{Int,Float64,Vector{Int}}}[]
    while true
        a = argmax(v); (v[a] >= least && length(found) < most) || return found, v[a]; rise = vec(mean(view(up, mod1.(a:a+hours-1, T), :); dims=1)); push!(found, (; first=a, rise=v[a], stores=sort(partialsortperm(rise, 1:n; rev=true)))); v[mod1.(a-hours+1:a+hours-1, T)] .= -Inf
    end
end
function window_couplings!(K, g, V, own, J, steps, o)      # K_s = F of the step s for all but the last; the window's first and last step carry the F that ties them to the steps outside in g
    x = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; m = Int(blockIdx().y); n = size(V, 1); x <= n * n || return; s = o + m - 1; j = (x - 1) ÷ n + 1; i = x - (j - 1) * n; w = size(K, 4)      # s: 0 the step before the window
    @inbounds begin; t = Int(steps[s+1]); q = Int(J[i]); f = V[i, j, m]; i == j && (f += own[q, t]); s == 0 || (K[i, j, 1, s] = s == w ? 0.0 : f); s == 0 && (g[i, j, 1, 1] = f); s == w && (g[i, j, 1, w] = f); end; return
end
function window_limits!(g, lam, J, steps); x = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s = Int(blockIdx().y); n = size(g, 1); w = size(g, 4); x <= n * n || return; j = (x - 1) ÷ n + 1; i = x - (j - 1) * n; @inbounds begin; (s == 1 || s == w) || (g[i, j, 1, s] = 0.0); i == j && (g[i, j, 1, s] += lam[J[i], steps[s+1]]); end; return; end
"the blocks for the round's energies, or none; after the blocks' energies, before the factors of the steps are given up. notes: window (the blocks in use), window_seen (what was found), window_kept (all that were ever made)"
function window!(S::Solver)
    o = S.P.opts.window; S.notes[:window] = Window[]; S.notes[:shorts] = nothing; o === nothing && return S; h = o.hours; shorts!(S, get(o, :given, nothing)); found, next_ = window_choice(Array(S.own2), o.stores, h, o.least, o.most); S.notes[:window_seen] = (; firsts=[z.first for z in found], rises=[z.rise for z in found], next=next_)
    kept_ = get!(() -> Window[], S.notes, :window_kept); for (i, z) in enumerate(found); i > length(kept_) && push!(kept_, Window(S, o.stores, h)); window_factor!(S, kept_[i], z); push!(S.notes[:window], kept_[i]); end; return S
end
function window_factor!(S::Solver, B::Window, z)
    T = S.P.dims.T; h = B.ring.T; n = B.ring.b; copyto!(B.stores, Int32.(z.stores)); B.first[] = z.first; steps = mod1.(z.first-1:z.first+h-1, T); st = CuArray(Int32.(steps)); (; K, g) = B.work
    for J in pieces(S, h + 1, answer_size(S, n) + n^2)
        t = steps[J]; q = Taker(S.mk.room, 0); V = q(Float64, n, n, length(t)); U = answers!(S, t, n, (; who=B.stores, first=CUDA.zeros(Int32, length(t))), nothing; q); for s in eachindex(t); X = view(U, :, :, s); mul!(view(V, :, :, s), X, X'); end; @cuda threads=NL blocks=(grid(n^2), length(t)) window_couplings!(K, g, V, S.own, B.stores, st, J[1] - 1)
    end
    @cuda threads=NL blocks=(grid(n^2), h) window_limits!(g, S.lam, B.stores, st); factor!(B.ring, B.work, S.mk.K1, S.mk.g1); return S
end
function window_take!(V, b, J, a); i = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s = Int(blockIdx().y); @inbounds i <= size(V, 1) && (V[i, s] = b[J[i], mod1(a + s - 1, size(b, 2))]); return; end
function window_give!(y, V, J, a); i = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s = Int(blockIdx().y); @inbounds i <= size(V, 1) && (y[J[i], mod1(a + s - 1, size(y, 2))] += V[i, s]); return; end
"y <- y + the windows' answers to b"
window_answer!(S::Solver, y, b) = (for B in get(S.notes, :window, ()); window_answer!(B, y, b); end; B = get(S.notes, :shorts, nothing); B === nothing || window_answer!(B, y, b); nothing)
function window_answer!(B::Window, y, b); R = B.ring; g = (grid(R.b), R.T); @cuda threads=NL blocks=g window_take!(R.V, b, B.stores, B.first[]); @cuda threads=NL blocks=g window_give!(y, solve!(R), B.stores, B.first[]); return; end

# Many short windows of few stores each, given as a list of (; steps, stores) (theory/36 par. 36.13): one chain with a block per window, all windows made as large as the largest (rows without a store: 1; steps past a window's end: 1, tied to nothing), so that all go together in one solve.
struct Shorts{R,W}; ring::R; work::W; who::CuVector{Int32}; first::CuVector{Int32}; long::CuVector{Int32}; at::NamedTuple; list::Any; end
function Shorts(S::Solver, list)
    T = S.P.dims.T; b = maximum(z -> length(z.stores), list); h = maximum(z -> length(z.steps), list); nb = length(list); who = zeros(Int32, b, nb); used = falses(T)
    for (k, z) in enumerate(list); w = length(z.steps); 2 <= w < T && z.steps == mod1.(z.steps[1]:z.steps[1]+w-1, T) && allunique(z.stores) || error("window $k: steps in a row, two at least, every store once"); any(used[z.steps]) && error("window $k shares a step with another"); used[z.steps] .= true; who[1:length(z.stores), k] .= z.stores; end
    a = ring_rounds(h); R = Ring{Float64,Float64}(b, nb, 0, h, (; gone=a.gone, keep=a.keep, rest=a.rest), (F, d...) -> CuArray{F}(undef, d...); library=true); e = [(k, s, mod1(z.steps[1] + s - 1, T)) for (k, z) in enumerate(list) for s in 0:length(z.steps)]
    return Shorts(R, RingWork(R, S.mk.room), CuArray(vec(who)), CuArray(Int32[z.steps[1] for z in list]), CuArray(Int32[length(z.steps) for z in list]), (; window=CuArray(Int32.(first.(e))), place=CuArray(Int32.(getindex.(e, 2))), step=CuArray(Int32.(last.(e))), steps=last.(e), before=Int32[b * (q[1] - 1) for q in e]), list)
end
function shorts_couplings!(K, g, V, own, who, long, at, o)      # as window_couplings!
    x = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; m = Int(blockIdx().y); n = size(V, 1); x <= n * n || return; j = (x - 1) ÷ n + 1; i = x - (j - 1) * n
    @inbounds begin; k = Int(at.window[o+m]); s = Int(at.place[o+m]); q = Int(who[(k-1)*n+i]); p = Int(who[(k-1)*n+j]); f = q == 0 || p == 0 ? 0.0 : V[i, j, m]; i == j && q > 0 && (f += own[q, at.step[o+m]]); w = Int(long[k]); s == 0 || (K[i, j, k, s] = s == w ? 0.0 : f); s == 0 && (g[i, j, k, 1] = f); s == w && (g[i, j, k, w] = f); end; return
end
function shorts_rows!(K, g, lam, who, first, long)
    x = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; k = Int(blockIdx().y); s = Int(blockIdx().z); n = size(g, 1); x <= n * n || return; j = (x - 1) ÷ n + 1; i = x - (j - 1) * n
    @inbounds begin; w = Int(long[k]); q = Int(who[(k-1)*n+i]); s > w && (K[i, j, k, s] = 0.0); (s == 1 || s == w) || (g[i, j, k, s] = 0.0); i == j && (g[i, j, k, s] += s > w || q == 0 ? 1.0 : lam[q, mod1(first[k] + s - 1, size(lam, 2))]); end; return
end
"the list's blocks for the round's energies; nothing: none. notes: shorts (in use), shorts_kept (their memory, for the same list)"
function shorts!(S::Solver, list)
    list === nothing && return; B = get(S.notes, :shorts_kept, nothing); if B === nothing || B.list != list; B = Shorts(S, list); S.notes[:shorts_kept] = B; end
    n, nb, h = B.ring.b, B.ring.nb, B.ring.T; (; K, g) = B.work; a = B.at; kernels = (; a.window, a.place, a.step)
    for J in pieces(S, length(a.steps), answer_size(S, n) + n^2)
        c = length(J); q = Taker(S.mk.room, 0); V = q(Float64, n, n, c); U = answers!(S, a.steps[J], n, (; B.who, first=CuArray(a.before[J])), nothing; q); m = size(U, 2); X = addresses(U, n * m .* (0:c-1)); square!(n, m, X, X, n, addresses(V, n * n .* (0:c-1)), c); @cuda threads=NL blocks=(grid(n^2), c) shorts_couplings!(K, g, V, S.own, B.who, B.long, kernels, J[1] - 1)
    end
    @cuda threads=NL blocks=(grid(n^2), nb, h) shorts_rows!(K, g, S.lam, B.who, B.first, B.long); factor!(B.ring, B.work, S.mk.K1, S.mk.g1); S.notes[:shorts] = B; return
end
function shorts_take!(V, b, who, first, long, n); i = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s = Int(blockIdx().y); @inbounds if i <= size(V, 1); k = (i - 1) ÷ n + 1; q = Int(who[i]); V[i, s] = q == 0 || s > long[k] ? 0.0 : b[q, mod1(first[k] + s - 1, size(b, 2))]; end; return; end
function shorts_give!(y, V, who, first, long, n); i = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s = Int(blockIdx().y); @inbounds if i <= size(V, 1); k = (i - 1) ÷ n + 1; q = Int(who[i]); q == 0 || s > long[k] || (y[q, mod1(first[k] + s - 1, size(y, 2))] += V[i, s]); end; return; end
function window_answer!(B::Shorts, y, b); R = B.ring; g = (grid(R.b * R.nb), R.T); @cuda threads=NL blocks=g shorts_take!(R.V, b, B.who, B.first, B.long, R.b); @cuda threads=NL blocks=g shorts_give!(y, solve!(R), B.who, B.first, B.long, R.b); return; end
