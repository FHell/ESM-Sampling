# One more block of the preconditioner for hours in which every change of the sum of the stores is dear (theory/36 par. 36.11): many stores together over a window of consecutive steps, solved exactly and added to the answers of the blocks. Off by default (`window` of `Problem`). It changes the iterations, not the answer.
"what the block keeps between rounds: its chain over the steps of the window, the couplings K and row sums g for its set-up, the stores (positions) and the first step"
struct Window{R,W}; ring::R; work::W; stores::CuVector{Int32}; first::Base.RefValue{Int}; bad::Base.RefValue{Int}; end
function Window(S::Solver, n, hours)
    a = ring_rounds(hours); R = Ring{Float64,Float64}(n, 1, 0, hours, (; gone=a.gone, keep=a.keep, rest=a.rest), (F, d...) -> CuArray{F}(undef, d...); library=true)      # double, not the difference form: the ties to the steps outside make large row sums, which that one cannot hold in single precision
    return Window(R, RingWork(R, S.mk.room), CUDA.zeros(Int32, n), Ref(0), Ref(0))
end
"GB of it"
window_gb(n, hours) = 3 * 8 * n^2 * hours / 1e9
"""
The window and its stores from the energies own2 of the stores alone (stores x steps): the rise of a store is the logarithm of its energy over its own median of the year; the `hours` consecutive steps (the year is a ring) with the largest mean rise, and the next such window that shares no step with it; the n stores with the largest mean rise in the first.
No kind of store is named. Returns the first step, both rises, the stores.
"""
function window_choice(own2::Matrix, n, hours)
    ns, T = size(own2); E = permutedims(own2); up = similar(E); Threads.@threads for q in 1:ns; e = log.(max.(view(E, :, q), floatmin())); up[:, q] .= e .- median(e); end
    m = vec(mean(up; dims=2)); c = cumsum([0.0; m; m]); mean_(i) = (c[i+hours] - c[i]) / hours; v = mean_.(1:T); a = argmax(v); far(i) = (d = abs(i - a); min(d, T - d) >= hours); next_ = maximum(v[i] for i in 1:T if far(i)); I = mod1.(a:a+hours-1, T)
    rise = vec(mean(view(up, I, :); dims=1)); return (; first=a, rise=v[a], next=next_, stores=sort(partialsortperm(rise, 1:n; rev=true)))
end
function window_couplings!(K, g, V, own, J, steps, o)      # K_s = F of the step s for all but the last; the window's first and last step carry the F that ties them to the steps outside in g
    x = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; m = Int(blockIdx().y); n = size(V, 1); x <= n * n || return; s = o + m - 1; j = (x - 1) ÷ n + 1; i = x - (j - 1) * n; w = size(K, 4)      # s: 0 the step before the window
    @inbounds begin; t = Int(steps[s+1]); q = Int(J[i]); f = V[i, j, m]; i == j && (f += own[q, t]); s == 0 || (K[i, j, 1, s] = s == w ? 0.0 : f); s == 0 && (g[i, j, 1, 1] = f); s == w && (g[i, j, 1, w] = f); end; return
end
function window_limits!(g, lam, J, steps); x = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * NL; s = Int(blockIdx().y); n = size(g, 1); w = size(g, 4); x <= n * n || return; j = (x - 1) ÷ n + 1; i = x - (j - 1) * n; @inbounds begin; (s == 1 || s == w) || (g[i, j, 1, s] = 0.0); i == j && (g[i, j, 1, s] += lam[J[i], steps[s+1]]); end; return; end
"the block for the round's energies, or none, where no window rises `least` times as much as the next; after the blocks' energies, before the factors of the steps are given up. notes: window (the block or nothing), window_seen (what was found)"
function window!(S::Solver)
    o = S.P.opts.window; S.notes[:window] = nothing; o === nothing && return S; T = S.P.dims.T; n = o.stores; h = o.hours; z = window_choice(Array(S.own2), n, h); built = z.rise >= o.least * z.next; S.notes[:window_seen] = (; z..., built); built || return S
    B = get!(() -> Window(S, n, h), S.notes, :window_kept); window_factor!(S, B, z); S.notes[:window] = B; return S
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
"y <- y + the window's answer to b"
window_answer!(S::Solver, y, b) = (B = get(S.notes, :window, nothing); B === nothing || window_answer!(B, y, b); nothing)
function window_answer!(B::Window, y, b); R = B.ring; g = (grid(R.b), R.T); @cuda threads=NL blocks=g window_take!(R.V, b, B.stores, B.first[]); @cuda threads=NL blocks=g window_give!(y, solve!(R), B.stores, B.first[]); return; end
