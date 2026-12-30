# Rounds in a share p of the capacity steps (theory/27 §27.12, §27.16, X58): plain numbers per capacity, nothing here knows the card or what a capacity is.
# Every step has the price sums s_c of its centre (`centre_sums`); s is the mean of the rounds. What is expected of their difference is learned as a force on the coordinate in units of the widths, y = u (s - s_c) with u = r g D, g = 1 - exp(-kappa / w) the factor from a price to the force: as a price it grows like 1 / kappa where a
# capacity comes near 0. With z the coordinate in units of the widths, y(z) = mean(y) + b (z - mean(z)), b = (mean(z y) - mean(z) mean(y)) / (mean(z^2) - mean(z)^2 + HELD), the means over the earlier steps with rounds; b = 0 without `slope`. The force is that of the prices s_c + d, d = y(z) / u, in a step with rounds of s_c + d + (s - s_c - d) / q,
# q the probability that this step has rounds: for every q, p and d its mean over the coin is that of s, today's force. That needs a coin and a d that know nothing of this step's rounds: the coin is from (seed, step), d and p change only after the force.
# With `every` = M > 0 (theory/34 par. 34.3, X63) there is no coin: after the first `always` steps rounds in every M-th step, counted from the last one with rounds. Its force is that of s itself; then h = y - y(z), with the means that have it in, is held: in the steps after it d = (y(z) + h) / u. The residual of the next measurement is then the change of y - y(z) between the two, both by the means in use between them;
# the watch is on it, with 1/4 in place of 1, and halves M.
# With `w` (theory/34 par. 34.11, X64) the straight line is in phi = log(1 + kappa / w), w = 1 / (r beta K) of each capacity, in place of z: y levels off where a capacity comes near 0, z runs to minus infinity there. Its slope is Cov(phi, y) / (V + LITTLE (V + mean of V over the capacities)), V the variance of phi so far. "z" below then stands for phi (`abscissa`).
const LEFT_OUT = 10; const ONCE = 20; const LAST = 20; const NEW = 5; const TOO_MANY = 0.01; const HELD = 0.1; const LITTLE = 0.01      # the first steps with rounds are left out of the means once there are so many later ones; the residuals that are watched; the first ones, made with little or nothing learned, that are never judged; the share of the capacities that may be beyond 1; what holds the slope back where z has hardly moved
"p: of the steps after the first `always` from step `from` on; n: steps with rounds so far; early, later: per capacity the sums of y, z, z^2, z y over them, the first LEFT_OUT and the others; last: the residuals u (s - s_c - d) of the last LAST of them, that of number i in column mod1(i, LAST); every: M, 0 with the coin (else p = 1 / M); h: what is held; at: the last step with rounds; w: empty, or the line is in log(1 + kappa / w)"
mutable struct Shares; slope::Bool; p::Float64; always::Int; from::Int; n::Int; early::Matrix{Float64}; later::Matrix{Float64}; last::Matrix{Float64}; every::Int; h::Vector{Float64}; at::Int; w::Vector{Float64}; end
Shares(p, always, from, nk::Int; slope=true, w=Float64[]) = 0 < p <= 1 && always >= 0 ? Shares(slope, p, always, from, 0, zeros(nk, 4), zeros(nk, 4), zeros(nk, LAST), 0, zeros(nk), from, checked(w, nk, slope)) : error("a share in (0, 1], a number of steps")
checked(w, nk, slope) = isempty(w) || slope && length(w) == nk && all(>(0), w) ? copy(w) : error("w: a positive number for every capacity, with slope")
holding(every, always, from, nk::Int; slope=true, w=Float64[]) = every >= 1 ? (Q = Shares(1 / every, always, from, nk; slope, w); Q.every = every; Q) : error("rounds in every step or in every so many")
Shares(q::NamedTuple) = Shares(q.slope, q.p, q.always, q.from, q.n, copy(q.early), copy(q.later), copy(q.last), get(q, :every, 0), copy(get(() -> zeros(size(q.early, 1)), q, :h)), get(q, :at, q.from), copy(get(q, :w, Float64[]))); kept(Q::Shares) = (; Q.slope, Q.p, Q.always, Q.from, Q.n, early=copy(Q.early), later=copy(Q.later), last=copy(Q.last), Q.every, h=copy(Q.h), Q.at, w=copy(Q.w))
"what the line is in, at the capacities kappa with coordinates z in units of the widths"
abscissa(Q::Shares, kappa, z) = isempty(Q.w) ? z : log1p.(kappa ./ Q.w)
"the probability that the step has rounds (with `every`: the share of such steps); whether it has them, x uniform in [0, 1)"
chance(Q::Shares, step) = step - Q.from <= Q.always ? 1.0 : Q.p
due(Q::Shares, step, x) = Q.every == 0 ? x < chance(Q, step) : step - Q.from <= Q.always || step - Q.at >= Q.every
"y(z), 0 before the first step with rounds; with `every` and what is held"
expected(Q::Shares, z) = Q.every == 0 ? learned(Q, z) : learned(Q, z) .+ Q.h
function learned(Q::Shares, z)
    Q.n == 0 && return zero(z); M = Q.n - LEFT_OUT >= ONCE ? Q.later ./ (Q.n - LEFT_OUT) : (Q.early .+ Q.later) ./ Q.n; my, mz, mzz, mzy = eachcol(M); Q.slope || return copy(my)
    isempty(Q.w) || (V = max.(mzz .- mz .^ 2, 0.0); return @. my + (mzy - mz * my) / max(V + LITTLE * (V + $(sum(V) / length(V))), floatmin(Float64)) * (z - mz))
    return @. my + (mzy - mz * my) / (max(mzz - mz^2, 0.0) + HELD) * (z - mz)
end
"the prices of the force; res = s - s_c - d, nothing in a step without rounds"
priced_(Q::Shares, step, base, res) = res === nothing ? base : Q.every == 0 ? base .+ res ./ chance(Q, step) : base .+ res
"""
After the force of a step with rounds: its z and y enter the means, its residual (in units of the widths) those that are watched. From the last of the first `always` steps on, once there are LAST of them beside the first NEW: where their mean square is above 1 for more than TOO_MANY of the capacities, p is doubled; it never falls.
The mean square, not the scatter about their own mean: it is what they add to the force, times (1 - p) / p, and a d that is off by a constant shows. Returns the share of the capacities beyond 1 (NaN: not judged), the same by the scatter alone, and whether p was doubled.
"""
function learn!(Q::Shares, step, z, y, residual)
    Q.n += 1; Q.at = step; (Q.n <= LEFT_OUT ? Q.early : Q.later) .+= hcat(y, z, z .^ 2, z .* y); Q.last[:, mod1(Q.n, LAST)] .= residual; Q.every == 0 || (Q.h = y .- learned(Q, z)); Q.n >= LAST + NEW && step - Q.from >= Q.always || return (; beyond=NaN, scatter=NaN, doubled=false); share(f) = count(x -> f(x) > 1, eachrow(Q.last)) / size(Q.last, 1); beyond = share(x -> sum(abs2, x) / LAST * (Q.every == 0 ? 1 : 4))
    doubled = beyond > TOO_MANY && Q.p < 1; doubled && (Q.every == 0 ? (Q.p = min(1.0, 2Q.p)) : (Q.every = Q.every ÷ 2; Q.p = 1 / Q.every)); return (; beyond, scatter=share(x -> (m = sum(x) / LAST; sum(y -> (y - m)^2, x) / (LAST - 1))), doubled)
end
