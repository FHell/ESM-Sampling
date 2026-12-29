# Rounds in a share p of the capacity steps (theory/27 §27.12, §27.16, X58): plain numbers per capacity, nothing here knows the card or what a capacity is.
# Every step has the price sums s_c of its centre (`centre_sums`); s is the mean of the rounds. What is expected of their difference is learned as a force on the coordinate in units of the widths, y = u (s - s_c) with u = r g D, g = 1 - exp(-kappa / w) the factor from a price to the force: as a price it grows like 1 / kappa where a
# capacity comes near 0. With z the coordinate in units of the widths, y(z) = mean(y) + b (z - mean(z)), b = (mean(z y) - mean(z) mean(y)) / (mean(z^2) - mean(z)^2 + HELD), the means over the earlier steps with rounds; b = 0 without `slope`. The force is that of the prices s_c + d, d = y(z) / u, in a step with rounds of s_c + d + (s - s_c - d) / q,
# q the probability that this step has rounds: for every q, p and d its mean over the coin is that of s, today's force. That needs a coin and a d that know nothing of this step's rounds: the coin is from (seed, step), d and p change only after the force.
const LEFT_OUT = 10; const ONCE = 20; const LAST = 20; const TOO_MANY = 0.01; const HELD = 0.1      # the first steps with rounds are left out of the means once there are so many later ones; the residuals that are watched; the share of the capacities that may be beyond 1; what holds the slope back where z has hardly moved
"p: of the steps after the first `always` from step `from` on; n: steps with rounds so far; early, later: per capacity the sums of y, z, z^2, z y over them, the first LEFT_OUT and the others; last: the residuals u (s - s_c - d) of the last LAST of them, that of number i in column mod1(i, LAST)"
mutable struct Shares; slope::Bool; p::Float64; always::Int; from::Int; n::Int; early::Matrix{Float64}; later::Matrix{Float64}; last::Matrix{Float64}; end
Shares(p, always, from, nk::Int; slope=true) = 0 < p <= 1 && always >= 0 ? Shares(slope, p, always, from, 0, zeros(nk, 4), zeros(nk, 4), zeros(nk, LAST)) : error("a share in (0, 1], a number of steps")
Shares(q::NamedTuple) = Shares(q.slope, q.p, q.always, q.from, q.n, copy(q.early), copy(q.later), copy(q.last)); kept(Q::Shares) = (; Q.slope, Q.p, Q.always, Q.from, Q.n, early=copy(Q.early), later=copy(Q.later), last=copy(Q.last))
"the probability that the step has rounds; whether it has them, x uniform in [0, 1)"
chance(Q::Shares, step) = step - Q.from <= Q.always ? 1.0 : Q.p
due(Q::Shares, step, x) = x < chance(Q, step)
"y(z), 0 before the first step with rounds"
function expected(Q::Shares, z)
    Q.n == 0 && return zero(z); M = Q.n - LEFT_OUT >= ONCE ? Q.later ./ (Q.n - LEFT_OUT) : (Q.early .+ Q.later) ./ Q.n; my, mz, mzz, mzy = eachcol(M); Q.slope || return copy(my)
    return @. my + (mzy - mz * my) / (max(mzz - mz^2, 0.0) + HELD) * (z - mz)
end
"the prices of the force; res = s - s_c - d, nothing in a step without rounds"
priced_(Q::Shares, step, base, res) = res === nothing ? base : base .+ res ./ chance(Q, step)
"""
After the force of a step with rounds: its z and y enter the means, its residual (in units of the widths) those that are watched. From the last of the first `always` steps on, once there are LAST of them: where their mean square is above 1 for more than TOO_MANY of the capacities, p is doubled; it never falls.
The mean square, not the scatter about their own mean: it is what they add to the force, times (1 - p) / p, and a d that is off by a constant shows. Returns the share of the capacities beyond 1 (NaN: not judged), the same by the scatter alone, and whether p was doubled.
"""
function learn!(Q::Shares, step, z, y, residual)
    Q.n += 1; (Q.n <= LEFT_OUT ? Q.early : Q.later) .+= hcat(y, z, z .^ 2, z .* y); Q.last[:, mod1(Q.n, LAST)] .= residual; Q.n >= LAST && step - Q.from >= Q.always || return (; beyond=NaN, scatter=NaN, doubled=false); share(f) = count(x -> f(x) > 1, eachrow(Q.last)) / size(Q.last, 1); beyond = share(x -> sum(abs2, x) / LAST)
    doubled = beyond > TOO_MANY && Q.p < 1; doubled && (Q.p = min(1.0, 2Q.p)); return (; beyond, scatter=share(x -> (m = sum(x) / LAST; sum(y -> (y - m)^2, x) / (LAST - 1))), doubled)
end
