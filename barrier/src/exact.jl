# Exact values at b = 0 by quadrature: the steps of B2 are coupled through the stored level alone, so
#   Z = trace of prod_t K_t,   K_t(e, e') = integral over charge, gas and shed of step t at e_{t+1} - e_t = e' - e,
# a cyclic transfer matrix on a grid of the level (midpoint rule). Gas and shed are integrated in closed form, the charge numerically.
# Mean cost = -d log Z / d beta. B1 is the same with one number per step.

"log of the integral over gas in [0, G], shed >= 0, dump = gas + shed - x >= 0 of exp(-beta cost of the three), without a factor."
function log_step(x, G, beta, price=PRICE)
    al, ga, dl = (beta * HOURS) .* (price.gas + price.dump, price.shed + price.dump, price.dump)
    y = clamp(x, 0.0, G)                                  # gas below y needs shed, above y none
    # int_0^y exp(-al g - ga (x - g)) dg + int_y^G exp(-al g) dg   for x > 0; the second part alone for x <= 0
    A = -expm1(-(ga - al) * y) / (ga - al) - expm1(-al * (G - y)) / al
    return dl * x - ga * (max(x, 0.0) - y) - al * y + log(A / ga)
end

function log_Z(load_, T; size="season", rating=1500.0, eta=0.87, gas=16000.0, beta, M, nc=1500)
    E = size == "season" ? 0.1 * T * rating : 6.0 * rating; h = E / M; hc = rating / nc
    lp = fill(-Inf, 2M - 1, T)                            # log K_t(e, e'), e' - e = (q - M) h
    Threads.@threads :static for t in 1:T
        for q in 1:2M-1
            dl = (q - M) * h; -rating / eta < dl < eta * rating || continue
            g(i) = (c = (i - 0.5) * hc; p = eta * (eta * c - dl); 0 < p < rating ? log_step(load_[t] + c - p, gas, beta) - beta * HOURS * PRICE.store * (p + c) : -Inf)
            top = maximum(g, 1:nc); isfinite(top) && (lp[q, t] = top + log(hc * h * sum(i -> exp(g(i) - top), 1:nc)))
        end
    end
    # Stored energy is worth up to 0.2 per MW x step, so entries of the product differ by exp(1000) and more. The trace does not change under
    # K_t(e, e') -> K_t exp(V_{t+1}(e') - V_t(e)) with V_{T+1} = V_1; V: the best path to the end (backwards, twice around the cycle).
    reach = ceil(Int, rating / eta / h) + 1; V = zeros(M, T + 1)
    back!(V) = for t in T:-1:1, a in 1:M; V[a, t] = maximum(lp[b-a+M, t] + V[b, t+1] for b in max(1, a - reach):min(M, a + reach)); end
    back!(V); V[:, T+1] .= V[:, 1] .- maximum(@view V[:, 1]); back!(V); V[:, 1] .= V[:, T+1]
    logz = 0.0; K = zeros(M, M); tot = Matrix{Float64}(I, M, M); buf = similar(tot)
    for t in 1:T
        s = maximum(lp[b-a+M, t] + V[b, t+1] - V[a, t] for a in 1:M for b in max(1, a - reach):min(M, a + reach)); logz += s
        fill!(K, 0.0); for b in 1:M, a in max(1, b - reach):min(M, b + reach); K[a, b] = exp(lp[b-a+M, t] + V[b, t+1] - V[a, t] - s); end
        mul!(buf, tot, K); f = maximum(buf); tot .= buf ./ f; logz += log(f)
    end
    return logz + log(tr(tot))
end

"exact mean cost (EUR, absolute) of B2 at b = 0; the central difference in beta has relative step d"
function exact_cost_store(T; size="season", seed=1, beta, M, nc=1500, d=1e-3)
    load = residual_load(Xoshiro(2000 + seed), T); f(b) = log_Z(load, T; size, beta=b, M, nc)
    return -(f(beta * (1 + d)) - f(beta * (1 - d))) / (2d * beta)
end
# The same Z for long years: the leading eigenvalue of the cyclic product by iterating a vector around the cycle in logs (cost M x band x T, no
# M x M matrix). `spread` is what is left of the start vector after the last cycle, in nats: if it is ~0 the other eigenvalues are ~0 beside the
# leading one and trace = eigenvalue (true from T = 32 on; at T = 8 and 16 use log_Z). The level grid must resolve the water value: exp(-0.2 h) per cell, h = E / M in MW x step (h <= 4).
function log_eigen(load_, T; size="season", rating=1500.0, eta=0.87, gas=16000.0, beta, M, nc=1500, cycles=3)
    E = size == "season" ? 0.1 * T * rating : 6.0 * rating; h = E / M; hc = rating / nc; reach = ceil(Int, rating / eta / h) + 1
    lp = fill(-Inf, 2reach + 1, T)                        # log K_t(e, e'), e' - e = (q - reach - 1) h
    Threads.@threads :static for t in 1:T
        for q in 1:2reach+1
            dl = (q - reach - 1) * h; -rating / eta < dl < eta * rating || continue
            g(i) = (c = (i - 0.5) * hc; p = eta * (eta * c - dl); 0 < p < rating ? log_step(load_[t] + c - p, gas, beta) - beta * HOURS * PRICE.store * (p + c) : -Inf)
            top = maximum(g, 1:nc); isfinite(top) && (lp[q, t] = top + log(hc * h * sum(i -> exp(g(i) - top), 1:nc)))
        end
    end
    v = zeros(M); w = similar(v); old = similar(v); grow = 0.0; spread = Inf
    for _ in 1:cycles
        old .= v; grow = 0.0
        for t in 1:T
            Threads.@threads :static for b in 1:M
                lo = max(1, b - reach); hi = min(M, b + reach); top = -Inf
                @inbounds for a in lo:hi; top = max(top, v[a] + lp[b-a+reach+1, t]); end
                s = 0.0
                @inbounds for a in lo:hi; z = v[a] + lp[b-a+reach+1, t] - top; z > -40 && (s += exp(z)); end
                w[b] = top + log(s)
            end
            f = maximum(w); grow += f; v .= w .- f
        end
        spread = maximum(abs, exp.(v) .- exp.(old))
    end
    return grow, spread
end
function exact_cost_long(T; size="season", seed=1, beta, M, nc=1500, d=1e-3, cycles=3)
    load = residual_load(Xoshiro(2000 + seed), T); hi, s1 = log_eigen(load, T; size, beta=beta * (1 + d), M, nc, cycles); lo, s2 = log_eigen(load, T; size, beta=beta * (1 - d), M, nc, cycles)
    return -(hi - lo) / (2d * beta), max(s1, s2)
end
function exact_cost_steps(T; seed=1, beta, d=1e-3)
    load = residual_load(Xoshiro(1000 + seed), T); f(b) = sum(log_step(x, 16000.0, b) for x in load)
    return -(f(beta * (1 + d)) - f(beta * (1 - d))) / (2d * beta)
end

"cost of the LP optimum, EUR, with the constant that the coordinates leave out"
absolute_cost(sys, ref) = (x = ref.xstar; HOURS * sum(price * value(a, x) for (k, price) in ((:gas, PRICE.gas), (:shed, PRICE.shed), (:dump, PRICE.dump), (:charge, PRICE.store), (:release, PRICE.store)) if haskey(sys.q, k) for a in sys.q[k]))
