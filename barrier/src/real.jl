# Stage C: a problem of the device code (barrier/scripts/extract_c.jl: plain arrays) as a polytope. Per step: angles but one per AC component,
# link flows, unit outputs, shed; per store and step: level and, if it can charge, charge. Release from the storage equation, dump from the
# balance. Differences from device/src/core.jl `cost_parts`:
#   charge and release are two variables (the device has one net variable), so a store can burn energy: recorded;
#   shed and dump are two variables (the device: positive and negative part of the residual): no effect on the law of the rest;
#   prices of c_viol on line overload, box walls, over-rate charging, rising hydro become hard limits;
#   spill beyond full release (free in the device for stores with inflow) is left out: release <= rating is hard.
# Level in MW x step.
# burn = false: the form in which a store cannot charge and release at once, the device's own states (spill and walls apart). No charge: with
# d = e(t+1) - e(t) - inflow the node receives I(d) = min(-eta_out d, -d/eta_in) and the store costs smc |I(d)|. I is concave, so dump >= 0 is one linear
# limit for every choice of a branch by each of the node's m stores that charge, 2^m limits. The cost of dump and stores is linear in d
# but for a kink at 0: the polytope's cost takes the slope in the middle, the rest is kink |d| (StoreLines), which local.jl and pairs.jl test.

struct Dispatch
    sys::System; d::NamedTuple
    units::Vector{Int}; stores::Vector{Int}               # units and stores of d with capacity
    ref::Vector{Int}                                      # reference node of every node
    Q::SparseMatrixCSC{Float64,Int}; q0::Vector{Float64}  # physical quantities = Q x + q0, in the blocks below
    block::Dict{Symbol,UnitRange{Int}}
    idx::NamedTuple                                       # coordinates: theta (N,T), link, unit, shed (.,T), lev, ch (store,T); 0: none
    net::Bool                                             # the form without burning: Q gives d for the charge of stores that charge, 0 for their release, and the dump without them; see `physical`
end

"the share of its capacity that unit g may give in step t: 1 but for problems with `uavail` (steps x units; barrier/scripts/two_prices.jl)"
available(d, t, g) = haskey(d, :uavail) ? d.uavail[t, g] : 1.0

function components(N, a, b)
    c = collect(1:N)
    for _ in 1:N, (i, j) in zip(a, b); c[i] = c[j] = min(c[i], c[j]); end
    return c
end

function real_system(d; burn=true, name="C_n$(d.N)_T$(d.T)$(burn ? "" : "net")", mincap=1e-6)
    N, T = d.N, d.T; B = Builder(d.dt); dn = @view d.dnet[1, :, :]
    units = findall(>(mincap), d.Acap); stores = findall(>(mincap), d.ks); links = findall(>(mincap), d.kcap)
    length(links) == length(d.kcap) || error("a link without capacity")
    ref = components(N, d.bus0, d.bus1); ns = length(stores); gasat = Dict(d.unode[g] => i for (i, g) in enumerate(units) if d.ucar[g] == "gas")
    E = [d.ks[q] * d.h[q] / d.dt for q in stores]
    lev = [var!(B, E[i]; step=t, couples=true) for i in 1:ns, t in 1:T]
    ix = (theta=zeros(Int, N, T), link=zeros(Int, length(links), T), unit=zeros(Int, length(units), T), shed=zeros(Int, N, T), lev=[a.i[1] for a in lev], ch=zeros(Int, ns, T))
    chargers = [[i for (i, q) in enumerate(stores) if d.snode[q] == n && d.etain[q] > 0] for n in 1:N]; nd = [burn ? 1 : 2^length(c) for c in chargers]      # dump limits per node
    lim = zeros(Int, 8 + maximum(nd), T, ns); unitlim = zeros(Int, length(units)); dumplim = zeros(Int, N)
    tscale = [minimum((d.lim[e] / d.b[e] for e in eachindex(d.b) if d.bus0[e] == n || d.bus1[e] == n); init=1.0) for n in 1:N]
    for t in 1:T
        dls = Vector{Aff}(undef, ns); out = [Aff(-dn[t, n]) for n in 1:N]                 # what is left for the dump, before units and stores
        th = [ref[n] == n ? Aff(0.0) : var!(B, tscale[n]; step=t) for n in 1:N]
        for n in 1:N; ix.theta[n, t] = ref[n] == n ? 0 : th[n].i[1]; end
        for e in eachindex(d.b)
            a, c = d.bus0[e], d.bus1[e]; f = d.b[e] * (th[a] - th[c]); F = d.lim[e]
            limit!(B, F - f, :line, F); limit!(B, f + F, :line, F); out[a] = out[a] - f; out[c] = out[c] + f; note!(B, :flow, f)
        end
        for k in links
            K = d.kcap[k]; f = var!(B, K; step=t); ix.link[k, t] = f.i[1]
            limit!(B, K - f, :link, K); limit!(B, f + K, :link, K); a, c = d.lbus0[k], d.lbus1[k]; out[a] = out[a] - f; out[c] = out[c] + f; note!(B, :linkflow, f)
        end
        for (i, g) in enumerate(units)
            K = d.Acap[g]; p = var!(B, K; step=t); ix.unit[i, t] = p.i[1]; unitlim[i] = length(B.lim) + 1
            box!(B, p, K * available(d, t, g), Symbol(d.ucar[g])); pay!(B, p, d.mc[g]); out[d.unode[g]] += p; note!(B, :unit, p)
        end
        for (i, q) in enumerate(stores)
            k = d.ks[q]; can = d.etain[q] > 0; hyd = d.scar[q]
            if !burn
                f, fo = can ? 1 / d.etain[q] : d.etaout[q], d.etaout[q]; dl = dls[i] = lev[i, mod1(t + 1, T)] - lev[i, t] - k * d.qt[q]
                lim[1:2, t, i] .= length(B.lim) .+ (1:2); box!(B, lev[i, t], E[i], Symbol("level_", hyd)); lim[5:6, t, i] .= length(B.lim) .+ (1:2)
                can ? limit!(B, k - f * dl, Symbol("charge_", hyd, "_hi"), k) : limit!(B, -f * dl, Symbol("release_", hyd, "_lo"), k); limit!(B, fo * dl + k, Symbol("release_", hyd, "_hi"), k)
                pay!(B, dl, d.smc[q] * (can ? (f - fo) / 2 : -fo)); can || (out[d.snode[q]] += -fo * dl)
                haskey(gasat, d.snode[q]) && (lim[7:8, t, i] .= unitlim[gasat[d.snode[q]]] .+ (0:1))
                note!(B, :charge, can ? dl : Aff(0.0)); note!(B, :release, can ? Aff(0.0) : -fo * dl); note!(B, :level, lev[i, t]); continue
            end
            ch = can ? var!(B, k; step=t) : Aff(0.0); can && (ix.ch[i, t] = ch.i[1])
            r = d.etaout[q] * (lev[i, t] + d.etain[q] * ch + k * d.qt[q] - lev[i, mod1(t + 1, T)])
            lim[1:2, t, i] .= length(B.lim) .+ (1:2); box!(B, lev[i, t], E[i], Symbol("level_", hyd))
            can && (lim[3:4, t, i] .= length(B.lim) .+ (1:2); box!(B, ch, k, Symbol("charge_", hyd)))
            lim[5:6, t, i] .= length(B.lim) .+ (1:2); box!(B, r, k, Symbol("release_", hyd))
            pay!(B, ch + r, d.smc[q]); n = d.snode[q]; out[n] = out[n] + r - ch
            haskey(gasat, n) && (lim[7:8, t, i] .= unitlim[gasat[n]] .+ (0:1))
            note!(B, :charge, ch); note!(B, :release, r); note!(B, :level, lev[i, t])
        end
        for n in 1:N
            s = var!(B, 100.0; step=t); ix.shed[n, t] = s.i[1]; limit!(B, s, :shed, 100.0); pay!(B, s, d.c_shed)
            dumplim[n] = length(B.lim) + 1; x = compact(out[n] + s, length(B.scale)); note!(B, :shed, s); note!(B, :dump, x)
            if burn; limit!(B, x, :dump, 1000.0); pay!(B, x, d.c_dump); continue; end
            for j in 0:nd[n]-1; limit!(B, x + total([branch(d, stores[i], b, j) * dls[i] for (b, i) in enumerate(chargers[n])]), j == 0 ? :dump : :dump_branch, 1000.0); end
            pay!(B, x + total([-(1 / d.etain[stores[i]] + d.etaout[stores[i]]) / 2 * dls[i] for i in chargers[n]]), d.c_dump)
        end
        for (i, q) in enumerate(stores); m = nd[d.snode[q]]; lim[9:8+m, t, i] .= dumplim[d.snode[q]] .+ (0:m-1); end
        settle!(B)
    end
    for (i, q) in enumerate(stores)
        n = d.snode[q]; g = get(gasat, n, 0); push!(B.stores, ix.lev[i, :])
        gas = g == 0 ? zeros(Int, T) : ix.unit[g, :]; b = findfirst(==(i), chargers[n]); fo = d.etaout[q]; f = b === nothing ? fo : 1 / d.etain[q]
        push!(B.lines, burn ? StoreLines(n, b === nothing ? 1.0 : d.etain[q], fo, ix.lev[i, :], ix.ch[i, :], gas, lim[:, :, i]) :
                       StoreLines(n, b === nothing ? 1 / fo : d.etain[q], fo, ix.lev[i, :], ix.ch[i, :], gas, lim[1:8+nd[n], :, i], [b === nothing ? -fo : branch(d, q, b, j) for j in 0:nd[n]-1],
                                  b === nothing ? 0.0 : d.dt * (d.smc[q] * (f + fo) - d.c_dump * (f - fo)) / 2, d.ks[q] * d.qt[q]))
    end
    sys = finish(B, name, T, real_observables(B, d, units, stores), Vector{Aff}[]; beta=3 * d.beta[1])
    n = length(B.scale); block = Dict{Symbol,UnitRange{Int}}(); at = 0; rows = Affs()
    for k in (:charge, :release, :level, :shed, :dump, :unit, :flow, :linkflow); v = get(B.q, k, Affs()); block[k] = at+1:at+length(v); at += length(v); for a in v; push!(rows, compact(a, n)); end; end
    return Dispatch(sys, d, units, stores, ref, matrix(rows, n), rows.c, block, ix, !burn)
end
"what the node receives per unit of d of its b-th store that charges, in dump limit j: a bit of j says charging or releasing"
branch(d, q, b, j) = isodd(j >> (b - 1)) ? -1 / d.etain[q] : -d.etaout[q]

"The physical quantities (R.block) of a state."
function physical(R::Dispatch, x)
    y = R.Q * x .+ R.q0; R.net || return y
    d = R.d; s = R.stores; b(k) = view(y, R.block[k]); split_net!(b(:charge), b(:release), b(:dump), d.etain[s], d.etaout[s], d.snode[s], d.N); return y
end
"charge, release and dump from the net change of the level in `ch`; etain, etaout, node per store"
function split_net!(ch, re, du, etain, etaout, node, N)
    ns = length(node)
    @inbounds for p in eachindex(ch, re)
        q = mod1(p, ns); etain[q] > 0 || continue
        dl = ch[p]; ch[p] = max(dl, 0.0) / etain[q]; re[p] = max(-dl, 0.0) * etaout[q]; du[(fld1(p, ns)-1)*N+node[q]] += re[p] - ch[p]
    end
end

"The linear observables of campaigns H31 and H32 under their names and definitions (device/scripts/ladder_real.jl `history_row`, `net_export`, `cut_row`)."
function real_observables(B, d, units, stores)
    N, T = d.N, d.T; h = T ÷ 2; sg = [t <= h ? 1.0 : -1.0 for t in 1:T]; q(k, m) = reshape(get(B.q, k, Affs()), m, T); ns = length(stores); w = d.dt / 1e6
    lev, fl, lk, un = q(:level, ns), q(:flow, length(d.b)), q(:linkflow, length(d.kcap)), q(:unit, length(units)); obs = Pair{String,Aff}[]
    for (c, short) in (("hydro", "hyd"), ("PHS", "phs"), ("H2", "h2"), ("battery", "bat"))
        S = findall(i -> d.scar[stores[i]] == c, 1:ns); isempty(S) && continue
        push!(obs, "K$short" => total([(t <= h ? 1 / h : -1 / (T - h)) * lev[i, t] for i in S for t in 1:T], w))
        push!(obs, "L$short" => total([lev[i, t] for i in S for t in 1:T], w / T))
    end
    for (i, q) in enumerate(stores)                         # every long store by itself
        d.scar[q] in ("hydro", "PHS") || continue
        push!(obs, "K $(d.scar[q]) $(d.snode[q])" => total([(t <= h ? 1 / h : -1 / (T - h)) * lev[i, t] for t in 1:T], w), "L $(d.scar[q]) $(d.snode[q])" => total(lev[i, :], w / T))
    end
    exl(s, links) = total(vcat([(w * sg[t] * s(d.bus0[e], d.bus1[e])) * fl[e, t] for e in eachindex(d.b) if s(d.bus0[e], d.bus1[e]) != 0 for t in 1:T],
                               links ? [(w * sg[t] * s(d.lbus0[k], d.lbus1[k])) * lk[k, t] for k in eachindex(d.kcap) if s(d.lbus0[k], d.lbus1[k]) != 0 for t in 1:T] : Aff[]))
    plus = float.(d.phi .> 0); ex(a, c) = plus[a] - plus[c]
    push!(obs, "exph" => exl(ex, false), "expnet" => exl(ex, true))
    for (j, (A, D)) in enumerate(d.cuts)
        isempty(A) && continue
        z = zeros(Int, N); z[A] .= 1; z[D] .= 2; cs(a, c) = z[a] == 1 && z[c] == 2 ? 1.0 : z[a] == 2 && z[c] == 1 ? -1.0 : 0.0
        push!(obs, (j <= 7 ? "cut$j" : "bcut$(j-7)") => exl(cs, true))
    end
    gas = [i for (i, g) in enumerate(units) if d.ucar[g] == "gas"]; push!(obs, "gas_TWh" => total([un[i, t] for i in gas for t in 1:T], w))
    return obs
end

"Sums that are not linear, as the device defines them: shed and dump netted at every node and step, and the energy burnt by charging and releasing at once."
const EXTRA = ("op", "dump_TWh", "shed_TWh", "op_poly", "burnt_TWh", "burnt_PHS", "burnt_battery", "burnt_H2", "c_storage")
function extras(R::Dispatch, x)
    d = R.d; y = physical(R, x); b(k) = view(y, R.block[k]); s = R.stores
    return extras_(b(:charge), b(:release), b(:shed), b(:dump), b(:unit), d.smc[s], d.etain[s], d.etaout[s], d.scar[s], d.mc[R.units], Float64(d.dt), Float64(d.c_shed), Float64(d.c_dump), Float64(d.cren[1]), R.net ? NaN : dot(R.sys.P.c, x) + poly_const(R))
end
"the sums of `extras`, behind a call of known types (every round needs them); smc to scar per store, mc per unit; poly: the cost of the polytope, NaN: from the sums"
function extras_(ch, re, sh, du, out, smc, etain, etaout, scar, mc, dt, c_shed, c_dump, cren, poly)
    ns, nu = length(smc), length(mc); burn = zeros(ns); cs = 0.0
    @inbounds for p in eachindex(ch, re)
        q = mod1(p, ns); cs += smc[q] * (ch[p] + re[p]) * dt; etain[q] > 0 || continue
        dl = etain[q] * ch[p] - re[p] / etaout[q]     # change of the level; what one net variable would take from the node for it
        burn[q] += (ch[p] - re[p] - (dl >= 0 ? dl / etain[q] : dl * etaout[q])) * dt / 1e6
    end
    s = dd = both = fuel = 0.0
    @inbounds for i in eachindex(sh, du); r = sh[i] - du[i]; r > 0 ? (s += r) : (dd -= r); both += min(sh[i], du[i]); end
    @inbounds for p in eachindex(out); fuel += mc[mod1(p, nu)] * out[p]; end
    isnan(poly) && (poly = cs + dt * (c_shed * sum(sh) + c_dump * sum(du) + fuel)); of(c) = sum(burn[q] for q in 1:ns if scar[q] == c; init=0.0)
    return (poly - both * dt * (c_shed + c_dump) + cren, dd * dt / 1e6, s * dt / 1e6, poly + cren, sum(burn), of("PHS"), of("battery"), of("H2"), cs)
end
"the part of the cost that the coordinates leave out, EUR"
function poly_const(R::Dispatch)
    d = R.d; q = R.q0; ns = length(R.stores); re, du = @view(q[R.block[:release]]), @view(q[R.block[:dump]])
    return d.dt * (d.c_dump * sum(du) + sum(d.smc[R.stores[mod1(p, ns)]] * re[p] for p in eachindex(re)))
end

"""
Coordinates of a device state (chain c). inner = 0: the state itself with outputs, links and levels clamped to their boxes, charge or
release alone and shed or dump alone. inner > 0: a point strictly inside: unit outputs, links and levels moved by that share towards the
middle, charge and release raised by that share of the rating at once, shed and dump both positive (MW: 1000 inner).
"""
function from_device(R::Dispatch, s, c; inner=0.0)
    d = R.d; T, N = d.T, d.N; x = zeros(ncoord(R.sys.P)); ix = R.idx; mid(y) = (1 - inner) * y + inner * 0.5
    for t in 1:T
        for n in 1:N; ix.theta[n, t] > 0 && (x[ix.theta[n, t]] = (1 - inner) * (s.theta[c, t, n] - s.theta[c, t, R.ref[n]])); end
        for k in eachindex(d.kcap); x[ix.link[k, t]] = (1 - inner) * d.kcap[k] * clamp(s.u[c, t, k], -1, 1); end
        for (i, g) in enumerate(R.units); x[ix.unit[i, t]] = d.Acap[g] * available(d, t, g) * mid(clamp(s.omega[c, t, g], 0, 1)); end
        for (i, q) in enumerate(R.stores); x[ix.lev[i, t]] = d.ks[q] * d.h[q] / d.dt * mid(clamp(s.e[c, t, q], 0, 1)); end
    end
    for t in 1:T, (i, q) in enumerate(R.stores)
        ix.ch[i, t] == 0 && continue
        k = d.ks[q]; dl = x[ix.lev[i, mod1(t + 1, T)]] - x[ix.lev[i, t]] - k * d.qt[q]      # charge ein - release / eout = dl
        x[ix.ch[i, t]] = max(dl, 0.0) / d.etain[q] + inner * k
        inner > 0 && dl < 0 && (x[ix.ch[i, t]] = inner * k)
    end
    r = -physical(R, x)[R.block[:dump]]                       # shed = 0: the dump of the balance
    for t in 1:T, n in 1:N; x[ix.shed[n, t]] = max(r[(t-1)*N+n], 0.0) + 1000inner; end
    return x
end
