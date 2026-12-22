# LP references (HiGHS): the cost optimum, and interior far-apart starts.

"""
Solve min obj over the polytope with every box shrunk by margin*min(width,1). `obj(x, p, f)` returns a JuMP
expression. Returns (state, objective).
"""
const LP_LOCK = ReentrantLock()
lp_solve(s::System, obj; margin=0.0) = lock(() -> _lp_solve(s, obj, margin), LP_LOCK)

function _lp_solve(s::System, obj, margin)
    m = Model(HiGHS.Optimizer)
    set_silent(m)
    set_attribute(m, "threads", 1)
    T, nu, ns, nl = s.T, nunits(s), nstore(s), nlines(s)
    mg(w) = margin * min(w, 1.0)
    @variable(m, s.ulo[u, t] + mg(s.uhi[u, t] - s.ulo[u, t]) <= x[u=1:nu, t=1:T] <= s.uhi[u, t] - mg(s.uhi[u, t] - s.ulo[u, t]))
    @variable(m, s.splo[q] + mg(s.sphi[q] - s.splo[q]) <= p[q=1:ns, t=1:T] <= s.sphi[q] - mg(s.sphi[q] - s.splo[q]))
    @variable(m, mg(s.Emax[q]) <= e[q=1:ns, t=1:T] <= s.Emax[q] - mg(s.Emax[q]))
    @variable(m, -(s.lcap[l] - mg(2s.lcap[l])) <= f[l=1:nl, t=1:T] <= s.lcap[l] - mg(2s.lcap[l]))
    @constraint(m, [q = 1:ns, t = 1:T], e[q, mod1(t + 1, T)] == e[q, t] + s.inflow[q, t] - p[q, t])
    sq = [findall(==(n), s.snode) for n in 1:s.N]
    out = [findall(==(n), s.lfrom) for n in 1:s.N]
    inn = [findall(==(n), s.lto) for n in 1:s.N]
    @constraint(m, [n = 1:s.N, t = 1:T],
        sum(x[u, t] for u in s.node_units[n]; init=AffExpr(0.0)) + sum(p[q, t] for q in sq[n]; init=AffExpr(0.0)) +
        sum(f[l, t] for l in inn[n]; init=AffExpr(0.0)) - sum(f[l, t] for l in out[n]; init=AffExpr(0.0)) == s.load[n, t])
    @objective(m, Min, obj(x, p, f))
    optimize!(m)
    termination_status(m) == MOI.OPTIMAL || error("LP: $(termination_status(m))")
    st = State(value.(x), value.(p), value.(e), value.(f))
    return st, objective_value(m)
end

costexpr(s, x) = sum(s.ucost[u] * x[u, t] for u in 1:nunits(s), t in 1:s.T)

lp_optimum(s::System) = lp_solve(s, (x, p, f) -> costexpr(s, x))

"The two far-apart starts of a rung: the coarsest contrast pushed to its extremes (with a small cost tie-break)."
function far_starts(r::Rung)
    s = r.sys
    function contrast(x, p, f)
        if r.name in ("R0", "R1")
            M = nunits(s)
            return sum(x[i, 1] for i in 1:M÷2) - sum(x[i, 1] for i in M÷2+1:M)
        elseif r.name in ("R2", "R3")
            return sum(p[1, t] for t in 1:s.T÷2) - sum(p[1, t] for t in s.T÷2+1:s.T)
        else
            return 1.0 * f[ntrunk(s)÷2, 1]
        end
    end
    pen(x) = r.name in ("R2", "R3") ? 10 * sum(x[4, t] - x[5, t] for t in 1:s.T) : AffExpr(0.0)
    a, _ = lp_solve(s, (x, p, f) -> pen(x) - contrast(x, p, f) + 1e-3 * costexpr(s, x); margin=0.02)
    b, _ = lp_solve(s, (x, p, f) -> pen(x) + contrast(x, p, f) + 1e-3 * costexpr(s, x); margin=0.02)
    return a, b
end
