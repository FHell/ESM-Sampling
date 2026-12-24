# LP optimum of a polytope and interior points (HiGHS, interior-point method with crossover, one thread).

"Minimise cost.x over A x + a0 >= 0. centre = widths: maximise instead tau with u_a >= tau * width_a, tau <= 1."
function solve_lp(P::Polytope, cost; centre=nothing, scale=ones(ncoord(P)), rows=ones(nlimit(P)), crossover=true, threads=1)
    m = JuMP.Model(HiGHS.Optimizer; add_bridges=false); JuMP.set_silent(m); JuMP.set_attribute(m, "threads", threads); crossover || JuMP.set_attribute(m, "run_crossover", "off"); JuMP.set_attribute(m, "solver", "ipm")
    n = ncoord(P); JuMP.@variable(m, y[1:n])              # x = scale .* y
    At = sparse(P.A')
    centre !== nothing && JuMP.@variable(m, 0 <= tau <= 1)
    for a in 1:nlimit(P)
        ex = JuMP.AffExpr(0.0)
        for q in nzrange(At, a); JuMP.add_to_expression!(ex, At.nzval[q] * scale[At.rowval[q]] / rows[a], y[At.rowval[q]]); end
        centre !== nothing && JuMP.add_to_expression!(ex, -centre[a] / rows[a], tau)
        JuMP.@constraint(m, ex >= -P.a0[a] / rows[a])
    end
    if centre === nothing
        s = 1 / maximum(abs, cost .* scale); JuMP.@objective(m, Min, sum(s * cost[i] * scale[i] * y[i] for i in 1:n))
    else
        JuMP.set_objective(m, JuMP.MOI.MAX_SENSE, JuMP.AffExpr(0.0, tau => 1.0))
    end
    JuMP.optimize!(m)
    JuMP.termination_status(m) == JuMP.MOI.OTHER_ERROR && (JuMP.set_attribute(m, "solver", "ipx"); JuMP.set_attribute(m, "presolve", "off"); JuMP.optimize!(m))      # as LP_FALLBACK of src/lp_baseline.jl
    JuMP.termination_status(m) == JuMP.MOI.OPTIMAL || error("LP: $(JuMP.termination_status(m))")
    return scale .* JuMP.value.(y), centre === nothing ? 0.0 : JuMP.value(tau)
end

"x* (LP optimum), and the starts: the optima of the altered costs, moved 5 % towards a central point (the largest common margin)."
function references(sys::System; blend=0.05)
    P = sys.P
    xs, _ = solve_lp(P, P.c; scale=sys.scale, rows=sys.width)
    xc, tau = solve_lp(P, P.c; centre=sys.width, scale=sys.scale, rows=sys.width)
    tau > 1e-4 || error("$(sys.name): no interior point (margin $tau)")
    starts = [(1 - blend) .* solve_lp(P, a; scale=sys.scale, rows=sys.width)[1] .+ blend .* xc for a in sys.alt]
    low = [minimum(slacks(P, x) ./ sys.width) for x in starts]
    minimum(low) > 0 || error("$(sys.name): a start is not interior ($low)")
    return (; xstar=xs, margin=tau, starts, low, ustar=max.(slacks(P, xs), 0.0))
end
