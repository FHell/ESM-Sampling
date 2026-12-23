# The systems of stage B by name (stage_b.jl).
function make(spec, seed=1)
    p = split(spec, ":")
    p[1] == "steps" && return BR.independent_steps(parse(Int, p[2]); seed)
    p[1] in ("season", "short") && return BR.one_store(parse(Int, p[2]); size=String(p[1]), seed)
    p[1] == "grid" && return BR.meshed(parse(Int, p[2]); seed)
    p[1] == "gt" && ((N, T) = parse.(Int, split(p[2], "x")); return BR.meshed(N, T; every=parse(Int, p[3]), seed, hours=get(p, 4, "season") == "short" ? 6.0 : 0.1T))
    error("system $spec")
end
