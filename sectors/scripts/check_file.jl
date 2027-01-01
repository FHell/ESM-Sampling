# S0: does the program read from a network file agree with the solution the file carries? (1) the solution keeps every constraint; (2) its cost is the file's; (3) with the file's prices every object's own plan is the best it could do.
# cut=1: the file holds only some of the steps it was solved for (see src/checks.jl).
# usage: julia sectors/scripts/check_file.jl FILE [tied=ties.txt] [cut=1]   (ties.txt: capacity<TAB>partner<TAB>factor)
using HDF5, SparseArrays, Printf, Statistics, JuMP, HiGHS
include(joinpath(@__DIR__, "..", "src", "network.jl")); using .SectorNetwork; include(joinpath(@__DIR__, "..", "src", "checks.jl")); using .Checks
option(k, d) = (i = findfirst(startswith(k * "="), ARGS); i === nothing ? d : String(split(ARGS[i], "="; limit=2)[2]))
const NAME = ARGS[1]; const TIED = (f = option("tied", ""); f == "" ? Tuple{String,String,Float64}[] : [(a, b, parse(Float64, x)) for (a, b, x) in split.(readlines(f), '\t')])
n = read_network(NAME; tied=TIED); T, nu = n.T, length(n.unit); foreach(l -> println("  ", l), n.left)

# the file's solution
h = h5open(NAME, "r"); const KEYS = Set(keys(h)); names_(p) = String.(read(h[p * "_i"]))
function dyn(part, a); M = zeros(length(names_(part)), T); k = part * "_t_" * a; k in KEYS || return M; at = Dict(x => i for (i, x) in enumerate(names_(part))); D = read(h[k]); for (r, x) in enumerate(String.(read(h[k * "_i"]))); M[at[x], :] = D[r, :]; end; return M; end
const SRC = Dict(:generator => dyn("generators", "p"), :link => dyn("links", "p0"), :store => dyn("stores", "p"), :line => dyn("lines", "p0"), :dispatch => dyn("storage_units", "p_dispatch"), :charge => dyn("storage_units", "p_store"), :spill => dyn("storage_units", "spill"))
v = zeros(nu, T); for (u, x) in enumerate(n.unit); v[u, :] = SRC[x.part][x.at, :]; end
const E_ = dyn("stores", "e"); const SOC = dyn("storage_units", "state_of_charge")
e = zeros(length(n.level), T); for (s, x) in enumerate(n.level); e[s, :] = (is_unit(n, s) ? SOC : E_)[x.at, :]; end
opt = Dict(s => Dict(zip(names_(p), read(h[p * "_" * a]))) for (s, p, a) in ((:generator, "generators", "p_nom_opt"), (:link, "links", "p_nom_opt"), (:store, "stores", "e_nom_opt"), (:unit, "storage_units", "p_nom_opt"), (:line, "lines", "s_nom_opt")) if p * "_" * a in KEYS)
K = [opt[c.part][c.name] for c in n.caps]; lam = dyn("buses", "marginal_price"); attr(k, d) = haskey(attributes(h), k) ? read(attributes(h)[k]) : d
objective, constant = Float64(attr("_objective", attr("objective", NaN))), Float64(attr("_objective_constant", attr("objective_constant", NaN))); for (k, s) in (("_objective", :a), ("objective", :a)); k in KEYS && (global objective = Float64(only(read(h[k])))); end; for k in ("_objective_constant", "objective_constant"); k in KEYS && (global constant = Float64(only(read(h[k])))); end
mu = "global_constraints_mu" in KEYS ? Dict(zip(names_("global_constraints"), read(h["global_constraints_mu"]))) : Dict{String,Float64}(); close(h)

cut = option("cut", "0") == "1"; cost = residuals(n, v, e, K, mu; cut); was = sum((x.cost * x.was for x in n.caps); init=0.0)
@printf("(2) cost %.10e; the file: %.10e + %.10e = %.10e; cost of the sizes before %.10e; difference %.1e%s\n", cost, objective, constant, objective + constant, was, cost / (objective + constant) - 1, cut ? " (its steps are not all here)" : "")
total = gaps(n, v, e, K, lam, mu; cut); @printf("  all gaps together %.3e EUR, %.1e of the cost\n", total, total / cost)
