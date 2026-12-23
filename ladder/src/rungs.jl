# The systems of the rungs. Size n = number of slots (R0, R1), steps T (R2, R3) or nodes N (R4).

struct Rung
    sys::System
    name::String
    variant::String
    n::Int
    beta::Float64                  # equilibrium inverse temperature of the mixing runs
    obs::Vector{String}
end

"R0: n flat slots with fixed sum at one node and step. variant box: [0,1], mean 0.3; free: no binding upper bound."
function rung0(n; variant="box", seed=1)
    S = variant == "box" ? 0.3n : 1.0n
    hi = variant == "box" ? 1.0 : S
    s = System(1, 1, fill(1, n), zeros(n, 1), fill(hi, n, 1), zeros(n), fill(S, 1, 1))
    return Rung(s, "R0", variant, n, 1.0, ["half contrast", "quarter-shifted contrast"])
end

"R1: merit order: n units in [0,1] at one node, costs uniform on [0,1], load n/2. variant b<beta>."
function rung1(n; variant="b10", seed=1)
    rng = Xoshiro(1000 + seed)
    c = rand(rng, n)
    s = System(1, 1, fill(1, n), zeros(n, 1), ones(n, 1), c, fill(0.5n, 1, 1))
    return Rung(s, "R1", variant, n, parse(Float64, variant[2:end]), ["half contrast", "quarter-shifted contrast", "cost"])
end

function storage_load(T; seed=1)
    rng = Xoshiro(2000 + seed)
    return [1.0 + 0.3 * sin(2π * (t - 0.5) / T) + 0.15 * cos(2π * t / 24) + 0.1 * (rand(rng) - 0.5) for t in 1:T]
end

"Units of a storage node: three gas tranches, shedding, dumping (the last two: see gas_units)."
function storage_units(T, load)
    ulo = zeros(5, T)
    uhi = zeros(5, T)
    uhi[1, :] .= 0.7
    uhi[2, :] .= 0.5
    uhi[3, :] .= 0.6
    uhi[4, :] .= load
    ulo[5, :] .= -0.5
    return ulo, uhi, [1.0, 2.0, 3.0, 20.0, -5.0]
end

"R2: one storage (release +-0.4, energy box slack) and gas at one node, T steps. variant cold: beta 100."
function rung2(T; variant="slack", beta=variant == "cold" ? 100.0 : 10.0, seed=1)
    load = storage_load(T; seed)
    ulo, uhi, c = storage_units(T, load)
    s = System(1, T, fill(1, 5), ulo, uhi, c, reshape(load, 1, T);
               snode=[1], splo=[-0.4], sphi=[0.4], Emax=[1.0T])
    return Rung(s, "R2", variant, T, beta, ["release half contrast", "release quarter-shifted contrast", "cost"])
end

"R3: hydro (release 0..0.5, seasonal inflow, energy box 0.1 T) and battery (+-0.25, 6 h) with the gas of R2."
function rung3(T; variant="binding", beta=variant == "cold" ? 100.0 : 10.0, seed=1)
    load = storage_load(T; seed)
    ulo, uhi, c = storage_units(T, load)
    inflow = zeros(2, T)
    for t in 1:T
        inflow[1, t] = 0.25 * (1 - 0.5 * sin(2π * (t - 0.5) / T))
    end
    s = System(1, T, fill(1, 5), ulo, uhi, c, reshape(load, 1, T);
               snode=[1, 1], splo=[0.0, -0.25], sphi=[0.5, 0.25], Emax=[0.1T, 1.5], inflow=inflow)
    return Rung(s, "R3", variant, T, beta, ["hydro half contrast", "battery half contrast", "cost"])
end

"""
R4: N nodes, one step, two units per node with random costs, load 1. variants: chain with slack / binding lines;
comb (N/2 trunk nodes with slack lines, one tooth each behind a binding line).
"""
function rung4(N; variant="slack", beta=10.0, seed=1)
    rng = Xoshiro(3000 + seed)
    nu = 2N
    unode = [(u + 1) ÷ 2 for u in 1:nu]
    c = rand(rng, nu)
    if variant == "comb"
        M = N ÷ 2
        s = System(N, 1, unode, zeros(nu, 1), fill(2.0, nu, 1), c, ones(N, 1); teeth=M,
                   lfrom=vcat(1:M-1, 1:M), lto=vcat(2:M, M+1:N), lcap=vcat(fill(4.0N, M - 1), fill(0.25, M)))
    else
        F = variant == "slack" ? 4.0N : 0.25
        s = System(N, 1, unode, zeros(nu, 1), fill(2.0, nu, 1), c, ones(N, 1);
                   lfrom=collect(1:N-1), lto=collect(2:N), lcap=fill(F, N - 1))
    end
    return Rung(s, "R4", variant, N, beta, ["mid-line flow", "mean flow", "cost"])
end

function make_rung(name, n, variant; seed=1)
    name == "R0" && return rung0(n; variant, seed)
    name == "R1" && return rung1(n; variant, seed)
    name == "R2" && return rung2(n; variant, seed)
    name == "R3" && return rung3(n; variant, seed)
    name == "R4" && return rung4(n; variant, seed)
    name == "R3r" && return rung3r(n; variant, seed)
    name == "R5" && return grid_rung(n, variant; seed)
    error("unknown rung $name")
end

"The observables of a rung."
function observe!(out, r::Rung, st::State)
    s = r.sys
    if r.name in ("R0", "R1")
        M = nunits(s)
        h = M ÷ 2
        q = M ÷ 4
        a = 0.0
        b = 0.0
        @inbounds for i in 1:h
            a += st.x[i, 1]
            b += st.x[q+i, 1]
        end
        out[1] = a
        out[2] = b
        r.name == "R1" && (out[3] = cost(s, st))
    elseif r.name == "R3r"
        T = s.T
        a = 0.0
        b = 0.0
        @inbounds for t in 1:T
            t <= T ÷ 2 && (a += st.e[1, t])
            t > T ÷ 2 && (b += st.e[1, t])
        end
        out[1] = (a / (T ÷ 2) - b / (T - T ÷ 2)) / 1e3
        out[2] = (a + b) / T / 1e3
        out[3] = cost(s, st)
    elseif r.name in ("R2", "R3")
        T = s.T
        a = 0.0
        b = 0.0
        @inbounds for t in 1:T÷2
            a += st.p[1, t]
            b += r.name == "R2" ? st.p[1, T÷4+t] : st.p[2, t]
        end
        out[1] = a
        out[2] = b
        out[3] = cost(s, st)
    else
        M = ntrunk(s)
        out[1] = st.f[M÷2, 1]
        out[2] = sum(@view st.f[1:M-1, 1]) / (M - 1)
        out[3] = cost(s, st)
    end
    return out
end
