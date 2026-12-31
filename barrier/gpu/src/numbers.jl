# Random numbers of a round, made where they are used from (seed, round, stream, index): Philox 4x32 with 10 rounds (Salmon et al. 2011), the seed as its key and the rest as its counter. So a round is a function of the state and of (seed, round), a restart
# goes on with the same bits, and the noise is not kept through the solve but made again. Every number has a counter of its own, 128 bits: index (limit or store of a step), step, round, stream << 24 + which try.
# The same functions on `Given` numbers read them from arrays: those of the CPU's sampler, for the comparison with it (test/cpu_numbers.jl).
const SCORE, NOISE, SHIFT, WALL, WALLZ, THIN, TEST, TRIAL, FIRST = UInt32.(1:9)      # streams: scores anew; noise of the solve; shifts of whole levels; the walls' distances and scores; first step of the rule for level limits; the test; the trial vectors of the coarse energies, no numbers of a round: always those of `TRIALS`; the scores of a dispatch put at a centre (capacity.jl)
@inline function philox(c::NTuple{4,UInt32}, k::NTuple{2,UInt32})
    for i in 1:10
        a = widemul(0xD2511F53, c[1]); b = widemul(0xCD9E8D57, c[3]); c = ((b >> 32) % UInt32 ⊻ c[2] ⊻ k[1], b % UInt32, (a >> 32) % UInt32 ⊻ c[4] ⊻ k[2], a % UInt32); k = (k[1] + 0x9E3779B9, k[2] + 0xBB67AE85)
    end
    return c
end
struct Keys; key::NTuple{2,UInt32}; round::UInt32; from::Int; end      # from: steps of the year before step 1 of the arrays (split.jl)
Keys(key::NTuple{2,UInt32}, round::UInt32) = Keys(key, round, 0)
Keys(seed::Integer, round::Integer, from::Integer=0) = (s = seed % UInt64; Keys((s % UInt32, (s >> 32) % UInt32), UInt32(round), Int(from)))
@inline counter(K::Keys, stream, i, t, try_=0) = (i % UInt32, t % UInt32, K.round, stream << 24 | try_ % UInt32)
@inline unit(a::UInt32, b::UInt32) = (Float64((UInt64(a) << 32 | b) >> 12) + 0.5) * 2.0^-52      # in (0, 1), ends excluded
@inline uniform(K::Keys, stream, i, t, try_=0) = (c = philox(counter(K, stream, i, t, try_), K.key); unit(c[1], c[2]))
@inline normal(K::Keys, stream, i, t) = (c = philox(counter(K, stream, i, t), K.key); sqrt(-2log(unit(c[1], c[2]))) * cospi(2unit(c[3], c[4])))

@inline score(K::Keys, a, t) = normal(K, SCORE, a, t + K.from)                          # limit a of the grid and of the levels
@inline first_score(K::Keys, a, t) = normal(K, FIRST, a, t + K.from)                    # before the first round after a centre
@inline noise(K::Keys, a, t) = normal(K, NOISE, a, t + K.from)                          # the same and the walls
@inline shift_number(K::Keys, q, n) = uniform(K, SHIFT, q, 0, n)               # uniform, try n
@inline wall_exp(K::Keys, q, t) = -log(uniform(K, WALL, q, t + K.from))
@inline wall_normal(K::Keys, q, t) = normal(K, WALLZ, q, t + K.from)
@inline thin_start(K::Keys, q, T) = min(unsafe_trunc(Int, uniform(K, THIN, q, 0) * T), T - 1)
test_exp(K::Keys) = -log(uniform(K, TEST, 0, 0))
const Given = NamedTuple                                   # score (limit, step), noise (limit or wall, step), shift (store, try), wexp and wnormal (store, step), start (store), test
@inline score(K::Given, a, t) = @inbounds K.score[a, t]
@inline noise(K::Given, a, t) = @inbounds K.noise[a, t]
@inline shift_number(K::Given, q, n) = @inbounds K.shift[q, min(n, size(K.shift, 2))]
@inline wall_exp(K::Given, q, t) = @inbounds K.wexp[q, t]
@inline wall_normal(K::Given, q, t) = @inbounds K.wnormal[q, t]
@inline thin_start(K::Given, q, T) = @inbounds Int(K.start[q])
test_exp(K::Given) = K.test
