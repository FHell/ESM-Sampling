# The random numbers of the rounds (src/numbers.jl), without a GPU: the generator against its published test vectors, and that no two numbers of a chain share a counter.   run.sh 1 test/numbers.jl
using Test; module N; include("../src/numbers.jl"); end
@testset "numbers" begin
    # Random123, kat_vectors, philox4x32 10
    @test N.philox((0x00000000, 0x00000000, 0x00000000, 0x00000000), (0x00000000, 0x00000000)) == (0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8)
    @test N.philox((0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff), (0xffffffff, 0xffffffff)) == (0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd)
    @test N.philox((0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344), (0xa4093822, 0x299f31d0)) == (0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1)
    # a small system, all streams, tries and three rounds: as many counters as numbers. The generator maps counters to outputs one to one, so different counters give different numbers of 128 bits
    seen = Set{NTuple{4,UInt32}}(); n = 0; put(c) = (push!(seen, c); n += 1); mx, ns, T = 11, 5, 7
    for r in 1:3; K = N.Keys(0x123456789abcdef0, r)
        for t in 1:T; for a in 1:mx+2ns; put(N.counter(K, N.SCORE, a, t)); end; for a in 1:mx+3ns; put(N.counter(K, N.NOISE, a, t)); end; for q in 1:ns; put(N.counter(K, N.WALL, q, t)); put(N.counter(K, N.WALLZ, q, t)); end; end
        for q in 1:ns; for i in 1:100; put(N.counter(K, N.SHIFT, q, 0, i)); end; put(N.counter(K, N.THIN, q, 0)); end; put(N.counter(K, N.TEST, 0, 0))
    end; @test length(seen) == n
    # the fields do not run into each other at the largest sizes: they are the whole of their 32 bits, the tries stay below 2^24 and the streams below 2^8
    K = N.Keys(1, typemax(UInt32)); @test N.counter(K, N.TEST, 25465, 8760, 100) == (UInt32(25465), UInt32(8760), typemax(UInt32), UInt32(7) << 24 | UInt32(100)); @test allunique((N.SCORE, N.NOISE, N.SHIFT, N.WALL, N.WALLZ, N.THIN, N.TEST)); @test all(<(256), (N.SCORE, N.NOISE, N.SHIFT, N.WALL, N.WALLZ, N.THIN, N.TEST))
    @test N.Keys(2^40 + 3, 1).key != N.Keys(3, 1).key      # the whole seed counts
    @test 0 < N.unit(0x00000000, 0x00000000) && N.unit(0xffffffff, 0xffffffff) < 1; @test all(isfinite, N.normal(K, N.SCORE, a, 1) for a in 1:1000); @test all(q -> 0 <= N.thin_start(K, q, 7) < 7, 1:1000)
    @test N.score(N.Keys(5, 2), 3, 4) === N.score(N.Keys(5, 2), 3, 4)
end
