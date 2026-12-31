# X78: how the tasks of a split year leave a piece of work together when one or more of them fail (src/split.jl: `meet!`, `among`, `guarded`, `recover!`). No card needed:   julia -t 4 barrier/gpu/test/meetings.jl
module Split; include("../src/split.jl"); end
using .Split, Test; const S = Split
"n tasks run f(link); what each returns or throws. A test that hangs ends with an error after a minute"
function together(f, n)
    t = S.Team(n, 100); R = Vector{Any}(undef, n); tasks = [Threads.@spawn(R[k] = try; S.guarded(() -> f(S.Link(t, k)), S.Link(t, k)); catch e; e; end) for k in 1:n]
    timedwait(() -> all(istaskdone, tasks), 60; pollint=0.001) == :ok || error("the tasks wait for ever"); return R
end
@testset "meetings of $n tasks" for n in (2, 3, 4)
    # a piece of 20 meetings in which some fail at some meeting; all leave it, agree on the reason, and go on in step
    for trial in 1:300
        fails = [((trial * 7 + 3k) % 25, (trial + k) % 3 == 0) for k in 1:n]          # at which meeting (over 20: not at all), and whether this one fails
        some = any(f -> f[2] && f[1] in 1:20, fails)
        R = together(n) do K
            why = "none"; ok = true
            try; for i in 1:20; fails[K.k] == (i, true) && error("no room"); S.among(sum, K, i) == n * i || (ok = false); end
            catch e; e isa S.Broken || e isa ErrorException || rethrow(); why = S.recover!(K, e isa S.Broken ? "other" : "no room", "other"); end
            return why, ok, [S.among(b -> Tuple(b), K, (K.k, i)) for i in 1:10]
        end
        @test all(==(R[1]), R) && R[1][2] && R[1][1] == (some ? "no room" : "none") && R[1][3] == [Tuple((k, i) for k in 1:n) for i in 1:10]
    end
    # an error that nobody catches: all end, those that did not fail with `Broken`, also where the others already wait in `recover!`
    for trial in 1:100
        R = together(K -> (for i in 1:trial%5; S.among(sum, K, 1); end; K.k == 1 && throw(DomainError(1)); S.among(sum, K, 1)), n); @test R[1] isa DomainError && all(r -> r isa S.Broken, R[2:end])
        R = together(K -> (K.k == 1 && (trial % 2 == 0 && sleep(0.001); throw(DomainError(1))); try; S.among(sum, K, 1); catch; S.recover!(K, "other", "other"); end), n); @test R[1] isa DomainError && all(r -> r isa S.Broken, R[2:end])
    end
end
