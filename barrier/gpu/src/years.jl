# Several weather years in the chain of the capacities (theory/38 §38.1, §38.2; X77). The law with Y years gives every year the exponent r / Y; its force is then the mean over the years of the forces that `force!` of capacity.jl makes for each of them alone, at the same capacities and with today's r:
# D r (price_y - beta K), averaged. So a year is a centre, rounds with random numbers of their own and a `Shares` of its own; capacities, velocities, friction, widths, directions and the wall are common, and stand in the `LongSteps` of the first card (`lead`), whose `capacity_step!` moves them.
# On a card there is one `LongSteps`: solver, factors and work arrays exist once, however many years it has. They take turns: what a year has on the card (`yearly`: its data and its last centre) is copied there from main memory when its turn comes. Nothing is copied back but the new centre, which `keep_centre!` brings
# to main memory in every step anyway: the data never change, and the dispatch of the rounds is needed only within the step. With one year nothing is copied, and every number is that of `capacity_step!` alone, to the bit.
# Several cards: each has some of the years, and a task of its own that makes all calls on it (`Card`), so nothing on a card is ever touched from two streams.

"One year. seed: of its random numbers; data: `yearly` but for the centre, in main memory; host, big: as in `LongSteps`; centre, open, shares, round: its state, valid between the steps (round: rounds done); info, force: what `force!` left; side: its side check in this step or nothing; seconds: of its step and its check"
mutable struct Year
    number::Int; seed::Int; data::NamedTuple; host::NamedTuple; big::Float64
    centre::NamedTuple; open::Bool; shares::Union{Nothing,Shares}; round::Int; info::NamedTuple; force::Vector{Float64}; side::Any; seconds::NTuple{2,Float64}
end
"A card with its years; on: the number of the one that is there; free: bytes free before anything was made. calls, back: of the task that works on it; nothing: the caller's own task does"
mutable struct Card; L::Any; years::Vector{Year}; on::Int; free::Int; calls::Union{Nothing,Channel{Any}}; back::Union{Nothing,Channel{Any}}; end
"cards, years in the order of the list; same: all years have the first one's random numbers and measure at the same steps (a test); spoil: before every turn everything on the card that is not common to the years is overwritten (`trash!`; a test)"
mutable struct Years; cards::Vector{Card}; years::Vector{Year}; same::Bool; spoil::Bool; end
lead(Z::Years) = Z.cards[1].L

# ---- what depends on the year
"Fields of the file of scripts/prepare_steps.jl, and of its `steps`, in which the years may differ; in all others they have to agree (`matched`): the grid, the capacities, blocks and labels, the scores"
const OF_A_YEAR = (:bc, :a0, :ref, :kink, :inflow, :slope, :from, :steps); const OF_ITS_STEPS = (:base, :row_base, :prof, :row_prof, :part_prof, :up, :const_)
"the files of the years for one solver: an error where they differ in more than a year may; where one has fewer different series (rows of base and prof) than another, rows of zeros that nobody reads"
function matched(ds)
    a = ds[1]; for (y, b) in enumerate(ds); b === a && continue; for (p, q, own) in ((a, b, OF_A_YEAR), (a.steps, b.steps, OF_ITS_STEPS)); keys(p) == keys(q) || error("year $y: other fields than year 1"); for k in keys(p); k in own || isequal(p[k], q[k]) || error("year $y differs from year 1 in $k: another grid, other capacities or other blocks"); end; end
        [z[1:2] for z in a.steps.up] == [z[1:2] for z in b.steps.up] && all(length(a.steps[k]) == length(b.steps[k]) for k in (:row_base, :row_prof, :part_prof)) || error("year $y: other limits move with the capacities"); end
    most(k) = maximum(size(d.steps[k], 1) for d in ds); tall(M, n) = size(M, 1) == n ? M : [M; zeros(n - size(M, 1), size(M, 2))]; m = (most(:base), most(:prof)); return [(size(d.steps.base, 1), size(d.steps.prof, 1)) == m ? d : merge(d, (; steps=merge(d.steps, (; base=tall(d.steps.base, m[1]), prof=tall(d.steps.prof, m[2]))))) for d in ds]
end
"as `gpu`, but in main memory"
in_main(M::NamedTuple) = map(in_main, M); in_main(x::AbstractArray{<:Integer}) = Int32.(x); in_main(x::Array{<:AbstractFloat}) = copy(x)
flat(a0, bc, F, H) = (; a0.a0, a0.lo, a0.up, bc, F.kink, F.inflow, F.slope, Base.structdiff(H, (; parts=0))..., (Symbol(:part_, k) => v for (k, v) in pairs(H.parts))...)
"The arrays on the card that hold a year's data: distances at x = 0 of the grid's limits and of the levels', costs, what the kinks, the inflow and the slope of the levels' cost give every store, and what the capacities move (`moved_limits`). Beside them the year has its last centre there: x, u, p of the search (`last_centre!`)"
yearly(L::LongSteps) = flat(L.C.a0, L.Pr.V.bc, L.R.F, L.H)
"the same of the file d in main memory, and the year's numbers that stay there"
function yearly(P::Problem, d)
    (; mx, ns) = P.dims; o = P.host.stores; a0 = limits_here(P, d.a0); H, more = moved_limits(P, d.steps; to=in_main); lo, up = a0[mx+1:mx+ns, 1], a0[mx+ns+1:end, 1]; all(a0[mx+1:mx+ns, :] .== lo) && all(a0[mx+ns+1:end, :] .== up) || error("the limits of a level change over the year")
    return flat((; a0=a0[1:mx, :], lo, up), to_here(P, d.bc), (; kink=d.kink[o], inflow=d.inflow[o], slope=d.slope[o]), H), (; more..., d.steps.K, d.steps.const_, d.steps.beta)
end
"every array on the card that x holds, by its name; each once, though it may have other names too"
function on_card(x, name="", found=Pair{String,CuArray}[], seen=Set{UInt}())
    if x isa CuArray; k = (reinterpret(UInt, pointer(x)), sizeof(x)); isempty(x) || hash(k) in seen || (push!(seen, hash(k)); push!(found, name => x))
    elseif x isa AbstractDict; for (k, v) in x; on_card(v, "$name.$k", found, seen); end
    elseif x isa AbstractArray || x isa Tuple; x isa AbstractArray && isbitstype(eltype(x)) || foreach(((i, v),) -> on_card(v, "$name[$i]", found, seen), enumerate(x))
    elseif x isa NamedTuple || parentmodule(typeof(x)) === @__MODULE__; for k in (x isa NamedTuple ? keys(x) : fieldnames(typeof(x))); isdefined(x, k) && on_card(getfield(x, k), "$name.$k", found, seen); end; end; return found
end
"By name (`on_card`): the arrays that are the same for all years and made once: the tables of the problem, those of the scores, the order of the elimination and the addresses in the chains of the solver, the parts of the price sums by kind and week (`parts_by_kind`). All others are the year's (`yearly`, its centre) or work that every step makes anew before it reads it"
common(name) = occursin(r"\.P[cr]?\.[SMNECG]\b|\.F\.tabw?\b|\.(gone|keep|lists|jobs)\b", name)
"overwrites all arrays on the card that are not common: a year whose turn it is then must bring everything with it"
function trash!(L::LongSteps); for (name, a) in on_card(L); common(name) || fill!(a, eltype(a) <: AbstractFloat ? NaN : eltype(a) === Bool ? true : -7); end; return; end

# ---- the turns
"the year y is on the card K, with its state in L; `parked!` after its step"
function turn!(K::Card, y::Year; spoil=false)
    L = K.L; if K.on != y.number || spoil
        spoil && trash!(L); for (a, b) in zip(values(yearly(L)), values(y.data)); copyto!(a, b); end; L.centre = y.centre; last_centre!(L); K.on = y.number; end
    L.host = y.host; L.big = y.big; L.open = y.open; L.shares = y.shares; L.info = y.info; L.seed = y.seed; L.R.seed = UInt64(y.seed); L.R.round = y.round; return L
end
parked!(y::Year, L) = (y.open = L.open; y.round = L.R.round; y.info = L.info; y.force = L.force; y)
"f(card) on every card at the same time, each on the card's own task; the results in their order, an error of one of them here"
function on_cards(f, cards)
    for K in cards; K.calls === nothing || Base.put!(K.calls, () -> f(K)); end; all_ = Any[K.calls === nothing ? f(K) : Base.take!(K.back) for K in cards]; for x in sort(all_; by=x -> x isa CapturedException && x.ex isa Broken); x isa CapturedException && throw(x.ex isa Union{Outgrown,ErrorException,CUDA.OutOfGPUMemoryError} ? x.ex : x); end; return all_
end
"the task of the card with this number (from 0)"
function worker(device)
    calls, back = Channel{Any}(1), Channel{Any}(1); Threads.@spawn begin; CUDA.device!(device); for f in calls; Base.put!(back, try; f(); catch e; CapturedException(e, catch_backtrace()); end); end; end; return calls, back
end
"the seed of year y of a chain: the first year's is the chain's; chains with seeds below 2^32 never share one"
seed_of(seed, y) = Int(seed) + (y - 1) << 32
"The measurements of the years evenly shifted: after the common first steps year y has its rounds first (y - 1) M / Y steps later, then every M steps (`due`); year 1 as a chain with one year. Where the watch halves the M of one year, that one leaves the pattern"
staggered!(Q::Shares, y, Y) = (y == 1 || Q.every == 0 || (Q.at -= Q.every - (y - 1) * Q.every ÷ Y); Q)
"""
ds: the years' files (`matched`), states: per year a state as `LongSteps` takes it, the capacities, velocities, step and force of them all in the first; build(d, state, shares): makes a `LongSteps` on the card of the running task, with everything it needs; shares: per year its `Shares` or nothing; fresh: they are new, so the shift is still to come.
devices: numbers of the cards; a single one: everything runs on the present card, in the caller's task. Year y is on card mod1(y, number of cards).
"""
function Years(ds, states, seed; build, shares, devices=[0], same=false, spoil=false, fresh=true)
    Y = length(ds); n = min(length(devices), Y); one_ = n == 1; own(y) = same ? Int(seed) : seed_of(seed, y); fresh && !same && foreach(y -> shares[y] !== nothing && shares[y].always == 0 && staggered!(shares[y], y, Y), 1:Y); cards = [Card(nothing, Year[], 0, 0, (one_ ? (nothing, nothing) : worker(devices[k]))...) for k in 1:n]
    function make(K)
        k = findfirst(x -> x === K, cards); mine = k:n:Y; K.free = CUDA.free_memory(); L = K.L = build(ds[k], states[k], shares[k]); P = L.R.S.P; pin_(M) = (length(mine) > 1 && foreach(x -> isempty(x) || CUDA.pin(x), values(M)); M)
        for y in mine
            s = states[y]; data, host = length(mine) == 1 && !spoil ? ((;), L.host) : yearly(P, ds[y]); centre = y == k ? L.centre : (; x=to_here(P, s.x), u=limits_here(P, s.u), p=limits_here(P, s.p)); push!(K.years, Year(y, own(y), pin_(data), host, ds[y].steps.big, pin_(centre), get(s, :open, false), shares[y], s.round, (;), Float64[], nothing, (0.0, 0.0)))
        end; K.on = k; return nothing
    end
    on_cards(make, cards[1:1]); one_ || on_cards(make, cards[2:end]); return Years(cards, sort!(reduce(vcat, [K.years for K in cards]); by=y -> y.number), same, spoil)      # the first alone: what `build` learns there is for all
end

# ---- one year split over the cards (split.jl)
"""
The year of the file d in as many stretches as there are devices, one on each, in the form of `Years` with a single year: every card has a `LongSteps` of its stretch and one task that runs the same calls as on one card. build(d, state, shares; link): as above, link: the place of the card's stretch. What `Shares` learned is kept by the first card; the others get a copy before every step.
"""
function split_year(d, state, seed; build, shares=nothing, devices)
    n = length(devices); team = Team(n, d.dims.T); links = [Link(team, k) for k in 1:n]; cards = [Card(nothing, Year[], 1, 0, worker(devices[k])...) for k in 1:n]; copies = [k == 1 ? shares : deepcopy(shares) for k in 1:n]
    on_cards(cards) do K; k = findfirst(x -> x === K, cards); guarded(links[k]) do; K.free = CUDA.free_memory(); K.L = build(d, state, copies[k]; link=links[k]); nothing; end; end
    L = cards[1].L; y = Year(1, Int(seed), (;), L.host, L.big, L.centre, L.open, shares, L.R.round, (;), Float64[], nothing, (0.0, 0.0)); foreach(K -> push!(K.years, y), cards); return Years(cards, [y], false, false)
end
link_of(K::Card) = K.L.R.S.P.host.link
is_split(Z::Years) = link_of(Z.cards[1]) !== nothing
"f(card) on every card of a split year, in step"
in_step(f, Z::Years) = on_cards(K -> guarded(() -> f(K), link_of(K)), Z.cards)
"`force!` of the split year: the same call on every card; seed and count of the rounds are the year's, as after `turn!`"
function force_split!(Z::Years, c; check=0, cost=nothing, whole=true, more...)
    A = lead(Z); y = Z.years[1]; step = A.step; copies = [K.L === A ? A.shares : deepcopy(A.shares) for K in Z.cards]
    sec = in_step(Z) do K
        L = K.L; L.step = step; L.open = y.open; L.R.seed = UInt64(y.seed); L.R.round = y.round; L.shares = copies[findfirst(x -> x === K, Z.cards)]; t1 = @elapsed force!(L, c; whole, more...); side = nothing; t2 = @elapsed check == 0 || (side = side_check!(L, cost; rounds=check)); (t1, t2, side)
    end
    parked!(y, A); y.side = sec[1][3]; y.seconds = sec[1][1:2]; return A.force
end
"the most bytes taken from a card at this moment"
taken(Z::Years) = maximum(on_cards(K -> K.free - CUDA.free_memory(), Z.cards))
"""
The force at the capacities c: `force!` for every year from its own last centre, then their mean, always summed in the order of the list; on a card the year that is there comes first, which saves a copy. check: rounds of a side check of every year right after its force (0: none), cost: `side_check!`. The lead has the mean force and the new capacities.
"""
function force!(Z::Years, c; check=0, cost=nothing, whole=true, more...)
    is_split(Z) && return force_split!(Z, c; check, cost, whole, more...)
    A = lead(Z); old = copy(A.kap); step = A.step; first_seed = Z.years[1].seed; Y = length(Z.years)
    on_cards(Z.cards) do K
        L = K.L; i = findfirst(y -> y.number == K.on, K.years)
        for y in circshift(K.years, 1 - i)
            t1 = @elapsed (turn!(K, y; Z.spoil); L.kap = copy(old); L.step = step; force!(L, c; whole, more...); parked!(y, L)); t2 = @elapsed (y.side = check == 0 ? nothing : side_check!(L, cost; rounds=check)); y.seconds = (t1, t2)
            Q = y.shares; Z.same || Q === nothing || Q.always == 0 || step - Q.from != Q.always || staggered!(Q, y.number, Y)
        end; L.seed = first_seed; nothing      # that of the velocities
    end
    A.force = Y == 1 ? Z.years[1].force : sum(y.force for y in Z.years) ./ Y; return A.force
end
"one step of the capacities with the years' mean force; more: `force!`, and noise"
capacity_step!(Z::Years; more...) = (capacity_step!(lead(Z); by=(L, c; k...) -> force!(Z, c; k...), more...); Z)
"""
The numbers of the last step for all years together, in the form of `info`; one year: its own. Means: s, cut, cost; sums: clipped prices, steps, iterations and seconds; noise: that of the mean, where all have rounds; its, ok: of the first year that had rounds; fell: the first way that did. The years' own stand in their `info`.
"""
function together(Z::Years)
    I = [y.info for y in Z.years]; Y = length(I); Y == 1 && return I[1]; mean_(k) = sum(getfield(i, k) for i in I) ./ Y; sum_(k) = sum(getfield(i, k) for i in I); j = something(findfirst(i -> !isempty(i.its), I), 1); fell = [i.fell for i in I if i.fell !== nothing]
    return (; I[1]..., s=mean_(:s), cut=mean_(:cut), cost=mean_(:cost), noise=sqrt.(sum(i.noise .^ 2 for i in I)) ./ Y, hit=sum_(:hit), steps=sum_(:steps), drag=sum_(:drag), halved=sum_(:halved), I[j].its, I[j].ok, fix=maximum(i.fix for i in I), seconds=Tuple(sum(i.seconds[k] for i in I) for k in 1:2), gave=sum_(:gave), shortened=sum_(:shortened), fell=isempty(fell) ? nothing : fell[1],
        ended=all(i.ended for i in I), unfinished=sum_(:unfinished), left=sum_(:left), windows=reduce(vcat, [i.windows for i in I]), again=sum_(:again), capped=maximum(i.capped for i in I), way=mergewith(+, (i.way for i in I)...), rounds=mergewith(+, (i.rounds for i in I)...), share=nothing, income=nothing)
end
"the side checks of the last step for all years together: the shift of the mean force, its error from those of the years; ran: whether any year had rounds. The income by week stands in the years' own: week by week they have nothing in common"
function together_checked(Z::Years); C = [y.side for y in Z.years]; Y = length(C); Y == 1 && return C[1]; return (; b=sum(c.b for c in C) ./ Y, se=sqrt.(sum(c.se .^ 2 for c in C)) ./ Y, ok=sum(c.ok for c in C), (haskey(C[1], :ran) ? (; ran=any(c.ran for c in C), base=sum(c.base for c in C) ./ Y) : (;))...); end
"What the chain needs to go on bit by bit, in two parts: `state` of the lead, and per year centre, rounds done, open (one year: none). With several years its centre is that of the first, cx and cu (for the reader alone) too, not the dispatch of the rounds"
function state(Z::Years)
    A = lead(Z); is_split(Z) && return in_step(K -> state(K.L), Z)[1], NamedTuple[]; length(Z.years) == 1 && return state(A), NamedTuple[]; P = A.R.S.P; S = [(; x=to_cpu(P, y.centre.x), u=limits_back(P, y.centre.u), p=limits_back(P, y.centre.p), y.round, y.open) for y in Z.years]
    return (; cx=S[1].x, cu=S[1].u, A.kap, v=copy(A.v), sig=copy(A.W.D), A.force, S[1].x, S[1].u, S[1].p, A.step, S[1].round, S[1].open), S
end
