# lists of (number, value) by rows: p, i, v
rows_of(l) = (; p=cumsum([1; length.(l)]), i=Int[x[1] for r in l for x in r], v=Float64[x[2] for r in l for x in r])
transposed(M, n) = (l = [Tuple{Int,Float64}[] for _ in 1:n]; for a in 1:length(M.p)-1, p in M.p[a]:M.p[a+1]-1; push!(l[M.i[p]], (a, M.v[p])); end; rows_of(l))
pick(M, which) = rows_of([[(M.i[p], M.v[p]) for p in M.p[a]:M.p[a+1]-1] for a in which])
gpu(M::NamedTuple) = map(gpu, M); gpu(x::AbstractArray{<:Integer}) = CuArray(Int32.(x)); gpu(x::Array{<:AbstractFloat}) = CuArray(x); gpu(x) = x
bytes(x) = x isa NamedTuple || x isa Tuple ? sum(bytes, x; init=0) : x isa CuArray ? sizeof(x) : x isa Vector ? sum(bytes, x; init=0) : 0
"numbers of the lanes of a step's kernel that are left over at a chunk"
chunks(n, k) = [a:min(a + k - 1, n) for a in 1:k:n]

"""
Limits of a step whose rows are the same up to a factor (upper and lower limit of a flow, ...) act as one with the sum of their weights: rows k over the coordinates (c) and over the changes of stores (s), first the `on` rows that both share; member: k -> (limit, factor^2).
Only limits with coordinates; one that stores alone change must have a single store, and goes into that store's own energy (`alone`: store -> (limit, change^2)).
"""
function merge_rows(st, g, m0, mx, ns)
    users = transposed(g, mx); D = Dict{Any,Int}(); rows = Tuple[]; members = Vector{Tuple{Int,Float64}}[]
    for a in 1:m0
        c = [(st.Ai[p], st.Av[p]) for p in st.Ap[a]:st.Ap[a+1]-1]; s = [(users.i[p], users.v[p]) for p in users.p[a]:users.p[a+1]-1]; f = c[1][2]; key = ([(i, v / f) for (i, v) in c], [(q, v / f) for (q, v) in s])
        k = get!(() -> (push!(rows, key); push!(members, Tuple{Int,Float64}[]); length(rows)), D, key); push!(members[k], (a, f^2))
    end
    o = sortperm([isempty(r[2]) for r in rows]; alg=MergeSort); alone = [Tuple{Int,Float64}[] for _ in 1:ns]
    for a in m0+1:mx; u = users.p[a]:users.p[a+1]-1; length(u) <= 1 || error("limit $a: several stores and no coordinate"); for p in u; push!(alone[users.i[p]], (a, users.v[p]^2)); end; end
    return (; n=length(rows), on=count(r -> !isempty(r[2]), rows), c=rows_of([rows[k][1] for k in o]), s=rows_of([rows[k][2] for k in o]), member=rows_of(members[o]), alone=rows_of(alone))
end

"Rows for the stores of the blocks (sizes b, one after the other): bins of B rows, small blocks side by side in one; single stores after the bins. slot: store -> row, who: row -> store or 0, part: row -> block"
function block_rows(b)
    B = maximum(b); at = zeros(Int, length(b)); room = Int[]; single = 0; first_ = cumsum([0; b])
    for i in sortperm(b; rev=true, alg=MergeSort)
        if b[i] == 1 && B > 1; single += 1; at[i] = -single; continue; end; k = something(findfirst(>=(b[i]), room), 0); k == 0 && (push!(room, B); k = length(room)); at[i] = (k - 1) * B + B - room[k]; room[k] -= b[i]
    end
    nb = length(room); who = zeros(Int, B * nb + single); part = zeros(Int, length(who)); slot = zeros(Int, sum(b)); for i in eachindex(b), j in 1:b[i]; r = at[i] < 0 ? B * nb - at[i] : at[i] + j; slot[first_[i]+j] = r; who[r] = first_[i] + j; part[r] = i; end
    return (; b=B, nb, n1=single, slot, who, part)
end

"labels times numbers of a step's factor from which on the energies of the coarse vectors are first made from half solves: below, full answers cost less than the probes that these need (H100: 80 000 at 40 nodes, 2.3e6 at 256, 19e6 at 1 730)"
const HALF = 2_000_000
"""
The fixed data of a problem on the GPU. d: what scripts/export.jl writes (dims, rows, stores, g, step, blocks, zone, bc, a0, ref, k, kap, tol, lag, most). room: GB for what the set-up makes in pieces of the year (answers to many right-hand sides, blocks of the chains that are eliminated): less memory for more time; piece: steps at a time at most. loss: energies of a block that lost more digits than this come from full answers (`LOSS` of cg.jl; 1: all). Tc: precision in which the coarse chain is kept and used, Tf: in which it is factored; Tc single is not safe at hourly steps (the solve may need several times the iterations); its energies are made in double, the chains of the blocks are factored in double. mixed: the coarse chain in the difference form with single matrices and double vectors, factored in Tf, whatever Tc. diff: the chains of the blocks are kept in the difference form with single matrices (`diff_down!`), else in double (single without that form gives no answer). rounds: the order of the elimination of the chains, `ring_rounds`. half: energies of the coarse vectors from the forward half of the solves where their test allows it, else all from full answers.
"""
struct Problem{S,M,C,G,V}
    dims::NamedTuple; S::S; M::M; C::C; G::G; V::V         # S: pattern of a step and its tables; M: merged rows; C: columns of right-hand sides; G: products with the limits; V: vectors
    host::NamedTuple; opts::NamedTuple
end
function Problem(d; room=4.0, piece=typemax(Int), loss=1e-9, Tc=Float64, Tf=Float64, mixed=true, diff=true, rounds=ring_rounds(d.dims.T), blocks=true, half=d.dims.r * length(d.step.Li) >= HALF)
    (; T, nx, mx, ns, m0, r) = d.dims; st = d.step; back = invperm(d.stores); nnz_ = length(st.Li); F, B, lists = passes(st; blocks); starts = block_starts(lists); tf, ff = tables(F, starts); tb, fb = tables(B, starts)
    isdiag = falses(nnz_); isdiag[st.Lp[1:nx]] .= true; code(from) = [f == ONE ? 0 : isdiag[f] ? -f : f for f in from]      # 0: the number 1, negative: 1 / L
    asm = [Tuple{Int,Float64}[] for _ in 1:nnz_]; asmlo = [Float64[] for _ in 1:nnz_]; for a in 1:m0; z = st.asm_ptr[a]; for i in st.Ap[a]:st.Ap[a+1]-1, p in i:st.Ap[a+1]-1; x, y = st.Av[i], st.Av[p]; push!(asm[st.asm[z]], (a, x * y)); push!(asmlo[st.asm[z]], fma(x, y, -(x * y))); z += 1; end; end
    A = (; p=st.Ap, i=st.Ai, v=st.Av); several = [st.Ap[a+1] - st.Ap[a] >= 2 for a in 1:m0]; M = merge_rows(st, d.g, m0, mx, ns); on = 1:M.on; users = transposed(d.g, mx)
    f = factor_table(st); pos = isempty(lists) ? Int[] : reduce(vcat, vec.(block_positions.(Ref(st), lists)))
    S = (; nx, m0, nnz=nnz_, Lp=st.Lp, Li=st.Li, Rp=st.Rp, Rj=st.Rj, Rpos=st.Rpos, first=st.first, asm=rows_of(asm), asmlo=reduce(vcat, asmlo), f=(; at=invperm(f.ents), f.n, f.ep, f.ents, f.pp, a=f.a, b=f.b, f.cp, f.cols, f.op, f.off, f.oc), A, wide=rows_of([[(a, 1.0) for a in col if several[a]] for col in columns_of(A, nx)]), several=Int.(several), users,
         F=tf, B=tb, Fc=code(ff), Bc=code(fb), nw=starts[end], blocks=(; n=length(lists), size=length.(lists), start=starts[1:end-1], pos), G=column_groups(st))
    byrow = transposed(M.s, ns); force = [[(M.c.i[p], byrow.i[z], byrow.v[z] * M.c.v[p]) for z in byrow.p[q]:byrow.p[q+1]-1 for p in M.c.p[byrow.i[z]]:M.c.p[byrow.i[z]+1]-1] for q in 1:ns]
    M_ = (; M.n, M.on, M.c, M.member, M.alone, con=pick(M.c, on), son=pick(M.s, on), col=transposed(pick(M.c, on), nx), all=transposed(M.c, nx), q=byrow, fp=cumsum([1; length.(force)]), fi=Int[x[1] for l in force for x in l], fk=Int[x[2] for l in force for x in l], fv=Float64[x[3] for l in force for x in l])
    R = block_rows(d.blocks); labels = [[(q, 1.0) for q in 1:ns if d.zone[q] == j] for j in 1:r]; C = (; stores=rows_of([q == 0 ? Tuple{Int,Float64}[] : [(q, 1.0)] for q in R.who]), coarse=rows_of([labels; labels]), rows=label_rows(M, d.zone, r), zone=d.zone, R.slot, R.who, R.part, reach=reached(st, d.blocks, M_.fp, M_.fi))
    here(i) = i <= nx ? i : i <= nx + ns ? nx + back[i-nx] : nx + ns + back[i-nx-ns]; rows = (; d.rows.p, i=here.(d.rows.i), d.rows.v); At = transposed(rows, nx + 2ns); G = (; rows, cols=pick(At, 1:nx+ns), next=pick(At, nx+ns+1:nx+2ns))
    dims = (; T, nx, mx, ns, m0, r, ml=mx + 3ns, R.b, R.nb, R.n1, nr=length(R.who)); host = (; d.stores, back, gone=rounds.gone, keep=rounds.keep, rest=rounds.rest, G=d.g, d.zone, lists)
    vec_(x) = [reshape(x[1:nx*T], nx, T); permutedims(reshape(x[nx*T+1:end], T, ns))[d.stores, :]]; V = (; bc=vec_(d.bc), ref=vec_(d.ref))
    return Problem(dims, gpu(S), gpu(M_), gpu(C), gpu(G), gpu(V), host, (; room, piece=min(piece, T), loss, Tc, Tf, mixed, diff, half, d.tol, d.lag, d.most, c=1 + 1 / d.kap, d.kap, d.k))
end
columns_of(A, n) = (l = [Int[] for _ in 1:n]; for a in 1:length(A.p)-1, p in A.p[a]:A.p[a+1]-1; push!(l[A.i[p]], a); end; l)
"a vector of the CPU (coordinates step by step, then levels store by store) as (coordinate or store, step), and back"
to_here(P::Problem, x) = ((; nx, T, ns) = P.dims; [reshape(x[1:nx*T], nx, T); permutedims(reshape(x[nx*T+1:end], T, ns))[P.host.stores, :]])
to_cpu(P::Problem, X) = (nx = P.dims.nx; Y = Array(X); [vec(Y[1:nx, :]); vec(permutedims(Y[nx+1:end, :][P.host.back, :]))])

"""
What a round gives the solver, limits of a step in the order: the mx of the grid, then per store the lower and the upper limit of its level and the wall of its kink. w: energies r^2 / q (walls: k rho^2), b: 2 sqrt(k) + 2 s / kap with the noise s, a0: distances at x = 0.
A wall with sign s has s U and s b in place of U and b, so that its row is x[t+1] - x[t] for every store.
"""
function round_state(P::Problem, d)
    (; T, mx, ns) = P.dims; o = P.host.stores; lim(x, w) = (y = reshape(x[mx*T+1:end], 2, T, ns); [reshape(x[1:mx*T], mx, T); permutedims(y[1, :, o]); permutedims(y[2, :, o]); w[o, :]]); hw, sw, aw = (d.walls[:, :, i] for i in 1:3); sg = sign.(hw)
    return gpu((; w=lim(d.r .^ 2 ./ d.q, hw .^ 2), b=lim(2 .* sqrt.(d.q) .+ 2 .* d.s ./ d.kap, sg .* (2sqrt(d.k) .+ 2 .* sw ./ d.kap)), a0=lim(d.a0, sg .* aw)))
end
