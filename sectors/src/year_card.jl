# The dense work of src/year.jl on a card. Include after it; then Limited(...; dev=CuArray).
using CUDA, LinearAlgebra, SparseArrays
Years.gram!(K::Union{CuMatrix,SubArray{<:Any,2,<:CuArray}}, Z) = CUDA.CUBLAS.syrk!('L', 'T', 1.0, Z, 1.0, K)
Years.lower(c::Cholesky{<:Any,<:CuArray}) = LowerTriangular(c.factors)
Years.upper(c::Cholesky{<:Any,<:CuArray}) = LowerTriangular(c.factors)'
function Years.full(::Type{CuArray}, A::SparseArrays.SparseMatrixCSC)      # only what is there is sent
    M = CUDA.zeros(Float64, size(A)...); m = size(A, 1); at = Vector{Int32}(undef, length(A.rowval)); for j in axes(A, 2), q in SparseArrays.nzrange(A, j); at[q] = A.rowval[q] + m * (j - 1); end; isempty(at) || (view(M, CuArray(at)) .= CuArray(A.nzval)); return M
end
Years.taken(::Type{CuArray}) = (CUDA.total_memory() - CUDA.free_memory()) / 1e9
# from the card to main memory
const DOCK = Ref{Any}(nothing)      # pinned: the card writes here at full speed; all threads then fill the new memory, whose first touch is the slow part
const SPARE = Dict{Tuple{Int,Int},Vector{Matrix{Float64}}}()      # the matrices of the Newton step before, by size: memory that has been touched is filled many times faster
take(n::Tuple{Int,Int}) = (v = get(SPARE, n, nothing); v === nothing || isempty(v) ? Matrix{Float64}(undef, n) : pop!(v)); take(n) = Array{Float64}(undef, n)
Years.give!(x::Matrix{Float64}) = (push!(get!(Vector{Matrix{Float64}}, SPARE, size(x)), x); nothing)
Years.give!(c::Cholesky{Float64,Matrix{Float64}}) = Years.give!(c.factors); Years.give!(s::Years.Stage) = Years.give!(s.P)      # not s.S: its size is another each time
function Years.stay(::Type{Array}, x::CuArray{Float64})
    n = length(x); (DOCK[] === nothing || length(DOCK[]) < n) && (DOCK[] = CUDA.pin(Vector{Float64}(undef, n))); d = DOCK[]; copyto!(d, 1, x, 1, n); y = take(size(x)); k = 8 * Threads.nthreads()
    Threads.@threads for i in 1:k; a, b = (i - 1) * n ÷ k + 1, i * n ÷ k; b >= a && copyto!(y, a, d, a, b - a + 1); end; return y
end
Years.stay(::Type{Array}, c::Cholesky{<:Any,<:CuArray}) = Cholesky(Years.stay(Array, c.factors), c.uplo, c.info)
Years.stay(::Type{Array}, s::Years.Scaled{<:CuArray}) = Years.Scaled(Array(s.d), Years.stay(Array, s.c), s.least)
Years.stay(::Type{Array}, s::Years.Stage) = Years.Stage(Years.stay(Array, s.P), s.a, s.S === nothing ? nothing : Years.stay(Array, s.S))
