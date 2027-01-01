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
Years.stay(::Type{Array}, x::CuArray) = Array(x)
Years.stay(::Type{Array}, c::Cholesky{<:Any,<:CuArray}) = Cholesky(Array(c.factors), c.uplo, c.info)
Years.stay(::Type{Array}, s::Years.Scaled{<:CuArray}) = Years.Scaled(Array(s.d), Years.stay(Array, s.c), s.least)
Years.stay(::Type{Array}, s::Years.Stage) = Years.Stage(Years.stay(Array, s.P), s.a, s.S === nothing ? nothing : Years.stay(Array, s.S))
