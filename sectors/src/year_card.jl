# The dense work of src/year.jl on a card. Include after it; then Limited(...; dev=CuArray).
using CUDA, LinearAlgebra, SparseArrays
Years.gram!(K::Union{CuMatrix,SubArray{<:Any,2,<:CuArray}}, Z) = CUDA.CUBLAS.syrk!('L', 'T', 1.0, Z, 1.0, K)
Years.lower(c::Cholesky{<:Any,<:CuArray}) = LowerTriangular(c.factors)
Years.upper(c::Cholesky{<:Any,<:CuArray}) = LowerTriangular(c.factors)'
function Years.full(::Type{CuArray}, A::SparseArrays.SparseMatrixCSC)      # only what is there is sent
    M = CUDA.zeros(Float64, size(A)...); m = size(A, 1); at = Vector{Int32}(undef, length(A.rowval)); for j in axes(A, 2), q in SparseArrays.nzrange(A, j); at[q] = A.rowval[q] + m * (j - 1); end; isempty(at) || (view(M, CuArray(at)) .= CuArray(A.nzval)); return M
end
Years.taken(::Type{CuArray}) = (CUDA.total_memory() - CUDA.free_memory()) / 1e9
