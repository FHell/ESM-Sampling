# The dense work of src/year.jl on a card. Include after it; then Limited(...; dev=CuArray).
using CUDA, LinearAlgebra
Years.gram!(K::Union{CuMatrix,SubArray{<:Any,2,<:CuArray}}, Z) = CUDA.CUBLAS.syrk!('L', 'T', 1.0, Z, 1.0, K)
Years.lower(c::Cholesky{<:Any,<:CuArray}) = LowerTriangular(c.factors)
Years.upper(c::Cholesky{<:Any,<:CuArray}) = LowerTriangular(c.factors)'
