# A kernel that throws (the root of a negative number, as in the set-up of a way that ran away; H115, task 3) gives a KernelException that can be caught, and the card works on: what `short_way!` relies on.   run.sh 4 test/kernel_exception.jl
include("../src/BarrierGPU.jl"); using .BarrierGPU, CUDA, Test
roots!(y, x) = (i = Int(threadIdx().x) + (Int(blockIdx().x) - 1) * 64; i <= length(y) && (@inbounds y[i] = CUDA.sqrt(x[i])); return)
x = CuArray(collect(1.0:1000)); y = similar(x); go(x) = (@cuda threads=64 blocks=cld(length(x), 64) roots!(y, x); CUDA.synchronize()); go(x); bad = copy(x); CUDA.@allowscalar bad[500] = -1.0
@testset "a kernel's exception" begin
    @test_throws CUDA.CUDACore.KernelException go(bad); y .= 0; go(x); @test Array(y) == sqrt.(1.0:1000); a = CUDA.rand(Float64, 300, 300); b = Array(a) * Array(a); @test Array(a * a) ≈ b
end
