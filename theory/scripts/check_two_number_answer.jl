# Can an answer held as one double meet the tolerance of a round where a limit is nearly met and the coordinates are large? (NEXT_EXPERIMENTS X65, step 1304 of H112.)   julia --project=. -t 1 theory/scripts/check_two_number_answer.jl
# Five angles of one balance (numbers of limit 10095) with a strong limit of weight W and weak limits of weight 1 on the differences; the exact answer in 300 bits. Squared error in the energy norm over the squared tolerance (0.03) after 12 repair steps, median of 200 draws:
# one: answer a double, residual in double; exact: answer a double, residual exact; two: answer the sum of two doubles, residual exact; near: answer = fixed reference (double, its products exact) + a double of the size `off`.
using LinearAlgebra, Statistics, Printf, Random
setprecision(300); a=[1.31,8.97,-13.27,2.99,0.0]; a[5]=-sum(a[1:4]); a[5]+=1.0e-3; rng=Xoshiro(1); tol=0.03
D=[1.0 -1 0 0 0; 0 1 -1 0 0; 0 0 1 -1 0; 0 0 0 1 -1; 1 0 0 0 1]; B=[a'; 1e-2 .* D]; B=big.(B)
function errors(W,size_,off)
    w=big.([W;ones(5)]); M=B'*(w.*B); f0=size_ .+ off .* big.(randn(rng,5)) .* (big(pi)/3); g=M*f0; F=Float64.(M); K=inv(M); e(f)=(d=f.-f0; Float64(dot(d,M*d))/tol^2)
    function run(kind)
        ref=fill(size_,5); hi=kind==:near ? zeros(5) : copy(ref); lo=zeros(5)
        for _ in 1:12
            if kind==:one; r=Float64.(g .- B'*(w.*big.(Float64.(B)*hi)))      # the product with the limits in double, all else exact: the best that double can do
            elseif kind==:near; r=Float64.(g .- B'*(w.*(B*big.(ref) .+ big.(Float64.(B)*hi)))); else; r=g .- M*(big.(hi).+big.(lo)); end
            d=K*big.(r); if kind==:two; s=big.(hi).+big.(lo).+d; hi=Float64.(s); lo=Float64.(s.-big.(hi)); else; hi=hi.+Float64.(d); end
        end
        return e(kind==:near ? big.(ref).+big.(hi) : big.(hi).+big.(lo))
    end
    return [run(k) for k in (:one,:exact,:two,:near)]
end
println("weight    size of the angles   spread |    one      exact      two      near"); for (W,s,o) in ((1e17,-8.6e4,1e3),(2e19,-8.6e4,1e3),(2e19,-8.6e4,1e2),(2e19,-8.6e2,1e2),(2e21,-8.6e4,1e3)); m=median(reduce(hcat,[errors(W,s,o) for _ in 1:200]);dims=2); @printf("%7.0e  %10.1e  %12.0e | %9.2g %9.2g %9.2g %9.2g\n",W,s,o,m...); end
