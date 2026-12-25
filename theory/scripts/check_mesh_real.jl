# theory/31 par. 31.7: estimate of the crowding number of the lines on real grids: voltage law, all gas plants free (variance cap^2/12): 2 x largest eigenvalue of F^-1 H S H^T F^-1.
#   julia --project=. -t 4 theory/scripts/check_mesh_real.jl PROBLEM.jls ...   (problem files of campaigns/H58/data; 1 730 nodes: 1 min)
using Serialization, LinearAlgebra, Printf; BLAS.set_num_threads(3)
for f in ARGS
    d=deserialize(f); N=d.N; ne=length(d.b); A=zeros(N,ne); for e in 1:ne; A[d.bus0[e],e]=1; A[d.bus1[e],e]=-1; end
    B=Diagonal(d.b); Lp=A*B*A'; H=B*A'*pinv(Symmetric(Lp); atol=1e-6*maximum(diag(Lp))); g=zeros(N); for (i,c) in enumerate(d.ucar); c=="gas" && (g[d.unode[i]]+=d.Acap[i]); end
    M=Diagonal(1 ./ d.lim)*H*Diagonal(g.^2 ./12)*H'*Diagonal(1 ./ d.lim); ev=eigvals(Symmetric(M)); s=sqrt.(diag(M)); @printf("%-28s N %4d lines %4d: 2 x largest eigenvalue %.2f, second %.2f; relative spread of a line's flow: median %.2f, 90 %% %.2f, share above 1: %.2f; gas %.0f GW, line limits %.0f GW\n",basename(f),N,ne,2ev[end],2ev[end-1],sort(s)[end÷2],sort(s)[round(Int,.9ne)],count(>(1),s)/ne,sum(g)/1e3,sum(d.lim)/1e3)
end
