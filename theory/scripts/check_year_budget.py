# 38 §38.4c: the year in turns with one limit over the whole year. Quarter shares q independent and alike; set 1 holds q[2b-1]+q[2b], set 2 holds q[2b]+q[2b+1], the total is fixed. Factor per sweep by power iteration, against cos^2(pi/P).      python3 -I theory/scripts/check_year_budget.py
import math, random
def rho2(P):
    y = [random.gauss(0, 1) for _ in range(P)]; m = sum(y) / P; y = [v - m for v in y]; l = 0
    for _ in range(4000):
        z = [(y[b] + y[(b + 1) % P]) / 2 for b in range(P)]; n = [(z[b - 1] + z[b]) / 2 for b in range(P)]; m = sum(n) / P; n = [v - m for v in n]
        a, s = (math.sqrt(sum(v * v for v in x)) for x in (y, n)); l = s / a if a > 0 else 0; y = [v / (s or 1) for v in n]
    return l
for P in (2, 3, 4, 12): print("%2d pieces: %.4f, formula %.4f" % (P, rho2(P), math.cos(math.pi / P) ** 2))
