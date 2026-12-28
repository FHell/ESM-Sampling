"""31 §31.42, end: how long a MW travels in the plainest chain. Levels (or line flows) x_i in [-1, 1], neighbours tied by resources that take up or give a MW at a price: density prod exp(-a |x_i - x_(i-1)|).
Prints the correlation length and the crowding number of the limits of the infinite chain against the estimates from w tan w = a, w cot w = -a. Seconds."""
import numpy as np
n = 1601; x, w = np.polynomial.legendre.leggauss(n)
print("   a   length  0.135a^2 |  v of a limit  crowding of the limits  0.07a^2")
for a in (3, 10, 30):                                              # beyond that the kink of the kernel needs a finer grid
    K = np.exp(-a * abs(x[:, None] - x)) * np.sqrt(w[:, None] * w); l, U = np.linalg.eigh(K); l, U = l[::-1], U[:, ::-1]; p = U[:, 0] ** 2          # stationary law p = u1^2
    r = l / l[0]; c = (U * x[:, None] * U[:, :1]).sum(0); c[0] = 0                                                                        # Cov(x_0, x_j) = sum_k c_k^2 r_k^j
    var = (c ** 2).sum(); every = (c ** 2 * (1 + 2 * r / (1 - np.where(r < 1, r, 0)))).sum(); v = var                                    # rooms 1 - x, 1 + x, mean 1: v = Var x
    # both limits of a step have correlation -1 with each other: the pair adds a factor 2 to the largest eigenvalue of the correlation-like matrix (wave number 0)
    print("%4d %8.1f %8.1f | %8.3f %14.1f %14.1f" % (a, -1 / np.log(r[1]), 0.135 * a * a, v, 2 * every, 0.07 * a * a))
